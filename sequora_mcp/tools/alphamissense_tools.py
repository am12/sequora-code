"""
AlphaMissense: Missense variant pathogenicity prediction.

AlphaMissense is an adaptation of AlphaFold fine-tuned by Google DeepMind (2023)
to predict pathogenicity of missense variants across the human proteome.

Sources, in order:
1. A local copy of the published per-protein table
   (AlphaMissense_aa_substitutions.tsv.gz, 216M substitutions keyed by UniProt
   accession, CC BY-NC-SA 4.0), converted to a tabix-indexed file by
   data/alphamissense/build_index.sh. A lookup takes milliseconds and does not
   depend on any web service.
2. Ensembl VEP REST (AlphaMissense plugin), which also supplies SIFT and PolyPhen-2
   for the same substitution. Used for the SIFT/PolyPhen-2 scores, and for the
   AlphaMissense score when the variant is given as genomic/cDNA HGVS or the
   protein is not in the local table.

Why the local table (2026-10-06): in the 2026-08-28 VEP benchmark run 28-32% of
calls to this tool failed (Ensembl timeouts, and 400s for UniProt-based HGVS that
Ensembl could not map), so 27/200 Clinical and 34/200 UniFun variants never got a
score. The tool also returned Ensembl's full response blob, which carried
colocated ClinVar records into a benchmark that disables ClinVar; it now returns
only the predictor fields.

Reference:
- Paper: Cheng et al., Science (2023) https://www.science.org/doi/10.1126/science.adg7492
- Data: https://zenodo.org/records/10813168 (AlphaMissense_aa_substitutions.tsv.gz)
- Ensembl VEP: https://www.ensembl.org/info/docs/tools/vep/
"""

import asyncio
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

from sequora_mcp.paths import DATA_DIR
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult, run_async
from sequora_mcp.tools.protein_id_mapping import (
    ENSP_RE, GENE_SYMBOL_RE, gene_to_uniprot, is_uniprot_accession,
    uniprot_to_ensembl_proteins,
)

DEFAULT_AM_INDEX = DATA_DIR / "alphamissense" / "am_aa_subst.tsv.bgz"

# AlphaMissense's own thresholds (Cheng et al. 2023)
AM_BENIGN_MAX = 0.34
AM_PATHOGENIC_MIN = 0.564

_P_HGVS_RE = re.compile(r"^([A-Za-z0-9_.\-]+):p\.\(?([A-Z])(\d+)([A-Z])\)?$")
_THREE_TO_ONE = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
    "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
    "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}
_P_HGVS3_RE = re.compile(r"^([A-Za-z0-9_.\-]+):p\.\(?([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)?$")


def _classify(score: float) -> str:
    if score < AM_BENIGN_MAX:
        return "likely_benign"
    if score > AM_PATHOGENIC_MIN:
        return "likely_pathogenic"
    return "uncertain"


def _confidence(score: float) -> str:
    """Distance from the AlphaMissense decision thresholds."""
    if score < 0.2 or score > 0.7:
        return "high"
    if score < 0.3 or score > 0.6:
        return "medium"
    return "low"


def lookup_local(accession: str, position: int, ref: str, alt: str) -> Dict:
    """Look up one substitution in the local AlphaMissense table.

    Returns {'found': True, 'score', 'am_class', 'table_ref'} or {'found': False, 'reason'}.
    """
    path = Path(os.environ.get("SEQUORA_ALPHAMISSENSE_INDEX", DEFAULT_AM_INDEX))
    if not path.exists() or not Path(str(path) + ".tbi").exists():
        return {"found": False, "reason": f"local AlphaMissense index not installed ({path})"}
    try:
        import pysam
    except ImportError:
        return {"found": False, "reason": "pysam not installed"}
    acc = accession.strip().split("-")[0]
    with pysam.TabixFile(str(path)) as tbx:
        if acc not in tbx.contigs:
            return {"found": False, "reason": f"{acc} not in the AlphaMissense table"}
        rows = [line.split("\t") for line in tbx.fetch(acc, position - 1, position)]
    table_ref = rows[0][2] if rows else None
    if table_ref and ref and table_ref != ref:
        # Different isoform/numbering than the caller assumed -- a score for the
        # wrong residue would be worse than no score.
        return {"found": False, "table_ref": table_ref,
                "reason": f"reference mismatch: table has {table_ref}{position} in {acc}, not {ref}"}
    for _acc, pos, r, a, score, am_class in rows:
        if int(pos) == position and a == alt:
            return {"found": True, "score": float(score), "am_class": am_class, "table_ref": r}
    return {"found": False, "reason": f"{ref}{position}{alt} not in the table for {acc}"}


class AlphaMissenseTool(BioinformaticsTool):
    """
    Predict missense variant pathogenicity using AlphaMissense (+ SIFT/PolyPhen-2).

    Usage:
        tool = AlphaMissenseTool()
        tool.execute(protein_id="P04637", position=175, reference_aa="R", alternate_aa="H")
        tool.execute(variant="ENSP00000269305:p.Arg175His")
    """

    def __init__(self, use_mock: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.base_url = kwargs.get("base_url", "https://rest.ensembl.org")
        # Ensembl is a secondary source now, so fail fast rather than hold the agent
        # for minutes when it is overloaded.
        self.timeout = kwargs.get("timeout", 25.0)

    @property
    def schema(self) -> Dict:
        return {
            "name": "predict_missense_pathogenicity",
            "description": (
                "Predict pathogenicity of a human missense variant with AlphaMissense "
                "(Science 2023), plus SIFT and PolyPhen-2 from Ensembl VEP. Returns the "
                "AlphaMissense score (0=benign, 1=pathogenic) and class (likely_benign <0.34, "
                "likely_pathogenic >0.564, else uncertain). Best called with a UniProt "
                "accession + position + reference/alternate residues."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "variant": {
                        "type": "string",
                        "description": (
                            "HGVS, e.g. 'ENSP00000269305:p.Arg175His' or "
                            "'NM_000546.6:c.524G>A'. Prefer the four separate fields."
                        ),
                    },
                    "protein_id": {
                        "type": "string",
                        "description": "UniProt accession (preferred, e.g. 'P04637'), Ensembl protein ID, or gene symbol",
                    },
                    "position": {"type": "integer", "description": "Amino acid position (1-based)"},
                    "reference_aa": {"type": "string", "description": "Reference residue, one letter"},
                    "alternate_aa": {"type": "string", "description": "Alternate residue, one letter"},
                    "genome_build": {"type": "string", "enum": ["GRCh38", "GRCh37"], "default": "GRCh38"},
                },
                "required": [],
            },
        }

    def real_execute(
        self,
        variant: Optional[str] = None,
        protein_id: Optional[str] = None,
        position: Optional[int] = None,
        reference_aa: Optional[str] = None,
        alternate_aa: Optional[str] = None,
        genome_build: str = "GRCh38",
        **kwargs,
    ) -> ToolResult:
        return run_async(self._predict(variant, protein_id, position, reference_aa,
                                       alternate_aa, genome_build))

    # ------------------------------------------------------------------ input
    @staticmethod
    def _parse_protein_hgvs(variant: str) -> Optional[Tuple[str, int, str, str]]:
        v = variant.strip()
        m = _P_HGVS_RE.match(v)
        if m:
            return m.group(1), int(m.group(3)), m.group(2), m.group(4)
        m = _P_HGVS3_RE.match(v)
        if m and m.group(2) in _THREE_TO_ONE and m.group(4) in _THREE_TO_ONE:
            return m.group(1), int(m.group(3)), _THREE_TO_ONE[m.group(2)], _THREE_TO_ONE[m.group(4)]
        return None

    # ---------------------------------------------------------------- Ensembl
    async def _vep(self, client: httpx.AsyncClient, hgvs: str) -> Tuple[Optional[Dict], str]:
        """One Ensembl VEP HGVS query. Returns (first result, status message)."""
        url = f"{self.base_url}/vep/human/hgvs/{hgvs}"
        params = {"AlphaMissense": 1, "canonical": 1}
        last = "no response"
        for attempt in range(2):
            try:
                r = await client.get(url, params=params, headers={"Accept": "application/json"})
                if r.status_code == 200:
                    data = r.json()
                    return (data[0] if data else None), "ok"
                if r.status_code in (400, 404):
                    return None, f"HTTP {r.status_code}: {r.text[:160]}"
                last = f"HTTP {r.status_code}"
            except httpx.TimeoutException:
                last = "timeout"
            except httpx.HTTPError as e:
                last = f"{type(e).__name__}"
            if attempt == 0:
                await asyncio.sleep(2)
        return None, last

    @staticmethod
    def _extract_predictors(result: Dict) -> Dict:
        """SIFT/PolyPhen/AlphaMissense from the canonical transcript_consequence."""
        consequences = result.get("transcript_consequences", [])
        canonical = [c for c in consequences if c.get("canonical") == 1]
        ordered = canonical + [c for c in consequences if c not in canonical]
        out: Dict = {"consequence": result.get("most_severe_consequence")}
        for c in ordered:
            am = c.get("alphamissense")
            if "am_score" not in out and isinstance(am, dict) and am.get("am_pathogenicity") is not None:
                out["am_score"] = float(am["am_pathogenicity"])
            if "sift_score" not in out and c.get("sift_score") is not None:
                out["sift_score"] = float(c["sift_score"])
                out["sift_prediction"] = c.get("sift_prediction")
            if "polyphen_score" not in out and c.get("polyphen_score") is not None:
                out["polyphen_score"] = float(c["polyphen_score"])
                out["polyphen_prediction"] = c.get("polyphen_prediction")
            if "transcript_id" not in out and c.get("protein_start") is not None:
                out["transcript_id"] = c.get("transcript_id")
        return out

    # ------------------------------------------------------------------- main
    async def _predict(self, variant, protein_id, position, reference_aa, alternate_aa,
                       genome_build) -> ToolResult:
        accession: Optional[str] = None
        hgvs_candidates: List[str] = []
        ref = (reference_aa or "").strip().upper()[:1]
        alt = (alternate_aa or "").strip().upper()[:1]
        pos = None
        if position is not None:
            try:
                pos = int(position)
            except (TypeError, ValueError):
                return ToolResult(success=False, data=None, error=f"Invalid position: {position!r}")

        if variant and not (protein_id and pos and ref and alt):
            parsed = self._parse_protein_hgvs(variant)
            if parsed:
                protein_id, pos, ref, alt = parsed
            else:
                hgvs_candidates.append(variant.strip())  # genomic/cDNA HGVS: Ensembl only

        if protein_id and pos and ref and alt:
            pid = protein_id.strip()
            if is_uniprot_accession(pid):
                accession = pid.split("-")[0]
            elif ENSP_RE.match(pid):
                hgvs_candidates.append(f"{pid}:p.{ref}{pos}{alt}")
            elif GENE_SYMBOL_RE.match(pid):
                accession = gene_to_uniprot(pid)
                if not accession:
                    return ToolResult(success=False, data=None,
                                      error=f"Could not resolve gene symbol {pid!r} to a reviewed UniProt entry")
            else:
                hgvs_candidates.append(f"{pid}:p.{ref}{pos}{alt}")
        elif not hgvs_candidates:
            return ToolResult(
                success=False, data=None,
                error=("Provide protein_id (UniProt accession preferred) + position + "
                       "reference_aa + alternate_aa, or an HGVS 'variant' string."),
            )

        label = f"{accession}:p.{ref}{pos}{alt}" if accession else (hgvs_candidates[0] if hgvs_candidates else "")
        data: Dict = {"variant": label}

        local = None
        if accession:
            local = lookup_local(accession, pos, ref, alt)
            if local.get("found"):
                score = local["score"]
                data.update({
                    "alphamissense_score": round(score, 4),
                    "classification": _classify(score),
                    "confidence": _confidence(score),
                    "alphamissense_source": "local AlphaMissense table (Cheng et al. 2023)",
                })
            elif local.get("table_ref"):
                data["reference_check"] = local["reason"]
            # Ensembl candidates for SIFT/PolyPhen: UniProt-based HGVS first, then the
            # canonical isoform's Ensembl proteins (Ensembl rejects some UniProt IDs).
            hgvs_candidates.append(f"{accession}:p.{ref}{pos}{alt}")
            hgvs_candidates.extend(f"{ensp}:p.{ref}{pos}{alt}"
                                   for ensp in uniprot_to_ensembl_proteins(accession)[:2])

        ensembl_status = "not queried"
        predictors: Dict = {}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for hgvs in hgvs_candidates:
                result, ensembl_status = await self._vep(client, hgvs)
                if result is not None:
                    predictors = self._extract_predictors(result)
                    break
                if ensembl_status in ("timeout", "no response") or ensembl_status.startswith("HTTP 5"):
                    break  # service problem, not an ID problem -- don't burn more time

        if "alphamissense_score" not in data and predictors.get("am_score") is not None:
            score = predictors["am_score"]
            data.update({
                "alphamissense_score": round(score, 4),
                "classification": _classify(score),
                "confidence": _confidence(score),
                "alphamissense_source": "Ensembl VEP AlphaMissense plugin",
            })
        for key in ("sift_score", "sift_prediction", "polyphen_score", "polyphen_prediction",
                    "consequence", "transcript_id"):
            if predictors.get(key) is not None:
                data[key] = predictors[key]
        data["ensembl_vep"] = ensembl_status

        if "alphamissense_score" not in data:
            if "sift_score" in data or "polyphen_score" in data:
                data.update({"alphamissense_score": None, "classification": "no_data"})
                if local and not local.get("found"):
                    data["alphamissense_note"] = local.get("reason")
                return ToolResult(success=True, data=data, metadata={"genome_build": genome_build})
            reason = (local or {}).get("reason") or ensembl_status
            return ToolResult(success=False, data=None,
                              error=f"No AlphaMissense/SIFT/PolyPhen prediction for {label}: {reason}")

        data["thresholds"] = (f"AlphaMissense: <{AM_BENIGN_MAX} likely benign, "
                              f">{AM_PATHOGENIC_MIN} likely pathogenic")
        return ToolResult(success=True, data=data, metadata={"genome_build": genome_build})
