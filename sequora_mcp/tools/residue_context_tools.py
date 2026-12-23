"""
Residue-level context for one position in a protein.

Domain tools (InterPro, HMMER) say which domain a residue falls in. For judging a
substitution, the more useful question is what that exact residue does: is it a
catalytic residue, a metal ligand, a phosphorylation or ubiquitination site, part of
a disulfide, inside a transmembrane helix or a disordered tail? This tool answers
that from two sources:

- UniProtKB feature annotations overlapping the position, plus annotated sites
  within a small window around it.
- AlphaFold DB per-residue confidence (pLDDT) at the position. Low pLDDT (<50) is a
  good proxy for intrinsic disorder, where substitutions are usually tolerated.

UniProt's per-substitution outcome annotations ("Mutagenesis", "Natural variant")
are deliberately NOT returned. Those are curated results for specific amino-acid
changes -- the kind of record a variant-effect benchmark is built from -- so
returning them would answer a variant question by lookup rather than by evidence
about the residue. Use search_variant_literature to read the primary experiments.

References:
- UniProt REST API, https://rest.uniprot.org
- AlphaFold DB API, https://alphafold.ebi.ac.uk/api-docs
"""

import time
from typing import Dict, List, Optional

import requests

from .base import BioinformaticsTool, ToolResult


UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/{acc}.json"
ALPHAFOLD_URL = "https://alphafold.ebi.ac.uk/api/prediction/{acc}"

#: Per-substitution outcome records -- never returned (see module docstring).
EXCLUDED_TYPES = {
    "Mutagenesis", "Natural variant", "Sequence conflict", "Alternative sequence",
    "Sequence uncertainty", "Non-adjacent residues", "Non-terminal residue",
    "Non-standard residue",
}
#: Single-residue functional annotations worth reporting even when only nearby.
SITE_TYPES = {
    "Active site", "Binding site", "Site", "Metal binding", "Modified residue",
    "Cross-link", "Glycosylation", "Lipidation", "Disulfide bond",
}
SECONDARY_TYPES = {"Helix", "Beta strand", "Turn"}


def _feature_dict(f: Dict) -> Dict:
    loc = f.get("location", {})
    out = {
        "type": f.get("type"),
        "start": loc.get("start", {}).get("value"),
        "end": loc.get("end", {}).get("value"),
    }
    desc = f.get("description") or ""
    ligand = (f.get("ligand") or {}).get("name")
    if ligand:
        desc = f"{desc}; ligand: {ligand}" if desc else f"ligand: {ligand}"
    if desc:
        out["description"] = desc[:200]
    return out


def _plddt_label(v: float) -> str:
    if v >= 90:
        return "very high confidence (ordered)"
    if v >= 70:
        return "confident (ordered)"
    if v >= 50:
        return "low confidence"
    return "very low confidence (likely disordered)"


class ResidueContextTool(BioinformaticsTool):
    """Functional and structural annotations at one residue of a UniProt protein."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.timeout = kwargs.get("timeout", 30.0)

    @property
    def schema(self) -> Dict:
        return {
            "name": "get_residue_context",
            "description": (
                "Describe one residue of a protein: UniProt features at that position "
                "(active/binding/metal sites, PTM sites, disulfides, domains, motifs, "
                "transmembrane/topology, secondary structure), annotated sites within "
                "+/- window residues, and AlphaFold pLDDT (low = likely disordered). "
                "Does not return per-substitution mutagenesis or variant records."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "uniprot_accession": {"type": "string", "description": "e.g. 'P04637'"},
                    "position": {"type": "integer", "description": "1-based residue number"},
                    "reference_aa": {
                        "type": "string",
                        "description": "Optional expected residue (one letter), checked against UniProt",
                    },
                    "window": {"type": "integer", "default": 5},
                },
                "required": ["uniprot_accession", "position"],
            },
        }

    def _get_json(self, url: str) -> Optional[object]:
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=self.timeout,
                                 headers={"Accept": "application/json"})
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                if not r.ok:
                    return None
                return r.json()
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
        return None

    def _alphafold_plddt(self, acc: str, position: int, window: int) -> Optional[Dict]:
        entries = self._get_json(ALPHAFOLD_URL.format(acc=acc))
        if not isinstance(entries, list) or not entries:
            return None
        # Use the canonical full-length model for this accession.
        entry = next((e for e in entries if e.get("uniprotAccession") == acc), entries[0])
        doc_url = entry.get("plddtDocUrl")
        if not doc_url:
            return None
        doc = self._get_json(doc_url)
        if not isinstance(doc, dict):
            return None
        nums, scores = doc.get("residueNumber", []), doc.get("confidenceScore", [])
        by_pos = dict(zip(nums, scores))
        if position not in by_pos:
            return None
        win = [by_pos[p] for p in range(position - window, position + window + 1) if p in by_pos]
        value = float(by_pos[position])
        return {
            "plddt": round(value, 1),
            "interpretation": _plddt_label(value),
            "mean_plddt_window": round(sum(win) / len(win), 1) if win else None,
            "model": entry.get("entryId"),
        }

    def real_execute(
        self,
        uniprot_accession: str,
        position: int,
        reference_aa: Optional[str] = None,
        window: int = 5,
        **kwargs,
    ) -> ToolResult:
        acc = (uniprot_accession or "").strip().split("-")[0].split(".")[0]
        try:
            position = int(position)
        except (TypeError, ValueError):
            return ToolResult(success=False, data=None, error=f"Invalid position: {position!r}")
        window = max(0, min(int(window or 5), 25))

        entry = self._get_json(UNIPROT_URL.format(acc=acc))
        if not isinstance(entry, dict) or "sequence" not in entry:
            return ToolResult(success=False, data=None,
                              error=f"UniProt entry {acc!r} not found or UniProt unavailable")

        seq = entry["sequence"]["value"]
        if not 1 <= position <= len(seq):
            return ToolResult(success=False, data=None,
                              error=f"Position {position} outside {acc} (length {len(seq)})")
        residue = seq[position - 1]

        at_position: List[Dict] = []
        nearby: List[Dict] = []
        secondary = None
        for f in entry.get("features", []):
            ftype = f.get("type")
            if ftype in EXCLUDED_TYPES:
                continue
            fd = _feature_dict(f)
            s, e = fd["start"], fd["end"]
            if s is None or e is None:
                continue
            if ftype == "Disulfide bond":
                # start/end are the two bonded cysteines, not a span.
                if position in (s, e):
                    fd["partner"] = e if position == s else s
                    at_position.append(fd)
                elif min(abs(position - s), abs(position - e)) <= window:
                    fd["offset"] = min(s - position, e - position, key=abs)
                    nearby.append(fd)
                continue
            if ftype in SECONDARY_TYPES:
                if s <= position <= e:
                    secondary = ftype
                continue
            if ftype == "Chain":
                continue  # spans the whole mature protein; says nothing about the residue
            if s <= position <= e:
                at_position.append(fd)
            elif ftype in SITE_TYPES and min(abs(position - s), abs(position - e)) <= window:
                fd["offset"] = min(s - position, e - position, key=abs)
                nearby.append(fd)

        genes = entry.get("genes") or [{}]
        data = {
            "accession": acc,
            "gene": (genes[0].get("geneName") or {}).get("value"),
            "protein_name": ((entry.get("proteinDescription") or {}).get("recommendedName") or {})
                            .get("fullName", {}).get("value"),
            "length": len(seq),
            "position": position,
            "residue": residue,
            "local_sequence": seq[max(0, position - 8):position - 1] + f"[{residue}]" + seq[position:position + 7],
            "at_position": at_position,
            "functional_sites_nearby": sorted(nearby, key=lambda d: abs(d.get("offset", 0))),
            "secondary_structure": secondary,
            "alphafold": self._alphafold_plddt(acc, position, window),
            "not_reported": "UniProt Mutagenesis/Natural variant records (by design)",
        }
        if reference_aa:
            data["reference_matches"] = reference_aa.strip().upper()[:1] == residue
        return ToolResult(success=True, data=data, metadata={"source": "UniProt + AlphaFold DB"})
