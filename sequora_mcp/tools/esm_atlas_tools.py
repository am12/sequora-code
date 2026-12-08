"""
ESM Atlas tools: residue-level ESMC sparse-autoencoder (SAE) features, ESMC-space
similarity search, and ESMFold2 structures.

What the model sees in a protein, and where. ESMC-6B's layer-60 hidden states are
decomposed by a sparse autoencoder (k=64 active features per residue, 16,384
features) into features that Biohub labelled with an agent-based workflow, e.g.
"Peptidoglycan catalytic cleft helix" or "Hydrophobic transmembrane helices". Each
feature has per-residue activations, so a label comes with the residues that drive
it. That is the residue-level evidence these tools expose:

- esm_sae_features: the protein's strongest features with their residue regions,
  and the features active at chosen residues (e.g. a variant position).
- esm_atlas_similarity_search: Atlas cluster representatives with a similar
  feature profile (cosine similarity), with each top hit's cluster Pfam
  composition. Complements sequence (MMseqs2/BLAST) and structure (Foldseek)
  search; it is not an alignment.
- esm_sae_feature_detail: one feature's description, activation pattern, exemplar
  families and top Swiss-Prot activators.
- ESMFold2 folds (used by esmfold_structure in structure_prediction_tools.py).

Source: Biohub ESM Atlas REST API, https://biohub.ai/esm/protein/api/v1alpha1
(public, no API key; "v1alpha1" means the interface may change). Coverage:

- Per-residue SAE features exist for sequences already in the Atlas (UniParc +
  MGnify, ~6.8B proteins), which covers UniProt, RefSeq and ENA translations.
  A novel sequence returns `not_found`; computing its features needs ESMC
  inference through the Biohub Platform API (billed, needs a key), which is not
  wired here.
- Similarity search and folding accept any sequence (fold: up to 700 residues).
- Biohub's biosecurity guardrails refuse some sequences (`restricted`). The tools
  report that as-is; do not trim or mutate a sequence to get around it.

Responses are cached under data/esm_atlas/ (keyed by the sequence's MD5, which is
also the Atlas protein id) so repeated benchmark runs see identical data. Set
SEQUORA_ESM_ATLAS_NO_CACHE=1 to bypass the cache.

References:
- ESMC SAEs: https://huggingface.co/biohub/ESMC-6B-sae-k64-codebook16384
- API: https://docs.biohub.ai/api/protein/atlas/overview
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import requests

from sequora_mcp.paths import DATA_DIR
from .base import BioinformaticsTool, ToolResult


ATLAS_URL = os.environ.get("SEQUORA_ESM_ATLAS_URL", "https://biohub.ai/esm/protein/api/v1alpha1")
CACHE_DIR = Path(os.environ.get(
    "SEQUORA_ESM_ATLAS_CACHE", DATA_DIR / "esm_atlas"))

SAE_MODEL = "ESMC-6B layer-60 SAE (16,384 features, k=64 per residue)"
#: Features requested per protein record; tools slice from this so one cached
#: record serves every top_k.
RECORD_TOPK = 50
#: Fold endpoint limit (HTTP 422 above it, checked 2026-11-05).
FOLD_MAX_LEN = 700
VALID_AA = set("ACDEFGHIKLMNPQRSTVWYXBUZO")

FEATURE_NOTE = (
    "SAE feature labels are agent-generated hypotheses from activation patterns across "
    "UniRef90 and Swiss-Prot, not curated annotations. Weigh them like a domain-family "
    "hit: supporting evidence for function or localisation, strongest when 'reliability' "
    "is high and the region matches other evidence. Positions are 1-based."
)


class AtlasError(Exception):
    """Atlas request failed; `code` is not_found, restricted, invalid_input or unavailable."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def clean_sequence(sequence: str) -> str:
    """Upper-case, strip whitespace and a trailing stop; reject non-amino-acid text."""
    seq = re.sub(r"\s+", "", sequence or "").upper().rstrip("*")
    if seq.startswith(">"):
        raise AtlasError("invalid_input", "Pass the bare amino-acid sequence, not FASTA")
    bad = sorted(set(seq) - VALID_AA)
    if bad:
        raise AtlasError("invalid_input", f"Non-amino-acid characters in sequence: {''.join(bad)}")
    if not seq:
        raise AtlasError("invalid_input", "Empty sequence")
    return seq


def protein_hash(sequence: str) -> str:
    """Atlas protein id: MD5 of the upper-cased sequence."""
    return hashlib.md5(sequence.encode()).hexdigest()


def reliability(value: float) -> str:
    """Biohub's label-reliability bands on the normalised activation."""
    if value >= 1.0:
        return "high"
    if value >= 0.5:
        return "moderate"
    return "low"


def _first_sentence(text: str, limit: int = 220) -> str:
    text = (text or "").strip()
    cut = re.split(r"(?<=[.;])\s", text, maxsplit=1)[0]
    return cut if len(cut) <= limit else cut[: limit - 3].rstrip() + "..."


def _literal_list(value) -> list:
    """Some feature-detail fields arrive as a Python-repr string of a list."""
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.startswith("["):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []
    return []


class ESMAtlasClient:
    """Thin REST client for the ESM Atlas with retries and an on-disk cache."""

    def __init__(self, base_url: str = ATLAS_URL, cache_dir: Path = CACHE_DIR,
                 timeout: float = 120.0, use_cache: Optional[bool] = None):
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout
        self.use_cache = (os.environ.get("SEQUORA_ESM_ATLAS_NO_CACHE") != "1"
                          if use_cache is None else use_cache)
        self._catalog: Optional[Dict[int, Dict]] = None

    # ── transport ────────────────────────────────────────────────────────────
    def _request(self, method: str, path: str, *, params=None, json_body=None):
        last = None
        for attempt in range(4):
            try:
                r = requests.request(method, f"{self.base_url}{path}", params=params,
                                     json=json_body, timeout=self.timeout,
                                     headers={"Accept": "application/json"})
            except (requests.Timeout, requests.ConnectionError) as exc:
                last = f"{type(exc).__name__}: {exc}"
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code == 200:
                return r.json()
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text[:200]
            if r.status_code == 404:
                raise AtlasError("not_found", str(detail))
            if r.status_code == 403:
                msg = detail.get("message") if isinstance(detail, dict) else detail
                raise AtlasError("restricted", f"Biohub guardrails restricted this protein ({msg})")
            if r.status_code == 422:
                msg = detail[0].get("msg") if isinstance(detail, list) and detail else detail
                raise AtlasError("invalid_input", str(msg))
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                wait = r.headers.get("Retry-After")
                time.sleep(float(wait) if wait and wait.isdigit() else 5 * (attempt + 1))
                continue
            raise AtlasError("unavailable", f"HTTP {r.status_code}: {detail}")
        raise AtlasError("unavailable", f"ESM Atlas unavailable after retries ({last})")

    def _cached(self, kind: str, key: str, fetch):
        path = self.cache_dir / kind / f"{key}.json.gz"
        if self.use_cache and path.exists():
            with gzip.open(path, "rt") as fh:
                return json.load(fh)
        data = fetch()
        if self.use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as fh:
                json.dump(data, fh)
            tmp.replace(path)
        return data

    # ── endpoints ────────────────────────────────────────────────────────────
    def protein(self, sequence: str, fold_on_miss: bool = True) -> Dict:
        """
        Atlas record for a sequence: features, per-residue activations, ESMFold2 structure.

        fold_on_miss=False skips computing a structure for an Atlas protein that
        has none yet. Features are unaffected either way (a sequence absent from
        the Atlas 404s regardless), so bulk coverage checks pass False rather
        than queue a fold per protein on a free public service. Cached
        separately, so a no-fold record is never served to a caller that needs
        per-residue pLDDT.
        """
        seq = clean_sequence(sequence)
        h = protein_hash(seq)
        key = h if fold_on_miss else f"{h}_nofold"
        return self._cached("proteins", key, lambda: self._request(
            "GET", f"/proteins/{h}",
            params={"topk_features": RECORD_TOPK,
                    "fold_on_miss": "true" if fold_on_miss else "false"}))

    def fold(self, sequence: str) -> Dict:
        """ESMFold2 prediction for any sequence up to 700 residues: pdb, ptm, plddt (0-1)."""
        seq = clean_sequence(sequence)
        if len(seq) > FOLD_MAX_LEN:
            raise AtlasError("invalid_input",
                             f"ESMFold2 endpoint folds up to {FOLD_MAX_LEN} residues ({len(seq)} given)")
        return self._cached("folds", protein_hash(seq), lambda: self._request(
            "POST", "/fold", json_body={"sequence": seq}))

    def similarity_search(self, sequence: str, top_k: int = 10, min_similarity: float = 0.5,
                          cluster_pct_characterized_max: Optional[int] = None) -> Dict:
        seq = clean_sequence(sequence)
        params = {"sequence": seq, "topk_results": top_k, "topk_features": 20,
                  "min_similarity": min_similarity, "include_cluster_info": "true"}
        if cluster_pct_characterized_max is not None:
            params["cluster_pct_characterized_max"] = cluster_pct_characterized_max
        key = protein_hash(seq) + "_" + hashlib.md5(
            json.dumps({k: v for k, v in params.items() if k != "sequence"},
                       sort_keys=True).encode()).hexdigest()[:10]
        return self._cached("similarity", key, lambda: self._request(
            "GET", "/similarity-search", params=params))

    def cluster(self, rep_hash: str) -> Dict:
        return self._cached("clusters", rep_hash, lambda: self._request(
            "GET", f"/clusters/{rep_hash}", params={"topk_features": 5}))

    def feature(self, index: int) -> Dict:
        return self._cached("features", str(int(index)), lambda: self._request(
            "GET", f"/features/{int(index)}"))

    def catalog(self) -> Dict[int, Dict]:
        """Label and description for all 16,384 features (one 7 MB download, then cached)."""
        if self._catalog is None:
            path = self.cache_dir / "sae_feature_catalog.json"
            if path.exists():
                raw = json.loads(path.read_text())
            else:
                raw = self._request("GET", "/features")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(raw))
            self._catalog = {int(f["feature_index"]): f for f in raw["data"]}
        return self._catalog

    def label(self, index: int) -> str:
        return self.catalog().get(int(index), {}).get("label", f"feature {index}")


# ── record helpers (shared with esmfold_structure) ───────────────────────────
def residue_activations(record: Dict) -> Dict[int, List[tuple]]:
    """{1-based position: [(feature, activation), ...] sorted high to low}."""
    pra = record.get("per_residue_activations") or {}
    idx, vals = pra.get("indices") or [[], []], pra.get("values") or []
    out: Dict[int, List[tuple]] = {}
    for res, feat, val in zip(idx[0], idx[1], vals):
        out.setdefault(int(res) + 1, []).append((int(feat), float(val)))
    for v in out.values():
        v.sort(key=lambda t: -t[1])
    return out


def format_regions(feature: Dict, sequence: str, limit: int = 3) -> List[str]:
    """Atlas residue_regions (0-based) as '45-129 (peak W110)' strings."""
    out = []
    for r in (feature.get("residue_regions") or [])[:limit]:
        s, e, p = r["start"] + 1, r["end"] + 1, r["peak_residue"] + 1
        aa = sequence[p - 1] if 0 < p <= len(sequence) else "?"
        out.append(f"{s}-{e} (peak {aa}{p})")
    return out


def _atlas_error_result(exc: AtlasError, what: str) -> ToolResult:
    hints = {
        "not_found": (
            "Sequence is not in the ESM Atlas (UniParc + MGnify). Per-residue SAE features "
            "for a novel sequence need ESMC inference (Biohub API key, not configured). "
            "esm_atlas_similarity_search and esmfold_structure still work on any sequence."),
        "restricted": (
            "Biohub's biosecurity guardrails refused this sequence. Report that; do not "
            "trim or mutate the sequence to get around it."),
    }
    msg = f"{what}: {exc}"
    if exc.code in hints:
        msg += f". {hints[exc.code]}"
    return ToolResult(success=False, data=None, error=msg,
                      metadata={"source": "ESM Atlas", "error_code": exc.code})


class ESMSAEFeaturesTool(BioinformaticsTool):
    """Strongest ESMC SAE features of a protein, their residue regions, and features at chosen residues."""

    def __init__(self, client: Optional[ESMAtlasClient] = None, **kwargs):
        super().__init__(**kwargs)
        self.client = client or ESMAtlasClient()

    @property
    def schema(self) -> Dict:
        return {
            "name": "esm_sae_features",
            "description": (
                "Residue-level ESMC protein-language-model features (sparse autoencoder) for a "
                "protein in the ESM Atlas: labelled features with the residue regions that "
                "drive them, and the features active at given positions."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {"type": "string", "description": "Protein sequence (one-letter)"},
                    "positions": {"type": "array", "items": {"type": "integer"},
                                  "description": "Optional 1-based residues to describe (max 20)"},
                    "top_k": {"type": "integer", "default": 10,
                              "description": "Protein-level features to return (max 30)"},
                },
                "required": ["sequence"],
            },
        }

    def real_execute(self, sequence: str, positions: Optional[Sequence[int]] = None,
                     top_k: int = 10, per_residue: int = 5, **kwargs) -> ToolResult:
        try:
            seq = clean_sequence(sequence)
            record = self.client.protein(seq)
            catalog = self.client.catalog()
        except AtlasError as exc:
            return _atlas_error_result(exc, "ESM Atlas SAE features unavailable")

        top_k = max(1, min(int(top_k or 10), 30))
        features = []
        for f in (record.get("sae_features") or [])[:top_k]:
            value = float(f.get("value", 0.0))
            features.append({
                "feature": f["feature_index"],
                "label": f.get("label") or catalog.get(f["feature_index"], {}).get("label"),
                "activation": round(value, 3),
                "reliability": reliability(value),
                "regions": format_regions(f, seq),
                "summary": _first_sentence(
                    f.get("description") or catalog.get(f["feature_index"], {}).get("description", "")),
            })

        plddt = record.get("residues_plddt") or []
        data = {
            "model": SAE_MODEL,
            "sequence_length": len(seq),
            "top_features": features,
        }
        # The Atlas record names the exact protein (UniParc/MGnify accession and
        # header). That is an identity lookup, not computed evidence, so a
        # benchmark that withholds the target's identity -- CAFA's
        # target-withheld protocol, where the prompt forbids identifying the
        # target to recall its curated labels -- must be able to turn it off
        # while still receiving the features themselves.
        if os.environ.get("SEQUORA_ESM_ATLAS_ANONYMOUS") == "1":
            data["atlas_entry"] = "withheld (SEQUORA_ESM_ATLAS_ANONYMOUS=1)"
        else:
            data["atlas_entry"] = {"accession": record.get("accession"),
                                   "source": record.get("source")}
        if positions:
            by_res = residue_activations(record)
            peaks = {}
            for f in record.get("sae_features") or []:
                for r in f.get("residue_regions") or []:
                    peaks.setdefault(r["peak_residue"] + 1, set()).add(f["feature_index"])
            residues = []
            for pos in list(dict.fromkeys(int(p) for p in positions))[:20]:
                if not 1 <= pos <= len(seq):
                    residues.append({"position": pos, "error": f"outside 1-{len(seq)}"})
                    continue
                active = [(fi, v) for fi, v in by_res.get(pos, []) if v >= 0.1][:per_residue]
                entry = {
                    "position": pos,
                    "residue": seq[pos - 1],
                    "features": [{
                        "feature": fi,
                        "label": catalog.get(fi, {}).get("label", f"feature {fi}"),
                        "activation": round(v, 3),
                        "reliability": reliability(v),
                        **({"peak_of_region": True} if fi in peaks.get(pos, set()) else {}),
                    } for fi, v in active],
                }
                if len(plddt) == len(seq):
                    entry["esmfold2_plddt"] = round(100 * float(plddt[pos - 1]), 1)
                if not active:
                    entry["note"] = "no feature above 0.1 at this residue (weakly characterised position)"
                residues.append(entry)
            data["residues"] = residues
        data["interpretation"] = FEATURE_NOTE
        return ToolResult(success=True, data=data, metadata={
            "source": "ESM Atlas", "protein_hash": record.get("protein_hash")})


class ESMAtlasSimilarityTool(BioinformaticsTool):
    """Atlas proteins whose ESMC SAE feature profile resembles the query's."""

    def __init__(self, client: Optional[ESMAtlasClient] = None, **kwargs):
        super().__init__(**kwargs)
        self.client = client or ESMAtlasClient()

    @property
    def schema(self) -> Dict:
        return {
            "name": "esm_atlas_similarity_search",
            "description": (
                "Search the ESM Atlas for cluster representatives with a similar ESMC SAE feature "
                "profile (cosine similarity, not alignment). Top hits carry their cluster's Pfam "
                "composition and fraction characterised."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {"type": "string", "description": "Protein sequence, up to 2,048 residues"},
                    "top_k": {"type": "integer", "default": 10, "description": "Hits to return (max 25)"},
                    "min_similarity": {"type": "number", "default": 0.5},
                    "uncharacterized_only": {"type": "boolean", "default": False},
                },
                "required": ["sequence"],
            },
        }

    def real_execute(self, sequence: str, top_k: int = 10, min_similarity: float = 0.5,
                     uncharacterized_only: bool = False, cluster_details: int = 3,
                     **kwargs) -> ToolResult:
        try:
            seq = clean_sequence(sequence)
            if len(seq) > 2048:
                raise AtlasError("invalid_input", f"similarity search takes up to 2,048 residues ({len(seq)} given)")
            res = self.client.similarity_search(
                seq, top_k=max(1, min(int(top_k or 10), 25)),
                min_similarity=float(min_similarity if min_similarity is not None else 0.5),
                cluster_pct_characterized_max=0 if uncharacterized_only else None)
            catalog = self.client.catalog()
        except AtlasError as exc:
            return _atlas_error_result(exc, "ESM Atlas similarity search failed")

        qhash = protein_hash(seq)
        hits, identical = [], 0
        for h in res.get("similar_proteins") or []:
            if h.get("protein_hash") == qhash:
                identical += 1  # the query itself; says nothing new
                continue
            hit = {
                "accession": h.get("protein_accession"),
                "protein_name": h.get("protein_name"),
                "similarity": round(float(h.get("similarity_score", 0.0)), 3),
                "length": h.get("sequence_length"),
                "cluster_size": h.get("cluster_size"),
            }
            if h.get("mean_plddt") is not None:
                hit["mean_plddt"] = round(100 * float(h["mean_plddt"]), 1)
            hit["_hash"] = h.get("protein_hash")
            hits.append(hit)

        for hit in hits[:max(0, int(cluster_details))]:
            try:
                c = self.client.cluster(hit["_hash"])
            except AtlasError:
                continue
            pfam = sorted((c.get("cluster_top_pfam_domains") or {}).items(),
                          key=lambda kv: -kv[1].get("count", 0))[:3]
            hit["cluster"] = {
                "pct_characterized": c.get("cluster_pct_characterized"),
                "top_pfam": [f"{pid} {v.get('name')} ({v.get('count')}/{c.get('cluster_size')})"
                             for pid, v in pfam],
                "taxonomy": (c.get("cluster_taxonomy_info") or {}).get("name"),
            }
        for hit in hits:
            hit.pop("_hash", None)

        shared = [{
            "feature": f["feature_index"],
            "label": catalog.get(f["feature_index"], {}).get("label", f"feature {f['feature_index']}"),
            "hits_with_feature": f.get("occurrence_count"),
            "mean_activation": round(float(f.get("mean_activation", 0.0)), 3),
        } for f in (res.get("top_features_across_results") or [])[:8]]

        data = {
            "method": "cosine similarity of ESMC SAE feature profiles vs ESM Atlas cluster "
                      "representatives (not sequence alignment)",
            "query_in_atlas": res.get("protein_hash") is not None,
            "num_hits": len(hits),
            "hits": hits,
            "features_shared_by_hits": shared,
            "interpretation": (
                "A hit means ESMC sees a similar mix of features, which can reflect shared "
                "function, fold, or shared generic traits (signal peptide, disorder, "
                "transmembrane helices). On full-length queries the top hit was same-family "
                "in 5/5 reference proteins at 0.87-0.95; below ~0.4 hits are usually generic. "
                "Use the hits' cluster Pfam composition and names as candidate hypotheses and "
                "confirm with domain or homology evidence. Scores are computed over the whole "
                "sequence: a trimmed or partial query scores much lower (lysozyme 0.934 "
                "full-length vs 0.353 with its signal peptide removed), so a low score on a "
                "hand-trimmed sequence is not evidence of novelty."
            ),
        }
        if identical:
            data["identical_sequence_hits_removed"] = identical
        if res.get("restricted_count"):
            data["restricted_hits_withheld"] = res["restricted_count"]
        return ToolResult(success=True, data=data, metadata={"source": "ESM Atlas"})


class ESMSAEFeatureDetailTool(BioinformaticsTool):
    """What one ESMC SAE feature represents."""

    def __init__(self, client: Optional[ESMAtlasClient] = None, **kwargs):
        super().__init__(**kwargs)
        self.client = client or ESMAtlasClient()

    @property
    def schema(self) -> Dict:
        return {
            "name": "esm_sae_feature_detail",
            "description": (
                "Explain one ESMC SAE feature (0-16383): description, activation pattern, "
                "category, exemplar families, top Swiss-Prot activators, related features."
            ),
            "input_schema": {
                "type": "object",
                "properties": {"feature_index": {"type": "integer"}},
                "required": ["feature_index"],
            },
        }

    def real_execute(self, feature_index: int, **kwargs) -> ToolResult:
        try:
            idx = int(feature_index)
            if not 0 <= idx < 16384:
                raise AtlasError("invalid_input", "feature_index must be 0-16383")
            f = self.client.feature(idx)
        except (AtlasError, ValueError, TypeError) as exc:
            if isinstance(exc, AtlasError):
                return _atlas_error_result(exc, "SAE feature lookup failed")
            return ToolResult(success=False, data=None, error=f"Invalid feature_index: {feature_index!r}")

        top_sp = [d.get("uniprot_id") for d in _literal_list(f.get("top_swissprot_activations"))[:10]]
        neighbours = [{"feature": n, "label": self.client.label(n)}
                      for n in _literal_list(f.get("decoder_nearest_neighbors"))[:5]]
        data = {
            "feature": idx,
            "label": f.get("label"),
            "category": f.get("category"),
            "summary": f.get("summary"),
            "activation_pattern": f.get("activation_pattern"),
            "exemplar_families": (f.get("exemplar_protein_families") or "")[:1500],
            "uniref90_proteins_with_feature": f.get("uniref90_frequency"),
            "top_swissprot_activators": top_sp,
            "related_features": neighbours,
        }
        return ToolResult(success=True, data=data, metadata={"source": "ESM Atlas", "model": SAE_MODEL})
