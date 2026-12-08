"""
Local human gene reference: symbol / alias / Ensembl ID / NCBI ID -> chromosome,
gene type and official symbol.

query_ensembl_gene goes to Ensembl's REST API, which (a) is down or timing out
often enough to sink whole benchmark runs (GeneTuring 2026-08-24: 500/503 on 5/5
probes), (b) knows only current Ensembl names, so retired clone-based lncRNA
names (RP11-255A11.4, CTB-56J15.1, LA16c-329F2.2) return 400, and (c) has no
record of NCBI-only genes (LOC124907937). This tool answers the same identity
questions from local tables:

- NCBI Gene `Homo_sapiens.gene_info` -- official symbol, synonyms, chromosome,
  map location, type_of_gene (protein-coding / ncRNA / pseudo / ...), Ensembl,
  HGNC and OMIM cross-references. Includes LOC genes.
- GENCODE gene tables for releases v19 (2013, GRCh37) through v47 (2024), so a
  name that was current in any of them still resolves to its chromosome and type.

Data are built by data/gene_reference/build_gene_reference.sh.
"""

import csv
import gzip
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional

from sequora_mcp.paths import DATA_DIR
from .base import BioinformaticsTool, ToolResult

REF_DIR = DATA_DIR / "gene_reference"
GENCODE_RELEASES = [47, 44, 38, 32, 27, 24, 19]  # newest first; v19 is GRCh37

_ENSG_RE = re.compile(r"^ENSG\d{11}(?:\.\d+)?$", re.IGNORECASE)


def _chrom(value: str) -> str:
    v = (value or "").strip()
    if not v or v == "-":
        return ""
    if "|" in v:  # NCBI lists several for pseudoautosomal / multi-location genes
        return "|".join(_chrom(x) for x in v.split("|"))
    v = v[3:] if v.lower().startswith("chr") else v
    return "chrM" if v in ("MT", "M") else f"chr{v}"


class _GeneIndex:
    """Lazily loaded, process-wide indexes over the reference tables."""

    _lock = threading.Lock()
    _loaded = False

    by_symbol: Dict[str, dict] = {}
    by_symbol_ci: Dict[str, List[dict]] = {}
    by_synonym: Dict[str, List[dict]] = {}
    by_gene_id: Dict[str, dict] = {}
    by_ensembl: Dict[str, dict] = {}
    gencode_by_name: Dict[str, List[dict]] = {}
    gencode_by_id: Dict[str, List[dict]] = {}

    @classmethod
    def load(cls) -> None:
        with cls._lock:
            if cls._loaded:
                return
            info = REF_DIR / "Homo_sapiens.gene_info.gz"
            if not info.exists():
                raise FileNotFoundError(
                    f"{info} missing -- run data/gene_reference/build_gene_reference.sh")
            with gzip.open(info, "rt") as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                for row in reader:
                    xrefs = {}
                    for x in (row.get("dbXrefs") or "").split("|"):
                        if ":" in x:
                            db, _, acc = x.partition(":")
                            xrefs.setdefault(db, acc)
                    rec = {
                        "official_symbol": row["Symbol"],
                        "ncbi_gene_id": row["GeneID"],
                        "chromosome": _chrom(row.get("chromosome", "")),
                        "map_location": row.get("map_location", "-"),
                        "gene_type": row.get("type_of_gene"),
                        "description": row.get("description"),
                        "nomenclature_status": row.get("Nomenclature_status"),
                        "synonyms": [s for s in (row.get("Synonyms") or "").split("|") if s and s != "-"],
                        "ensembl_id": xrefs.get("Ensembl"),
                        "hgnc_id": xrefs.get("HGNC", "").replace("HGNC:", "") or None,
                        "mim": xrefs.get("MIM"),
                    }
                    cls.by_symbol[rec["official_symbol"]] = rec
                    cls.by_symbol_ci.setdefault(rec["official_symbol"].upper(), []).append(rec)
                    cls.by_gene_id[rec["ncbi_gene_id"]] = rec
                    if rec["ensembl_id"]:
                        cls.by_ensembl[rec["ensembl_id"]] = rec
                    for syn in rec["synonyms"]:
                        cls.by_synonym.setdefault(syn.upper(), []).append(rec)
            for rel in GENCODE_RELEASES:
                path = REF_DIR / f"gencode_genes_v{rel}.tsv.gz"
                if not path.exists():
                    continue
                with gzip.open(path, "rt") as fh:
                    for line in fh:
                        gid, name, gtype, chrom, start, end = line.rstrip("\n").split("\t")
                        rec = {"release": f"GENCODE v{rel}" + (" (GRCh37)" if rel == 19 else ""),
                               "ensembl_id": gid.split(".")[0], "gene_name": name,
                               "gene_type": gtype, "chromosome": _chrom(chrom),
                               "start": int(start), "end": int(end)}
                        cls.gencode_by_name.setdefault(name.upper(), []).append(rec)
                        cls.gencode_by_id.setdefault(rec["ensembl_id"], []).append(rec)
            cls._loaded = True


def _ncbi_view(rec: dict, matched_as: str) -> dict:
    out = {k: v for k, v in rec.items() if v not in (None, "", "-", [])}
    out["synonyms"] = rec["synonyms"][:12]
    out["matched_as"] = matched_as
    out["source"] = "NCBI Gene"
    return out


def _gencode_view(recs: List[dict]) -> dict:
    """Collapse one gene's GENCODE records across releases."""
    newest = recs[0]
    names = []
    for r in recs:
        if r["gene_name"] not in names:
            names.append(r["gene_name"])
    return {
        "source": "GENCODE",
        "ensembl_id": newest["ensembl_id"],
        "gene_name_in_newest_release": newest["gene_name"],
        "names_across_releases": names,
        "gene_type": newest["gene_type"],
        "chromosome": newest["chromosome"],
        "location_newest": f"{newest['chromosome']}:{newest['start']}-{newest['end']} ({newest['release']})",
        "releases": [r["release"] for r in recs],
    }


class GeneReferenceTool(BioinformaticsTool):
    """Resolve a human gene identifier to its official symbol, chromosome and type."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "lookup_gene",
            "description": (
                "Resolve a human gene symbol, alias, Ensembl gene ID (ENSG...), NCBI Gene ID or "
                "LOC/clone-based name to its official symbol, chromosome, map location and gene "
                "type (protein-coding, ncRNA, pseudogene, ...), from local NCBI Gene and GENCODE "
                "(v19-v47) tables. Works offline; resolves retired names."
            ),
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Gene symbol, alias or ID"}},
                "required": ["query"],
            },
        }

    def real_execute(self, query: str, **kwargs) -> ToolResult:
        q = (query or "").strip()
        if not q:
            return ToolResult(success=False, data=None, error="Empty query")
        try:
            _GeneIndex.load()
        except FileNotFoundError as e:
            return ToolResult(success=False, data=None, error=str(e))
        idx = _GeneIndex
        matches: List[dict] = []
        seen_ncbi = set()

        def add_ncbi(rec: dict, how: str) -> None:
            if rec["ncbi_gene_id"] not in seen_ncbi:
                seen_ncbi.add(rec["ncbi_gene_id"])
                matches.append(_ncbi_view(rec, how))

        if _ENSG_RE.match(q):
            ensg = q.split(".")[0].upper()
            if ensg in idx.by_ensembl:
                add_ncbi(idx.by_ensembl[ensg], "Ensembl ID cross-reference")
            if ensg in idx.gencode_by_id:
                matches.append(_gencode_view(idx.gencode_by_id[ensg]))
        elif q.isdigit() and q in idx.by_gene_id:
            add_ncbi(idx.by_gene_id[q], "NCBI Gene ID")
        else:
            if q in idx.by_symbol:
                add_ncbi(idx.by_symbol[q], "official symbol")
            for rec in idx.by_symbol_ci.get(q.upper(), []):
                add_ncbi(rec, "official symbol (case-insensitive)")
            for rec in idx.by_synonym.get(q.upper(), []):
                add_ncbi(rec, "synonym/alias")
            gencode = idx.gencode_by_name.get(q.upper(), [])
            if gencode:
                by_id: Dict[str, List[dict]] = {}
                for r in gencode:
                    by_id.setdefault(r["ensembl_id"], []).append(r)
                for recs in by_id.values():
                    view = _gencode_view(recs)
                    ncbi = idx.by_ensembl.get(view["ensembl_id"])
                    if ncbi:
                        view["current_ncbi_symbol"] = ncbi["official_symbol"]
                    matches.append(view)

        if not matches:
            return ToolResult(
                success=True,
                data={"query": q, "matches": [],
                      "message": "Not found in NCBI Gene or GENCODE v19-v47."},
            )
        return ToolResult(
            success=True,
            data={"query": q, "n_matches": len(matches), "matches": matches[:8],
                  "note": ("An alias can belong to several genes; 'official symbol' matches "
                           "outrank 'synonym/alias' matches.")},
            metadata={"sources": "NCBI Gene (Homo_sapiens.gene_info) + GENCODE v19-v47"},
        )
