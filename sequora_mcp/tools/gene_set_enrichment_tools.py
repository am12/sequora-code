"""
Gene-set over-representation analysis against MSigDB GO biological-process sets.

Sequora's GO tools all take one protein; nothing could answer "which GO process is
enriched in this list of genes?", so that question was handled by an ad-hoc curl
to g:Profiler from Bash, outside the tool framework. This tool does the standard
hypergeometric over-representation test locally against the MSigDB C5 GO:BP
collection (the gene sets GSEA users enrich against), for a chosen MSigDB release.

GO changes between releases -- terms get merged and obsoleted (e.g. the
histone-modification-specific terms removed in 2023) -- so the release is a
parameter. Available: 2025.1 (default), 2023.1, 7.5.1 (2022).

Data: data/gene_reference/c5.go.bp.v*.gmt, built by
data/gene_reference/build_gene_reference.sh.
"""

import math
import threading
from pathlib import Path
from typing import Dict, List, Tuple

from sequora_mcp.paths import DATA_DIR
from .base import BioinformaticsTool, ToolResult

REF_DIR = DATA_DIR / "gene_reference"
MSIGDB_FILES = {
    "2025.1": "c5.go.bp.v2025.1.Hs.symbols.gmt",
    "2023.1": "c5.go.bp.v2023.1.Hs.symbols.gmt",
    "7.5.1": "c5.go.bp.v7.5.1.symbols.gmt",
}
DEFAULT_VERSION = "2025.1"


def _readable(name: str) -> str:
    for prefix in ("GOBP_", "GOCC_", "GOMF_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name.replace("_", " ").lower()


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def hypergeom_sf(k: int, universe: int, set_size: int, draws: int) -> float:
    """P(X >= k) for X ~ Hypergeometric(universe, set_size, draws)."""
    upper = min(set_size, draws)
    if k > upper:
        return 0.0
    denom = _log_comb(universe, draws)
    terms = [_log_comb(set_size, i) + _log_comb(universe - set_size, draws - i) - denom
             for i in range(k, upper + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


class _Collections:
    _lock = threading.Lock()
    loaded: Dict[str, Tuple[List[Tuple[str, frozenset]], frozenset]] = {}

    @classmethod
    def get(cls, version: str):
        with cls._lock:
            if version not in cls.loaded:
                path = REF_DIR / MSIGDB_FILES[version]
                if not path.exists():
                    raise FileNotFoundError(
                        f"{path} missing -- run data/gene_reference/build_gene_reference.sh")
                sets, universe = [], set()
                for line in path.read_text().splitlines():
                    parts = line.split("\t")
                    genes = frozenset(g.upper() for g in parts[2:] if g)
                    sets.append((parts[0], genes))
                    universe |= genes
                cls.loaded[version] = (sets, frozenset(universe))
            return cls.loaded[version]


class GeneSetEnrichmentTool(BioinformaticsTool):
    """Hypergeometric GO:BP over-representation for a human gene list (MSigDB C5)."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "gene_set_enrichment",
            "description": (
                "Which GO biological processes are over-represented in a list of human genes? "
                "Hypergeometric test against MSigDB C5 GO:BP gene sets (release selectable), "
                "ranked by p-value then by set size (most specific first)."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "genes": {"type": "string", "description": "Gene symbols, comma- or space-separated"},
                    "msigdb_version": {"type": "string", "enum": list(MSIGDB_FILES), "default": DEFAULT_VERSION},
                    "top_n": {"type": "integer", "default": 10},
                },
                "required": ["genes"],
            },
        }

    def real_execute(self, genes, msigdb_version: str = DEFAULT_VERSION, top_n: int = 10,
                     **kwargs) -> ToolResult:
        if isinstance(genes, (list, tuple)):
            tokens = [str(g) for g in genes]
        else:
            tokens = str(genes or "").replace(",", " ").replace(";", " ").split()
        query = []
        for g in tokens:
            g = g.strip().upper()
            if g and g not in query:
                query.append(g)
        if not query:
            return ToolResult(success=False, data=None, error="No genes given")
        version = str(msigdb_version or DEFAULT_VERSION)
        if version not in MSIGDB_FILES:
            return ToolResult(success=False, data=None,
                              error=f"Unknown msigdb_version {version!r}; available: {list(MSIGDB_FILES)}")
        try:
            sets, universe = _Collections.get(version)
        except FileNotFoundError as e:
            return ToolResult(success=False, data=None, error=str(e))

        found = [g for g in query if g in universe]
        missing = [g for g in query if g not in universe]
        if not found:
            return ToolResult(success=False, data=None,
                              error=f"None of the genes are in MSigDB {version} GO:BP: {missing[:20]}")
        qset = frozenset(found)
        n_univ, n_draw = len(universe), len(found)
        scored = []
        for name, members in sets:
            k = len(qset & members)
            if k == 0:
                continue
            p = hypergeom_sf(k, n_univ, len(members), n_draw)
            scored.append((p, len(members), name, k, members))
        scored.sort(key=lambda t: (t[0], t[1]))
        m = len(sets)
        top_n = max(1, min(int(top_n or 10), 50))
        results = []
        for rank, (p, size, name, k, members) in enumerate(scored[:top_n], 1):
            results.append({
                "rank": rank,
                "term": _readable(name),
                "msigdb_name": name,
                "overlap": k,
                "set_size": size,
                "query_coverage": f"{k}/{n_draw}",
                "p_value": float(f"{p:.3g}"),
                "fdr_bh": float(f"{min(1.0, p * m / rank):.3g}"),
                "overlapping_genes": sorted(qset & members)[:25],
            })
        return ToolResult(
            success=True,
            data={"msigdb_version": version, "collection": "C5 GO:BP", "n_query_genes": len(query),
                  "n_in_collection": n_draw, "genes_not_in_collection": missing[:30],
                  "universe_size": n_univ, "results": results},
            metadata={"source": f"MSigDB {version} c5.go.bp", "test": "hypergeometric (one-sided)"},
        )
