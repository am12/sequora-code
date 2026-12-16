"""
TRRUST v2: literature-curated human transcription factor -> target regulation.

Sequora had no TF-target database; questions like "does YBX1 activate or repress
CDC20?" were answered from web search and PubMed alone. TRRUST v2 (Han et al.,
NAR 2018) curates 8,444 human TF-target interactions from 11,237 PubMed articles,
each with a mode of regulation (Activation, Repression or Unknown) and the PMIDs
supporting it.

Data: data/gene_reference/trrust_rawdata.human.tsv
(https://www.grnpedia.org/trrust/data/trrust_rawdata.human.tsv), built by
data/gene_reference/build_gene_reference.sh.
"""

import threading
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from sequora_mcp.paths import DATA_DIR
from .base import BioinformaticsTool, ToolResult

TRRUST_FILE = DATA_DIR / "gene_reference" / "trrust_rawdata.human.tsv"


class _Trrust:
    _lock = threading.Lock()
    rows: Optional[List[dict]] = None

    @classmethod
    def load(cls) -> List[dict]:
        with cls._lock:
            if cls.rows is None:
                if not TRRUST_FILE.exists():
                    raise FileNotFoundError(
                        f"{TRRUST_FILE} missing -- run data/gene_reference/build_gene_reference.sh")
                rows = []
                for line in TRRUST_FILE.read_text().splitlines():
                    parts = line.split("\t")
                    if len(parts) >= 3:
                        rows.append({"tf": parts[0], "target": parts[1], "mode": parts[2],
                                     "pmids": parts[3].split(";") if len(parts) > 3 and parts[3] else []})
                cls.rows = rows
        return cls.rows


class TRRUSTTool(BioinformaticsTool):
    """Curated TF -> target regulation (Activation/Repression) from TRRUST v2."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_trrust",
            "description": (
                "Literature-curated human transcription factor -> target gene regulation from "
                "TRRUST v2, with the mode (Activation / Repression / Unknown) and supporting "
                "PMIDs. Give a TF, a target, or both."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "tf": {"type": "string", "description": "Transcription factor symbol, e.g. 'ETV4'"},
                    "target": {"type": "string", "description": "Target gene symbol, e.g. 'ERBB2'"},
                    "max_results": {"type": "integer", "default": 50},
                },
            },
        }

    def real_execute(self, tf: Optional[str] = None, target: Optional[str] = None,
                     max_results: int = 50, **kwargs) -> ToolResult:
        tf_u = (tf or "").strip().upper()
        tg_u = (target or "").strip().upper()
        if not tf_u and not tg_u:
            return ToolResult(success=False, data=None, error="Give tf, target, or both")
        try:
            rows = _Trrust.load()
        except FileNotFoundError as e:
            return ToolResult(success=False, data=None, error=str(e))
        hits = [r for r in rows
                if (not tf_u or r["tf"].upper() == tf_u) and (not tg_u or r["target"].upper() == tg_u)]
        data: Dict = {"tf": tf, "target": target, "n_interactions": len(hits)}
        if tf_u and tg_u:
            modes = Counter(r["mode"] for r in hits)
            data["modes"] = dict(modes)
            if not hits:
                data["message"] = f"No curated {tf} -> {target} interaction in TRRUST v2."
            else:
                data["summary"] = ", ".join(f"{m} ({n} record{'s' if n > 1 else ''})" for m, n in modes.items())
        else:
            data["mode_counts"] = dict(Counter(r["mode"] for r in hits))
        data["interactions"] = hits[:max(1, min(int(max_results or 50), 200))]
        return ToolResult(success=True, data=data,
                          metadata={"source": "TRRUST v2 (human)", "reference": "Han et al., NAR 2018"})
