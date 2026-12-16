"""
dbSNP lookup by rsID (NCBI E-utilities).

annotate_variant_vep answers "where is rsX / which gene" through Ensembl VEP,
which is slow and goes down for hours at a time, and reports Ensembl's gene model
(e.g. PSMD7-DT) where dbSNP reports NCBI's (LOC107984856). This tool reads the
dbSNP record itself: GRCh38 chromosome and position, the GRCh37 position, the
genes NCBI annotates the variant to, functional class and SPDI alleles.

Reference: https://www.ncbi.nlm.nih.gov/books/NBK25499/ (esummary, db=snp)
"""

import re
import time
from typing import Dict, List

import requests

from .base import BioinformaticsTool, ToolResult
from ..middleware.auth import load_key

ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
_RS_RE = re.compile(r"^rs?(\d+)$", re.IGNORECASE)


class DbSNPLookupTool(BioinformaticsTool):
    """Chromosome, position and gene(s) for one or more rsIDs from dbSNP."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "lookup_snp",
            "description": (
                "Look up rsIDs in NCBI dbSNP: GRCh38 chromosome and position, GRCh37 position, "
                "the gene(s) dbSNP associates the variant with, functional class, alleles."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "rsids": {"type": "string", "description": "One rsID or a comma-separated list (max 50)"},
                },
                "required": ["rsids"],
            },
        }

    def real_execute(self, rsids: str, **kwargs) -> ToolResult:
        ids: List[str] = []
        for token in re.split(r"[,\s]+", rsids or ""):
            m = _RS_RE.match(token.strip())
            if m:
                ids.append(m.group(1))
        if not ids:
            return ToolResult(success=False, data=None, error=f"No valid rsID in {rsids!r}")
        ids = ids[:50]
        params = {"db": "snp", "id": ",".join(ids), "retmode": "json"}
        key = load_key("ncbi")
        if key:
            params["api_key"] = key
        data = None
        for attempt in range(3):
            try:
                r = requests.get(ESUMMARY, params=params, timeout=30)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                data = r.json().get("result", {})
                break
            except (requests.RequestException, ValueError) as e:
                if attempt == 2:
                    return ToolResult(success=False, data=None, error=f"dbSNP esummary failed: {type(e).__name__}: {e}")
                time.sleep(2 * (attempt + 1))

        records = []
        for uid in ids:
            rec = data.get(uid)
            if not rec or rec.get("error"):
                records.append({"rsid": f"rs{uid}", "found": False,
                                "error": (rec or {}).get("error", "not in dbSNP")})
                continue
            chrom = rec.get("chr") or ""
            records.append({
                "rsid": f"rs{uid}",
                "found": True,
                "chromosome": f"chr{chrom}" if chrom else None,
                "position_grch38": rec.get("chrpos"),
                "position_grch37": rec.get("chrpos_prev_assm"),
                "genes": [g.get("name") for g in rec.get("genes", []) if g.get("name")],
                "function_class": rec.get("fxn_class") or None,
                "spdi": rec.get("spdi"),
                "variant_class": rec.get("snp_class"),
                "merged_into": (f"rs{rec['snp_id']}" if str(rec.get("snp_id")) != uid else None),
            })
        return ToolResult(success=True, data={"n": len(records), "records": records},
                          metadata={"source": "NCBI dbSNP (E-utilities esummary)"})
