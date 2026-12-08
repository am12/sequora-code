"""
TrEMBL / UniRef remote sequence search via EBI's Job Dispatcher REST API.

Fallback for when mmseqs_protein (local Swiss-Prot only) returns zero or weak hits --
common for non-model organisms (e.g. cnidarians) that are sparsely represented in
Swiss-Prot's manually-curated set. No local database build required: this queries
EBI's hosted BLAST service directly, asynchronously (submit -> poll -> fetch), the
same pattern blast_tools.py already uses for NCBI.

Real, documented EBI REST endpoints (verified live 2026-09-29, not guessed):
    https://www.ebi.ac.uk/jdispatcher/docs/webservices/
    Submit:  POST .../ncbiblast/run
    Status:  GET  .../ncbiblast/status/{jobId}
    Result:  GET  .../ncbiblast/result/{jobId}/json

`email` is a required field for every EBI Job Dispatcher submission (their own usage
policy -- used to contact submitters about problematic usage, never sent to
automatically). Configure via EBI_CONTACT_EMAIL; without it the search is skipped.

TrEMBL/UniRef searches routinely take longer than Swiss-Prot (much larger database) --
observed ~90s for a well-conserved query in live testing, so polling budget is wider
than blast_tools.py's NCBI polling.
"""
import httpx
import asyncio
import os
import re
import time
from typing import Dict, Optional
from .base import BioinformaticsTool, ToolResult, run_async

EBI_BASE_URL = "https://www.ebi.ac.uk/Tools/services/rest/ncbiblast"

# EBI's `scores`/`alignments`/`exp` parameters take specific enum values, not
# arbitrary numbers (verified live via .../parameterdetails/{scores,exp} -- a raw
# "0.001" for exp is REJECTED with HTTP 400 despite the docs listing its type as
# STRING). Snap requested values to the nearest permitted one.
_SCORE_STEPS = [5, 10, 20, 50, 100, 150, 250, 500, 750, 1000]
# (float value, exact EBI-accepted string form) -- ordered strictest-first. EBI does
# exact string matching, so these are spelled out rather than str()/repr()'d, which
# would produce "1e-05" (rejected) instead of "1e-5" (accepted) for the small values.
_EXP_STEPS = [
    (1e-200, "1e-200"), (1e-100, "1e-100"), (1e-50, "1e-50"), (1e-10, "1e-10"),
    (1e-5, "1e-5"), (1e-4, "1e-4"), (1e-3, "1e-3"), (1e-2, "1e-2"), (1e-1, "1e-1"),
    (1.0, "1.0"), (10.0, "10"), (100.0, "100"), (1000.0, "1000"),
]


def _snap_to_score_step(max_hits: int) -> int:
    for step in _SCORE_STEPS:
        if max_hits <= step:
            return step
    return _SCORE_STEPS[-1]


def _snap_to_exp_step(evalue_threshold: float) -> str:
    # Smallest permitted value that is >= the requested threshold (i.e. at least as
    # strict as requested), falling back to the largest step if the request is looser
    # than everything offered.
    for value, label in _EXP_STEPS:
        if evalue_threshold <= value:
            return label
    return _EXP_STEPS[-1][1]


EMAIL_MISSING = ("EBI requires a contact email with every job submission. Set "
                 "EBI_CONTACT_EMAIL to your own address to enable this search.")


def _get_contact_email() -> Optional[str]:
    """The submitter's address for EBI Job Dispatcher, or None if not configured."""
    return os.environ.get("EBI_CONTACT_EMAIL", "").strip() or None


class TremblUnirefSearchTool(BioinformaticsTool):
    """
    Remote protein sequence search against UniProtKB/TrEMBL or UniRef via EBI.

    Use as a fallback after mmseqs_protein (Swiss-Prot) returns zero or only weak
    hits: TrEMBL includes computationally-annotated sequences and is far larger
    and taxonomically broader than the manually-curated Swiss-Prot set.
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "trembl_uniref_search",
            "description": (
                "Remote protein sequence search against UniProtKB/TrEMBL or UniRef via "
                "EBI's BLAST service (real API call, asynchronous -- typically 30-150s). "
                "Use this when mmseqs_protein (local Swiss-Prot) returns zero or only "
                "marginal hits: TrEMBL is unreviewed but far larger and has much better "
                "coverage of non-model organisms (e.g. cnidarians, other invertebrates) "
                "than the manually-curated Swiss-Prot set. Returns top hits with "
                "accessions, organism, e-values, and identity percentages."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (single letter amino acid codes)"
                    },
                    "database": {
                        "type": "string",
                        "description": (
                            "uniprotkb_trembl = unreviewed UniProtKB (broadest, best for "
                            "non-model organisms); uniprotkb = Swiss-Prot+TrEMBL combined; "
                            "uniref90/uniref50 = clustered at 90%/50% identity (faster, "
                            "less redundant)"
                        ),
                        "enum": ["uniprotkb_trembl", "uniprotkb", "uniref90", "uniref50", "uniref100"],
                        "default": "uniprotkb_trembl"
                    },
                    "max_hits": {
                        "type": "integer",
                        "description": "Maximum number of hits to return (default 10)",
                        "default": 10
                    },
                    "evalue_threshold": {
                        "type": "number",
                        "description": "E-value threshold for significance (default 0.001)",
                        "default": 0.001
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(
        self,
        sequence: str,
        database: str = "uniprotkb_trembl",
        max_hits: int = 10,
        evalue_threshold: float = 0.001,
        **kwargs
    ) -> ToolResult:
        try:
            result = run_async(self._async_search(sequence, database, max_hits, evalue_threshold))

            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])

            return ToolResult(
                success=True,
                data=result,
                metadata={"database": database, "program": "ncbiblast/ebi", "source": "EBI Job Dispatcher"}
            )
        except Exception as e:
            import traceback
            error_msg = str(e) if str(e) else type(e).__name__
            return ToolResult(
                success=False,
                data=None,
                error=f"TrEMBL/UniRef search failed: {error_msg}",
                metadata={"exception_type": type(e).__name__, "traceback": traceback.format_exc()}
            )

    async def _async_search(
        self,
        sequence: str,
        database: str,
        max_hits: int,
        evalue_threshold: float,
    ) -> Dict:
        sequence = re.sub(r'[^A-Za-z]', '', sequence.upper())
        if len(sequence) < 10:
            return {"error": "Sequence too short (minimum 10 residues)"}
        email = _get_contact_email()
        if not email:
            return {"error": EMAIL_MISSING}

        scores = _snap_to_score_step(max_hits)

        async with httpx.AsyncClient(timeout=30.0) as client:
            submit_params = {
                "email": email,
                "program": "blastp",
                "stype": "protein",
                "database": database,
                "sequence": sequence,
                "scores": str(scores),
                "alignments": str(scores),
                "exp": _snap_to_exp_step(evalue_threshold),
            }

            try:
                response = await client.post(f"{EBI_BASE_URL}/run", data=submit_params)
                response.raise_for_status()
                job_id = response.text.strip()
                if not job_id or " " in job_id:
                    return {"error": f"Failed to submit EBI job: {response.text[:500]}"}
            except httpx.HTTPStatusError as e:
                return {"error": f"EBI job submission rejected: {e.response.status_code} {e.response.text[:300]}"}
            except Exception as e:
                return {"error": f"EBI job submission failed: {type(e).__name__}: {e}"}

            # TrEMBL/UniRef are much larger than Swiss-Prot; poll longer than a
            # typical NCBI BLAST call (observed 90-176s for a well-conserved query live).
            # Ceiling is real wall-clock time, not attempt count: a per-request timeout
            # (each status check has its own budget below) that fires repeatedly could
            # otherwise balloon total runtime far past what attempts*interval suggests --
            # hit exactly this in testing (>10 min, no result) before adding the explicit
            # deadline. Kept under 300s: base.py's run_async() enforces a hard 300s
            # ceiling when called from within an already-running event loop (MCP server
            # context), and a bare TimeoutError there is less informative than this.
            poll_interval = 8
            deadline = time.monotonic() + 270
            status = None
            while time.monotonic() < deadline:
                await asyncio.sleep(poll_interval)
                try:
                    status_resp = await client.get(f"{EBI_BASE_URL}/status/{job_id}", timeout=10.0)
                    status = status_resp.text.strip()
                except Exception:
                    continue

                if status == "FINISHED":
                    break
                elif status in ("ERROR", "FAILURE", "NOT_FOUND"):
                    return {"error": f"EBI job {job_id} ended with status {status}"}
            else:
                return {
                    "error": f"EBI job {job_id} timed out after ~270s (last status: {status}). "
                             f"TrEMBL/UniRef searches can be slow; job may still complete "
                             f"server-side -- check https://www.ebi.ac.uk/Tools/services/rest/"
                             f"ncbiblast/status/{job_id} manually if needed."
                }

            try:
                result_resp = await client.get(f"{EBI_BASE_URL}/result/{job_id}/json")
                result_resp.raise_for_status()
                data = result_resp.json()
            except Exception as e:
                return {"error": f"Failed to fetch/parse EBI results: {str(e)}"}

            hits = []
            for hit in data.get("hits", [])[:max_hits]:
                hsps = hit.get("hit_hsps", [])
                hit_info = {
                    "accession": hit.get("hit_acc", hit.get("hit_id", "")),
                    "title": hit.get("hit_desc", hit.get("hit_def", "")),
                    "scientific_name": hit.get("hit_os", "Unknown"),
                    "gene_name": hit.get("hit_uni_gn", ""),
                    "hsps": [
                        {
                            "evalue": hsp.get("hsp_expect"),
                            "bit_score": hsp.get("hsp_bit_score"),
                            "identity_percent": hsp.get("hsp_identity"),
                            "query_coverage": round(
                                (hsp.get("hsp_query_to", 0) - hsp.get("hsp_query_from", 0) + 1)
                                / len(sequence) * 100, 1
                            ) if hsp.get("hsp_query_to") else None,
                            "alignment_length": hsp.get("hsp_align_len"),
                        }
                        for hsp in hsps
                    ]
                }
                hits.append(hit_info)

            return {
                "query_length": len(sequence),
                "program": "blastp",
                "database": database,
                "job_id": job_id,
                "num_hits": len(hits),
                "hits": hits
            }

    def mock_execute(
        self,
        sequence: str,
        database: str = "uniprotkb_trembl",
        max_hits: int = 10,
        evalue_threshold: float = 0.001,
        **kwargs
    ) -> ToolResult:
        return ToolResult(
            success=True,
            data={
                "query_length": len(sequence),
                "program": "blastp",
                "database": database,
                "job_id": "ncbiblast-MOCK-000000-0000-00000000-mock",
                "num_hits": 1,
                "hits": [
                    {
                        "accession": "B2R4C5",
                        "title": "1,4-beta-N-acetylmuramidase C OS=Homo sapiens OX=9606 GN=LYZ PE=2 SV=1",
                        "scientific_name": "Homo sapiens",
                        "gene_name": "LYZ",
                        "hsps": [
                            {
                                "evalue": 4.1e-96,
                                "bit_score": 282.0,
                                "identity_percent": 100.0,
                                "query_coverage": 98.0,
                                "alignment_length": min(len(sequence), 130)
                            }
                        ]
                    }
                ]
            },
            metadata={"mock": True}
        )
