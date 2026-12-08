"""
InterPro domain annotation tools.

Provides access to the InterPro database for protein domain and family
identification. InterPro is a comprehensive resource integrating predictions
from multiple databases (Pfam, SMART, PROSITE, etc.).

API: InterPro REST API (EBI)
"""

import hashlib
import httpx
import asyncio
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, List
from .base import BioinformaticsTool, ToolResult, run_async
from .trembl_uniref_tools import EMAIL_MISSING, _get_contact_email
from sequora_mcp import paths
from sequora_mcp.middleware.rate_limiter import get_rate_limiter


INTERPRO_API = "https://www.ebi.ac.uk/interpro/api"
# Precomputed InterProScan matches for every UniParc sequence, looked up by the sequence's MD5
# (POST {"md5": [...up to 100]}). No job, no key, no email.
INTERPRO_MATCHES_API = "https://www.ebi.ac.uk/interpro/matches/api/matches"
_TRANSIENT_STATUS = (429, 500, 502, 503, 504)
_LOCAL_INTERPROSCAN_TIMEOUT = 1800  # seconds
# Separate EBI Job Dispatcher REST API for sequence-based search (InterProScan5)
# -- distinct host/path convention from INTERPRO_API above, which only serves
# accession-based lookups. Verified live 2026-09-29.
INTERPRO_JOB_API = "https://www.ebi.ac.uk/Tools/services/rest/iprscan5"

# Categories with an integrated InterPro entry use these UPPERCASE type values in
# the iprscan5 JSON result schema (confirmed live 2026-09-29 against a real job:
# PF01391 "Collagen" -> entry IPR008160, entry.type == "REPEAT") -- a different
# casing convention from _search_by_accession's /entry/all/protein/uniprot/ endpoint,
# which uses lowercase ("domain", "family", ...). Compared case-insensitively below
# so neither convention silently drops matches into no bucket.
_SEQUENCE_ENTRY_CATEGORY = {
    "DOMAIN": "domains",
    "FAMILY": "families",
    "HOMOLOGOUS_SUPERFAMILY": "families",
    "REPEAT": "repeats",
    "SITE": "sites",
    "ACTIVE_SITE": "sites",
    "BINDING_SITE": "sites",
    "CONSERVED_SITE": "sites",
    "PTM": "sites",
}


def _normalize_sequence(sequence: Optional[str]) -> str:
    """Bare upper-case residues: FASTA header, whitespace and a trailing stop removed.

    UniParc's MD5 is taken over exactly this form, so it is what the Matches API is asked for.
    """
    lines = [ln for ln in (sequence or "").splitlines() if not ln.startswith(">")]
    return re.sub(r"\s+", "", "".join(lines)).upper().rstrip("*")


class InterProDomainTool(BioinformaticsTool):
    """
    Search InterPro for protein domain annotations.

    Returns domains, families, regions, and repeats from InterPro
    with e-values and family descriptions.
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "search_interpro_domains",
            "description": "Search InterPro for protein domain annotations. Returns protein families, domains, sites, and repeats with descriptions and match regions.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "protein_id": {
                        "type": "string",
                        "description": "UniProt accession or protein ID (e.g., 'P04637', 'Q61526')"
                    },
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (alternative to protein_id)"
                    },
                    "include_predictions": {
                        "type": "boolean",
                        "description": "Include predicted domains (in addition to curated)",
                        "default": True
                    }
                },
                "required": []
            }
        }

    def real_execute(
        self,
        protein_id: Optional[str] = None,
        sequence: Optional[str] = None,
        include_predictions: bool = True,
        **kwargs
    ) -> ToolResult:
        """Execute real InterPro domain search."""
        if not protein_id and not sequence:
            return ToolResult(
                success=False,
                data=None,
                error="Must provide either protein_id or sequence"
            )

        try:
            result = run_async(
                self._async_search(protein_id, sequence, include_predictions)
            )
            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(success=True, data=result)
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"InterPro search failed: {type(e).__name__}: {e}"
            )

    async def _async_search(
        self,
        protein_id: Optional[str],
        sequence: Optional[str],
        include_predictions: bool
    ) -> Dict:
        """Async InterPro domain search implementation."""

        if protein_id:
            return await self._search_by_accession(protein_id, include_predictions)
        else:
            return await self._search_by_sequence(sequence, include_predictions)

    async def _search_by_accession(
        self,
        accession: str,
        include_predictions: bool
    ) -> Dict:
        """Search InterPro by UniProt accession."""
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                # /protein/UniProt/{accession}/ now returns ONLY a "metadata"
                # object (name, length, organism) -- it no longer carries a
                # "results" list of domain matches the way it used to.
                url = f"{INTERPRO_API}/protein/UniProt/{accession}/"
                response = await client.get(url, headers={"Accept": "application/json"})

                if response.status_code == 404:
                    return {"error": f"Protein not found in InterPro: {accession}"}

                if response.status_code != 200:
                    return {"error": f"InterPro API error: {response.status_code}"}

                data = response.json()
                metadata = data.get("metadata", {})

                results = {
                    "query": accession,
                    "protein_name": metadata.get("name", ""),
                    "length": metadata.get("length", 0),
                    "domains": [],
                    "families": [],
                    "sites": [],
                    "repeats": []
                }

                # Domain/family/site matches now live on a separate "entry"
                # endpoint: /entry/all/protein/uniprot/{accession}/ returns
                # every member-database match (Pfam, PROSITE, PANTHER, CDD,
                # CATH-Gene3D, ...), each with its own "metadata" (entry
                # accession/name/type/database/go_terms) and a "proteins"
                # list whose entry_protein_locations[].fragments carry the
                # start/end match coordinates. It is cursor-paginated via
                # "next"; follow it (bounded) to collect all matches.
                entries_url = f"{INTERPRO_API}/entry/all/protein/uniprot/{accession}/"
                next_url = entries_url
                pages_fetched = 0
                while next_url and pages_fetched < 10:
                    entries_response = await client.get(next_url, headers={"Accept": "application/json"})
                    if entries_response.status_code != 200:
                        break
                    entries_data = entries_response.json()

                    for match in entries_data.get("results", []):
                        entry_meta = match.get("metadata", {}) or {}
                        entry_type = entry_meta.get("type", "")

                        entry_info = {
                            "accession": entry_meta.get("accession", ""),
                            "name": entry_meta.get("name", ""),
                            "type": entry_type,
                            "database": entry_meta.get("source_database", ""),
                            "integrated": entry_meta.get("integrated"),
                            "go_terms": entry_meta.get("go_terms") or [],
                        }

                        for protein_match in match.get("proteins", []) or []:
                            for location in protein_match.get("entry_protein_locations", []) or []:
                                for frag in location.get("fragments", []) or []:
                                    location_info = {
                                        **entry_info,
                                        "start": frag.get("start", 0),
                                        "end": frag.get("end", 0),
                                        "score": location.get("score"),
                                    }

                                    # Categorize by InterPro entry type
                                    if entry_type == "domain":
                                        results["domains"].append(location_info)
                                    elif entry_type in ("family", "homologous_superfamily"):
                                        results["families"].append(location_info)
                                    elif entry_type == "repeat":
                                        results["repeats"].append(location_info)
                                    elif entry_type in ("site", "active_site", "binding_site",
                                                          "conserved_site", "ptm"):
                                        results["sites"].append(location_info)

                    next_url = entries_data.get("next")
                    pages_fetched += 1

                return results

        except Exception as e:
            return {"error": f"InterPro accession search failed: {type(e).__name__}: {e}"}

    async def _search_by_sequence(
        self,
        sequence: str,
        include_predictions: bool
    ) -> Dict:
        """Search InterPro by raw sequence, trying the cheapest source first.

        1. InterPro Matches API: precomputed InterProScan matches keyed by the sequence's MD5,
           for every sequence in UniParc. A lookup, not a job: no queue, no submission limits.
        2. A local InterProScan, when SEQUORA_INTERPROSCAN points at its interproscan.sh.
        3. An EBI Job Dispatcher InterProScan5 job: slow (~3-4 min) and under EBI's fair-use
           policy (a valid contact email, jobs in batches of at most 30).

        A source that does not apply (sequence unknown to UniParc, no local install) is skipped
        quietly. One that fails is skipped with its error kept, and the errors are reported
        together only if every source fails. The result has the same shape whichever source
        answers, plus a "source" field naming it.
        """
        sequence = _normalize_sequence(sequence)
        if not sequence:
            return {"error": "Empty protein sequence"}
        errors = []
        for source, method in (("interpro-matches-api", self._sequence_via_matches_api),
                               ("local-interproscan", self._sequence_via_local),
                               ("ebi-job", self._sequence_via_job)):
            result = await method(sequence, include_predictions)
            if result is None:
                continue
            if "error" in result:
                errors.append(f"{source}: {result['error']}")
                continue
            result["source"] = source
            return result
        return {"error": "InterPro sequence search failed (" + "; ".join(errors) + ")"}

    async def _sequence_via_matches_api(
        self,
        sequence: str,
        include_predictions: bool
    ) -> Optional[Dict]:
        """Precomputed matches by MD5. None when UniParc has never seen the sequence."""
        md5 = hashlib.md5(sequence.encode()).hexdigest().upper()
        payload, last_error = None, ""
        for attempt in range(3):
            try:
                await get_rate_limiter().acquire("interpro")
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(
                        INTERPRO_MATCHES_API, json={"md5": [md5]}, headers={"Accept": "application/json"}
                    )
                if resp.status_code in _TRANSIENT_STATUS:
                    last_error = f"HTTP {resp.status_code}"
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                payload = resp.json()
                break
            except httpx.TransportError as e:
                last_error = type(e).__name__
                await asyncio.sleep(2.0 * (attempt + 1))
            except httpx.HTTPStatusError as e:
                return {"error": f"HTTP {e.response.status_code}"}
            except ValueError:
                return {"error": "unreadable response"}
        if payload is None:
            return {"error": f"no answer after 3 attempts ({last_error})"}
        hit = next((r for r in payload.get("results") or [] if (r.get("md5") or "").upper() == md5), None)
        if hit is None or hit.get("found") is False:
            return None
        return self._parse_sequence_results(
            {"results": [{"sequence": sequence, "matches": hit.get("matches") or []}]}, f"md5:{md5}"
        )

    async def _sequence_via_local(
        self,
        sequence: str,
        include_predictions: bool
    ) -> Optional[Dict]:
        """A local InterProScan 5 run. None when none is configured."""
        configured = paths.setting("interproscan")
        if not configured:
            return None
        exe = Path(os.path.expandvars(os.path.expanduser(str(configured))))
        if not (exe.is_file() and os.access(exe, os.X_OK)):
            return {"error": f"SEQUORA_INTERPROSCAN is {exe}, which is not an executable file"}
        try:
            payload = await asyncio.to_thread(
                self._run_local_interproscan, str(exe), sequence, str(paths.setting("interproscan_cpus", "4"))
            )
        except subprocess.TimeoutExpired:
            return {"error": f"timed out after {_LOCAL_INTERPROSCAN_TIMEOUT}s"}
        except Exception as e:
            return {"error": str(e)[:300]}
        return self._parse_sequence_results(payload, "local-interproscan")

    @staticmethod
    def _run_local_interproscan(exe: str, sequence: str, cpus: str) -> Dict:
        with tempfile.TemporaryDirectory(prefix="interproscan_") as tmp:
            fasta, out = Path(tmp) / "query.fasta", Path(tmp) / "out.json"
            fasta.write_text(f">query\n{sequence}\n")
            proc = subprocess.run(
                [exe, "-i", str(fasta), "-f", "json", "-o", str(out), "-goterms", "-cpu", cpus, "-T", tmp],
                capture_output=True, text=True, timeout=_LOCAL_INTERPROSCAN_TIMEOUT,
            )
            if proc.returncode != 0 or not out.is_file():
                raise RuntimeError(f"InterProScan exited {proc.returncode}: {proc.stderr.strip()[-200:]}")
            return json.loads(out.read_text())

    async def _sequence_via_job(
        self,
        sequence: str,
        include_predictions: bool
    ) -> Dict:
        """Search InterPro by raw sequence via an EBI InterProScan5 REST job.

        Job-based, same submit-then-poll shape as hmmer_tools.py's _api_search, but
        against a different EBI host/path (INTERPRO_JOB_API, the classic Job
        Dispatcher REST API -- not INTERPRO_API used by _search_by_accession).
        Verified live 2026-09-29: submitted two real jobs (a short signal-peptide-only
        test sequence, and a 185 aa collagen-domain sequence), confirmed the /run POST
        contract (email required, sequence as FASTA text, stype=p), the status enum
        (QUEUED -> RUNNING -> FINISHED), that /result/{jobId}/json is a real, working
        output type despite not being the reference Python client's hardcoded example
        (confirmed via a live /resulttypes/{jobId} call), and the real match schema
        including a case (PF01391 "Collagen" -> entry IPR008160) with an integrated
        InterPro entry to check the category-type casing against (see
        _SEQUENCE_ENTRY_CATEGORY above). This replaces a previous permanent stub that
        always returned "requires InterProScan setup" regardless of input, even though
        the tool's own schema already advertised `sequence` as a supported input.

        InterProScan jobs are slower than HMMER's (~1s): both live test jobs took
        roughly 3-4 minutes (it runs many member-database scans per submission), and
        EBI's endpoint was observed to occasionally return a transient HTML 500 error
        page instead of plain-text status mid-poll -- treated as transient below, not
        a hard failure, same spirit as this codebase's existing retry-transient-errors
        pattern elsewhere (see validation_common.py's call_sequora backoff logic in the
        Acropora heat-stress case study for the same principle applied to the Sequora
        SDK layer).
        """
        email = _get_contact_email()
        if not email:
            return {"error": EMAIL_MISSING}
        try:
            limiter = get_rate_limiter()
            await limiter.acquire("interpro")

            async with httpx.AsyncClient(timeout=30.0) as client:
                submit_resp = await client.post(
                    f"{INTERPRO_JOB_API}/run",
                    data={
                        "email": email,  # EBI requires a real contact address
                        "sequence": f">query\n{sequence}",
                        "stype": "p",
                        "goterms": "true",
                        "pathways": "true" if include_predictions else "false",
                    },
                    headers={"Accept": "text/plain"},
                )
                submit_resp.raise_for_status()
                job_id = submit_resp.text.strip()
                if not job_id:
                    return {"error": "InterProScan API did not return a job id on submission"}

                status_url = f"{INTERPRO_JOB_API}/status/{job_id}"
                for _ in range(60):  # ~600s max; jobs took ~3-4 min in 2026-09, 451s on 2026-12-04
                    try:
                        status_resp = await client.get(status_url, headers={"Accept": "text/plain"})
                        status = status_resp.text.strip()
                    except httpx.TransportError:
                        # Connection-level hiccup (timeout, reset, proxy/protocol
                        # error) mid-poll -- observed live and repeatedly against
                        # this specific endpoint 2026-09-29 (not just plain
                        # TimeoutException; also saw bare connection resets during
                        # a ~400s polling window). Treat as transient, keep polling,
                        # same as the "unknown status text" case below.
                        status = ""
                    if status == "FINISHED":
                        break
                    if status in ("FAILURE", "NOT_FOUND", "ERROR"):
                        return {"error": f"InterProScan job {job_id} failed: {status}"}
                    # Anything outside the known vocabulary (observed live: a full
                    # HTML 500 error page from EBI's edge) is a transient hiccup, not
                    # a job failure -- keep polling instead of surfacing raw HTML as
                    # an "error" the model would then have to make sense of.
                    await asyncio.sleep(10.0)
                else:
                    return {"error": f"InterProScan job {job_id} did not complete within ~600s"}

                result_resp = await client.get(
                    f"{INTERPRO_JOB_API}/result/{job_id}/json",
                    headers={"Accept": "application/json"},
                )
                result_resp.raise_for_status()
                payload = result_resp.json()

            return self._parse_sequence_results(payload, job_id)

        except httpx.HTTPStatusError as e:
            # EBI explains a refusal in an XML <description> (e.g. its fair-use block)
            why = re.search(r"<description>(.*?)</description>", e.response.text or "", re.S)
            return {"error": f"HTTP error from InterProScan API: {e.response.status_code}"
                             + (f" ({why.group(1).strip()[:160]})" if why else "")}
        except Exception as e:
            return {"error": f"InterProScan sequence search failed: {type(e).__name__}: {e}"}

    def _parse_sequence_results(self, payload: Dict, job_id: str) -> Dict:
        """Parse InterProScan5's JSON result schema (verified live 2026-09-29, see
        _search_by_sequence) into the same domains/families/sites/repeats shape
        _search_by_accession already returns, so callers get a consistent shape
        regardless of which input path was used.

        Only matches with an integrated InterPro entry (signature.entry is not null)
        are kept -- this mirrors _search_by_accession's own scope exactly (it only
        ever sees integrated entries too, via the /entry/all/protein/uniprot/
        endpoint), and skips raw single-member-database calls (e.g. bare
        PHOBIUS/SignalP signal-peptide predictions, seen live on the test sequences
        above) that predict_signal_peptide already covers as its own dedicated tool.
        """
        seq_results = (payload.get("results") or [{}])[0]
        matches = seq_results.get("matches") or []

        results = {
            "query": job_id,
            "protein_name": "",
            "length": len(seq_results.get("sequence", "")),
            "domains": [],
            "families": [],
            "sites": [],
            "repeats": [],
        }

        for match in matches:
            sig = match.get("signature") or {}
            entry = sig.get("entry")
            if not entry:
                continue
            bucket = _SEQUENCE_ENTRY_CATEGORY.get((entry.get("type") or "").upper())
            if not bucket:
                continue
            entry_info = {
                "accession": entry.get("accession", ""),
                "name": entry.get("name", ""),
                "type": entry.get("type", ""),
                "database": (sig.get("signatureLibraryRelease") or {}).get("library", ""),
                "signature_accession": sig.get("accession", ""),
                "go_terms": [g.get("id") for g in (entry.get("goXRefs") or []) if g.get("id")],
            }
            for loc in match.get("locations") or []:
                results[bucket].append({
                    **entry_info,
                    "start": loc.get("start", 0),
                    "end": loc.get("end", 0),
                    "score": loc.get("score"),
                    "evalue": loc.get("evalue"),
                })

        return results

    def mock_execute(self, **kwargs) -> ToolResult:
        """Mock InterPro domain search."""
        return ToolResult(
            success=True,
            data={
                "query": kwargs.get("protein_id", "Q61526"),
                "protein_name": "Receptor tyrosine-protein kinase erbB-3",
                "length": 1342,
                "domains": [
                    {
                        "accession": "IPR001245",
                        "name": "Tyrosine-protein kinase, catalytic domain",
                        "description": "Tyrosine-protein kinase catalytic domain",
                        "type": "domain",
                        "database": "InterPro",
                        "start": 712,
                        "end": 1002,
                        "evalue": ""
                    },
                    {
                        "accession": "IPR016239",
                        "name": "Receptor tyrosine kinase, N-terminal",
                        "description": "Receptor tyrosine kinase extracellular domain",
                        "type": "domain",
                        "database": "InterPro",
                        "start": 1,
                        "end": 650,
                        "evalue": ""
                    }
                ],
                "families": [
                    {
                        "accession": "IPR001245",
                        "name": "Tyrosine kinase",
                        "description": "Receptor tyrosine kinase family",
                        "type": "family",
                        "database": "Pfam",
                        "start": 712,
                        "end": 1002,
                        "evalue": "1.2e-45"
                    }
                ],
                "sites": [],
                "repeats": []
            },
            metadata={"mock": True}
        )
