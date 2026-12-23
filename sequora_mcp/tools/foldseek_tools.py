"""
Foldseek: Ultra-fast structural similarity search.

Foldseek enables searching protein structures against large databases
4-5 orders of magnitude faster than DALI or TM-align by encoding 3D
structures as sequences over a structural alphabet.

Citation: van Kempen et al. (2024) Nature Biotechnology
"""

import httpx
import asyncio
import tempfile
import shutil
import subprocess
from typing import Dict, List, Optional
from pathlib import Path

from sequora_mcp.paths import FOLDSEEK_DB_DIR, slurm_partition
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult
from sequora_mcp.middleware.rate_limiter import get_rate_limiter


class FoldseekTool(BioinformaticsTool):
    """
    Foldseek structural similarity search.

    Searches protein structures against databases (PDB, AlphaFoldDB, etc.)
    using ultra-fast 3D structure alignment encoded as structural sequences.

    API: Foldseek web server
    Local: foldseek command-line tool
    """

    def __init__(self):
        super().__init__()
        self.foldseek_bin = self._find_foldseek_binary()

    def _find_foldseek_binary(self) -> Optional[str]:
        """Find foldseek binary in PATH."""
        try:
            result = subprocess.run(
                ["which", "foldseek"],
                capture_output=True,
                text=True,
                check=False
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass
        return None

    @property
    def schema(self) -> Dict:
        return {
            "name": "foldseek_structure_search",
            "description": "Search for structurally similar proteins using Foldseek (4-5 orders of magnitude faster than DALI). Input can be PDB structure or sequence (will predict structure first).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "pdb_content": {
                        "type": "string",
                        "description": "PDB format structure content"
                    },
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (structure will be predicted via ESMFold)"
                    },
                    "database": {
                        "type": "string",
                        "description": "Target database (pdb100, afdb50, afdb-swissprot, afdb-proteome)",
                        "default": "afdb50"
                    },
                    "max_hits": {
                        "type": "integer",
                        "description": "Maximum number of hits to return",
                        "default": 10
                    },
                    "evalue_threshold": {
                        "type": "number",
                        "description": "E-value threshold for significance",
                        "default": 0.001
                    },
                    "min_tmscore": {
                        "type": "number",
                        "description": "Minimum TM-score threshold (0-1)",
                        "default": 0.5
                    }
                },
                "required": []
            }
        }

    async def real_execute(
        self,
        pdb_content: Optional[str] = None,
        pdb_file: Optional[str] = None,
        sequence: Optional[str] = None,
        database: str = "afdb50",
        max_hits: int = 10,
        evalue_threshold: float = 0.001,
        min_tmscore: float = 0.5,
        sensitivity: float = 7.5,
        **kwargs
    ) -> ToolResult:
        """
        Execute Foldseek structure search.

        Args:
            pdb_content: PDB format structure as string
            pdb_file: Path to a PDB file on disk
            sequence: Protein sequence (if no PDB provided)
            database: Target database -- one of pdb100, afdb50, afdb-swissprot,
                afdb-proteome (other values are rejected; see _api_search)
            max_hits: Maximum hits to return
            evalue_threshold: E-value cutoff
            min_tmscore: TM-score (probability proxy) cutoff
            sensitivity: Search sensitivity, 1-10 (only honored by local
                foldseek's `-s` flag; the hosted web ticket API used by
                _api_search has no equivalent knob, so this is a no-op
                when falling back to the API path)
        """
        if pdb_file and not pdb_content:
            try:
                with open(pdb_file, "r") as f:
                    pdb_content = f.read()
            except Exception as e:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Could not read PDB file '{pdb_file}': {str(e)}"
                )

        if not pdb_content and not sequence:
            return ToolResult(
                success=False,
                data=None,
                error="Must provide either pdb_content, pdb_file, or sequence"
            )

        if sequence and not pdb_content:
            try:
                from sequora_mcp.tools.structure_prediction_tools import ESMFoldTool

                # HybridExecutionTool's default slurm_config (16G/4cpu/1h) is NOT
                # enough for ESMFold's 3B-parameter model: the job hits the 16G cap
                # and is killed, and a retry with an unchanged resource request
                # fails identically. 8 cpu/64G is enough.
                esmfold = ESMFoldTool(
                    slurm_config={"partition": slurm_partition(), "cpus_per_task": 8, "mem": "64G", "time": "02:00:00"},
                )
                structure_result = esmfold.execute(sequence=sequence)

                if not structure_result.success:
                    return ToolResult(
                        success=False,
                        data=None,
                        error=f"Structure prediction failed: {structure_result.error}"
                    )

                pdb_content = structure_result.data.get("pdb_structure")

            except Exception as e:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Failed to predict structure: {str(e)}"
                )

        # Try API-based search first (Foldseek web server)
        try:
            return await self._api_search(
                pdb_content=pdb_content,
                database=database,
                max_hits=max_hits,
                evalue_threshold=evalue_threshold,
                min_tmscore=min_tmscore
            )
        except Exception as e:
            # Fall back to local execution if available
            if self.foldseek_bin:
                return await self._local_search(
                    pdb_content=pdb_content,
                    database=database,
                    max_hits=max_hits,
                    evalue_threshold=evalue_threshold,
                    min_tmscore=min_tmscore,
                    sensitivity=sensitivity
                )
            else:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"API search failed and no local foldseek binary found: {str(e)}"
                )

    async def _api_search(
        self,
        pdb_content: str,
        database: str,
        max_hits: int,
        evalue_threshold: float,
        min_tmscore: float
    ) -> ToolResult:
        """
        Search via Foldseek web API.

        API: https://search.foldseek.com/api
        """
        api_url = "https://search.foldseek.com/api/ticket"

        # Valid database names for the hosted Foldseek search server. An
        # unrecognized value (e.g. "pdb", which isn't a real Foldseek
        # database) fails loudly instead of silently falling back to "afdb50":
        # a caller asking for one database must not silently get results from
        # a completely different one.
        valid_databases = {"pdb100", "afdb50", "afdb-swissprot", "afdb-proteome"}
        if database not in valid_databases:
            return ToolResult(
                success=False,
                data=None,
                error=(
                    f"Unknown Foldseek database '{database}'. Valid options: "
                    f"{sorted(valid_databases)}"
                )
            )
        db_name = database

        try:
            limiter = get_rate_limiter()
            await limiter.acquire("foldseek")

            async with httpx.AsyncClient(timeout=60.0) as client:
                files = {
                    "q": ("query.pdb", pdb_content, "chemical/x-pdb")
                }
                data = {
                    "database[]": db_name,
                    "mode": "3diaa"  # 3Di + amino acid sequence mode
                }

                response = await client.post(
                    api_url,
                    files=files,
                    data=data
                )
                response.raise_for_status()

                ticket_data = response.json()
                ticket_id = ticket_data.get("id")

                if not ticket_id:
                    return ToolResult(
                        success=False,
                        data=None,
                        error="Failed to get ticket ID from Foldseek API"
                    )

                # Poll the TICKET for status, then fetch the result once it is
                # COMPLETE. Polling the result endpoint directly does not work:
                # while the job is PENDING/RUNNING that endpoint returns HTTP
                # **400** with the body "Job is not complete", not 202 (at t+1s
                # status=RUNNING and result=400, at t+2s result=200). Treating
                # any non-200/202 as a hard error would fail every search that
                # does not finish inside the first second with "API returned
                # status 400" even though the job goes on to succeed: a real
                # pdb100 search takes 2-4s.
                status_url = f"https://search.foldseek.com/api/ticket/{ticket_id}"
                result_url = f"https://search.foldseek.com/api/result/{ticket_id}/0"

                for attempt in range(120):  # up to ~120s
                    await asyncio.sleep(1)

                    status_response = await client.get(status_url)
                    if status_response.status_code != 200:
                        return ToolResult(
                            success=False,
                            data=None,
                            error=(f"Foldseek ticket {ticket_id} status check returned "
                                   f"HTTP {status_response.status_code}")
                        )
                    status = (status_response.json() or {}).get("status", "")

                    if status in ("PENDING", "RUNNING"):
                        continue
                    if status != "COMPLETE":
                        # ERROR, or an unknown state; report it rather than poll on.
                        return ToolResult(
                            success=False,
                            data=None,
                            error=f"Foldseek search failed with ticket status {status!r}"
                        )

                    result_response = await client.get(result_url)

                    if result_response.status_code == 200:
                        result_data = result_response.json()

                        hits = self._parse_foldseek_results(
                            result_data,
                            max_hits=max_hits,
                            evalue_threshold=evalue_threshold,
                            min_tmscore=min_tmscore
                        )

                        return ToolResult(
                            success=True,
                            data={
                                # Residues, counted from CA atoms (the number of PDB
                                # lines would be ~8x the residue count).
                                "query_length": sum(
                                    1 for ln in pdb_content.splitlines()
                                    if ln.startswith("ATOM") and ln[12:16].strip() == "CA"
                                ),
                                "database": database,
                                "num_hits": len(hits),
                                "hits": hits
                            },
                            metadata={
                                "source": "foldseek_api",
                                "ticket_id": ticket_id,
                                "database": db_name
                            }
                        )
                    # Ticket says COMPLETE, so a non-200 here is a real failure.
                    return ToolResult(
                        success=False,
                        data=None,
                        error=(f"Foldseek result fetch returned HTTP "
                               f"{result_response.status_code} after ticket reported COMPLETE")
                    )

                return ToolResult(
                    success=False,
                    data=None,
                    error="Foldseek search did not complete within 120 seconds"
                )

        except httpx.HTTPStatusError as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"HTTP error from Foldseek API: {e.response.status_code}"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Foldseek API error: {type(e).__name__}: {e}"
            )

    def _parse_foldseek_results(
        self,
        result_data: Dict,
        max_hits: int,
        evalue_threshold: float,
        min_tmscore: float
    ) -> List[Dict]:
        """Parse Foldseek API results.

        The ticket-result JSON nests hits two levels deep:
            {"results": [{"db": "<name>", "alignments": [[<hit>, <hit>, ...]]}]}
        i.e. one block per searched database, and within each block a list
        of hit-lists, one per submitted query sequence (we only ever submit
        one). Iterating over the top-level "results" as if each block were a
        single hit would look up keys that only exist one level deeper,
        silently defaulting every field (in particular tmscore -> 0.0, which
        is always below min_tmscore), so real, exact self-hits (e.g. 1CRN
        against pdb100) would come back as "success: true, 0 hits" with no
        error at all.

        Field names, from a live response: "target" is a single
        "<id> <description>" string (not a nested object), "seqId" is
        percent identity (not "ident"), and there is no literal TM-align
        TM-score field -- "prob" (Foldseek's structural-match probability)
        is the closest available confidence proxy, which is what
        min_tmscore actually filters on.
        """
        hits = []

        for block in result_data.get("results", []):
            db_name = block.get("db", "")
            # One hit-list per submitted query; we always submit exactly one.
            per_query_alignments = block.get("alignments") or []
            alignments = per_query_alignments[0] if per_query_alignments else []

            for aln in alignments:
                evalue = float(aln.get("eval", 1.0))
                tmscore = float(aln.get("prob", 0.0))  # probability proxy, not a literal TM-score

                if evalue > evalue_threshold:
                    continue
                if tmscore < min_tmscore:
                    continue

                target_raw = aln.get("target") or "Unknown"
                target_id, _, description = target_raw.partition(" ")

                hits.append({
                    "target_id": target_id,
                    "description": description,
                    "database": db_name,
                    "evalue": evalue,
                    "tmscore": tmscore,
                    "identity": float(aln.get("seqId", 0.0)),
                    "aligned_length": int(aln.get("alnLength", 0)),
                    "bit_score": aln.get("score"),
                    "query_range": [aln.get("qStartPos"), aln.get("qEndPos")],
                    "target_range": [aln.get("dbStartPos"), aln.get("dbEndPos")],
                    "taxonomy": aln.get("taxName", ""),
                })

                if len(hits) >= max_hits:
                    return hits

        return hits

    async def _local_search(
        self,
        pdb_content: str,
        database: str,
        max_hits: int,
        evalue_threshold: float,
        min_tmscore: float,
        sensitivity: float = 7.5
    ) -> ToolResult:
        """
        Execute local foldseek search.

        Requires: foldseek binary and database files
        """
        with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False) as query_file:
            query_file.write(pdb_content)
            query_path = query_file.name

        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as result_file:
            result_path = result_file.name

        if FOLDSEEK_DB_DIR is None:
            return ToolResult(
                success=False,
                data=None,
                error=("The hosted Foldseek service is unreachable and no local Foldseek "
                       "database is configured. Set foldseek_db_dir in sequora_site.toml "
                       "to a directory holding Foldseek databases to enable this fallback."),
            )
        db_path = FOLDSEEK_DB_DIR / database
        if not any(FOLDSEEK_DB_DIR.glob(f"{database}*")):
            return ToolResult(
                success=False,
                data=None,
                error=(f"Foldseek database '{database}' is not in {FOLDSEEK_DB_DIR}. "
                       f"Download it with: foldseek databases {database} {db_path} tmp"),
            )

        tmp_dir = tempfile.mkdtemp(prefix="foldseek_")
        try:
            cmd = [
                self.foldseek_bin,
                "easy-search",
                query_path,
                str(db_path),
                result_path,
                tmp_dir,
                "-e", str(evalue_threshold),
                "--max-seqs", str(max_hits),
                "-s", str(sensitivity)
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300
            )

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Foldseek failed: {result.stderr}"
                )

            hits = self._parse_local_results(result_path, min_tmscore)

            return ToolResult(
                success=True,
                data={
                    "database": database,
                    "num_hits": len(hits),
                    "hits": hits
                },
                metadata={
                    "source": "foldseek_local",
                    "database": database
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                data=None,
                error="Local foldseek search timed out"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Local foldseek error: {type(e).__name__}: {e}"
            )
        finally:
            Path(query_path).unlink(missing_ok=True)
            Path(result_path).unlink(missing_ok=True)
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _parse_local_results(self, result_path: str, min_tmscore: float) -> List[Dict]:
        """Parse local foldseek TSV results."""
        hits = []

        with open(result_path) as f:
            for line in f:
                if line.startswith("#"):
                    continue

                fields = line.strip().split("\t")
                if len(fields) < 11:
                    continue

                # Foldseek TSV format: query, target, fident, alnlen, mismatch, gapopen, qstart, qend, tstart, tend, evalue, bits
                target_id = fields[1]
                identity = float(fields[2])
                aligned_length = int(fields[3])
                evalue = float(fields[10])
                bits = float(fields[11]) if len(fields) > 11 else 0.0

                # TM-score not directly in output, use bits as proxy
                tmscore = min(1.0, bits / 100.0)  # Rough approximation

                if tmscore < min_tmscore:
                    continue

                hits.append({
                    "target_id": target_id,
                    "description": target_id,
                    "evalue": evalue,
                    "tmscore": tmscore,
                    "identity": identity,
                    "aligned_length": aligned_length,
                    "bits": bits
                })

        return hits
