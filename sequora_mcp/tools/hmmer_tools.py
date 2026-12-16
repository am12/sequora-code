"""
HMMER: Profile HMM searches for protein family detection.

HMMER uses profile hidden Markov models to search for sequence homology
and is the core engine behind Pfam, InterPro, and many other databases.

Citation: Eddy (2011) PLoS Computational Biology
"""

import httpx
import asyncio
import subprocess
import tempfile
import re
from typing import Dict, List, Optional
from pathlib import Path

from sequora_mcp.paths import DATA_DIR, find_binary
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult
from sequora_mcp.middleware.rate_limiter import get_rate_limiter


class HMMERTool(BioinformaticsTool):
    """
    HMMER profile HMM search tool.

    Searches protein sequences against:
    - Pfam-A database (27,481 families)
    - Custom HMM profiles
    - Domain databases

    API: HMMER web server (EMBL-EBI)
    Local: hmmscan/hmmsearch command-line tools
    """

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.hmmscan_bin = self._find_hmmer_binary("hmmscan")
        self.hmmsearch_bin = self._find_hmmer_binary("hmmsearch")

    def _find_hmmer_binary(self, binary_name: str) -> Optional[str]:
        """Find a HMMER binary on PATH or in the running environment."""
        return find_binary(binary_name)

    @property
    def schema(self) -> Dict:
        return {
            "name": "hmmer_domain_search",
            "description": "Search for protein domains using HMMER profile HMMs against Pfam database. Returns domain matches with E-values and alignment scores.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (single letter amino acid codes)"
                    },
                    "database": {
                        "type": "string",
                        "description": "Target database (pfam, gene3d, tigrfams, custom)",
                        "default": "pfam"
                    },
                    "evalue_threshold": {
                        "type": "number",
                        "description": "E-value threshold for significance",
                        "default": 0.01
                    },
                    "max_hits": {
                        "type": "integer",
                        "description": "Maximum number of hits to return",
                        "default": 10
                    },
                    "include_alignment": {
                        "type": "boolean",
                        "description": "Include alignment details",
                        "default": False
                    }
                },
                "required": ["sequence"]
            }
        }

    async def real_execute(
        self,
        sequence: str,
        database: str = "pfam",
        evalue_threshold: float = 0.01,
        max_hits: int = 10,
        include_alignment: bool = False
    ) -> ToolResult:
        """
        Execute HMMER domain search.

        Args:
            sequence: Protein sequence
            database: Target database
            evalue_threshold: E-value cutoff
            max_hits: Maximum hits to return
            include_alignment: Include alignment details
        """
        # Clean and validate sequence
        sequence = re.sub(r'[^A-Za-z]', '', sequence.upper())

        if len(sequence) < 10:
            return ToolResult(
                success=False,
                data=None,
                error="Sequence too short (minimum 10 residues)"
            )

        # Try local search first (fast); fall back to EBI API if DB not available
        if self.hmmscan_bin:
            local_result = await self._local_search(
                sequence=sequence,
                database=database,
                evalue_threshold=evalue_threshold,
                max_hits=max_hits,
                include_alignment=include_alignment
            )
            if local_result.success or "not found" not in (local_result.error or ""):
                return local_result
            # Local DB missing — fall through to API

        return await self._api_search(
            sequence=sequence,
            database=database,
            evalue_threshold=evalue_threshold,
            max_hits=max_hits,
            include_alignment=include_alignment
        )

    async def _api_search(
        self,
        sequence: str,
        database: str,
        evalue_threshold: float,
        max_hits: int,
        include_alignment: bool
    ) -> ToolResult:
        """
        Search via the HMMER web API.

        EBI retired the old bespoke form-POST endpoint this tool originally
        targeted (`/Tools/hmmer/search/hmmscan`, form-encoded `seq`/`hmmdb`
        fields, synchronous response) -- it now 405s unconditionally (confirmed
        live 2026-08-18, not a transient issue: the same path now only serves
        the interactive web UI over GET). The current real API is job-based:
        POST JSON to submit, poll a result endpoint until status != PENDING.
        Verified live against https://hmmer-web-docs.readthedocs.io/en/latest/api.html
        (real domain hit returned for a TP53 test sequence: PF00870 "P53
        DNA-binding domain", E-value 3.5e-63 -- matches known biology).
        """
        submit_url = "https://www.ebi.ac.uk/Tools/hmmer/api/v1/search/hmmscan"

        # Only Pfam is offered by this endpoint; other db names fall back to it.
        db_mapping = {"pfam": "pfam", "gene3d": "pfam", "tigrfams": "pfam", "custom": "pfam"}
        db_name = db_mapping.get(database, "pfam")

        try:
            limiter = get_rate_limiter()
            await limiter.acquire("hmmer")

            async with httpx.AsyncClient(timeout=30.0) as client:
                submit_resp = await client.post(
                    submit_url,
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                    json={"database": db_name, "input": f">query\n{sequence}"},
                )
                submit_resp.raise_for_status()
                job_id = submit_resp.json().get("id")
                if not job_id:
                    return ToolResult(
                        success=False, data=None,
                        error="HMMER API did not return a job id on submission",
                    )

                result_url = f"https://www.ebi.ac.uk/Tools/hmmer/api/v1/result/{job_id}"
                result_data = None
                for _ in range(30):  # ~60s max; observed real jobs finish in well under 1s
                    poll_resp = await client.get(result_url, headers={"Accept": "application/json"})
                    poll_resp.raise_for_status()
                    payload = poll_resp.json()
                    status = payload.get("status")
                    if status == "SUCCESS":
                        result_data = payload.get("result", {})
                        break
                    if status in ("FAILURE", "ERROR"):
                        return ToolResult(
                            success=False, data=None,
                            error=f"HMMER job {job_id} failed: {payload.get('error', status)}",
                        )
                    await asyncio.sleep(2.0)
                else:
                    return ToolResult(
                        success=False, data=None,
                        error=f"HMMER job {job_id} did not complete within 60s",
                    )

                hits = self._parse_api_results(
                    result_data, evalue_threshold=evalue_threshold,
                    max_hits=max_hits, include_alignment=include_alignment,
                )

                return ToolResult(
                    success=True,
                    data={
                        "sequence_length": len(sequence),
                        "database": database,
                        "num_hits": len(hits),
                        "hits": hits,
                    },
                    metadata={"source": "hmmer_api", "database": db_name, "job_id": job_id},
                )

        except httpx.HTTPStatusError as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"HTTP error from HMMER API: {e.response.status_code}"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"HMMER API error: {type(e).__name__}: {e}"
            )

    def _parse_api_results(
        self,
        result_data: Dict,
        evalue_threshold: float,
        max_hits: int,
        include_alignment: bool
    ) -> List[Dict]:
        """
        Parse HMMER v1 API results (`hmmer/api/v1/result/{id}` -> `result.hits[]`).

        Schema confirmed live 2026-08-18 against a real TP53 search: top-level
        hit name/description live under `metadata.identifier`/`metadata.description`
        (the top-level `name` field is an opaque internal index, NOT the Pfam ID --
        that's in `acc`, e.g. "PF00870.23"); per-domain E-value/score are
        `ievalue`/`bitscore`, and alignment coordinates/sequences are nested one
        level deeper under `alignment_display` (`hmmfrom`/`hmmto`/`sqfrom`/`sqto`,
        `aseq`/`mline`/`model`). The submit API takes no E-value cutoff, so
        thresholding happens here instead, to preserve this tool's documented
        `evalue_threshold` behavior.
        """
        hits = []
        search_results = result_data.get("hits", [])

        for hit in search_results:
            if float(hit.get("evalue", 1.0)) > evalue_threshold:
                continue
            if len(hits) >= max_hits:
                break

            metadata = hit.get("metadata") or {}
            hit_info = {
                "target_id": (hit.get("acc") or "").split(".")[0] or metadata.get("identifier", "Unknown"),
                "target_description": metadata.get("description", ""),
                "evalue": float(hit.get("evalue", 1.0)),
                "score": float(hit.get("score", 0.0)),
                "bias": float(hit.get("bias", 0.0)),
            }

            # Parse domain information
            domains = []
            for domain in hit.get("domains", []):
                align = domain.get("alignment_display") or {}
                domain_info = {
                    "seq_start": align.get("sqfrom", 0),
                    "seq_end": align.get("sqto", 0),
                    "hmm_start": align.get("hmmfrom", 0),
                    "hmm_end": align.get("hmmto", 0),
                    "evalue": float(domain.get("ievalue", 1.0)),
                    "score": float(domain.get("bitscore", 0.0))
                }

                if include_alignment:
                    domain_info["alignment"] = {
                        "query_seq": align.get("aseq", ""),
                        "match_seq": align.get("mline", ""),
                        "hmm_seq": align.get("model", "")
                    }

                domains.append(domain_info)

            hit_info["domains"] = domains
            hits.append(hit_info)

        return hits

    async def _local_search(
        self,
        sequence: str,
        database: str,
        evalue_threshold: float,
        max_hits: int,
        include_alignment: bool
    ) -> ToolResult:
        """
        Execute local HMMER search.

        Requires: hmmscan binary and HMM database files
        """
        # Create temporary FASTA file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as fasta_file:
            fasta_file.write(f">query\n{sequence}\n")
            fasta_path = fasta_file.name

        with tempfile.NamedTemporaryFile(mode='w', suffix='.out', delete=False) as out_file:
            out_path = out_file.name

        try:
            # Resolve database path — check sequora data dir, then system locations
            sequora_db_dir = DATA_DIR / "hmmer_databases"
            db_search_paths = {
                "pfam": [
                    sequora_db_dir / "Pfam-A.hmm",
                    Path("/usr/share/hmmer/pfam/Pfam-A.hmm"),
                    Path("/opt/hmmer/db/Pfam-A.hmm"),
                ],
                "gene3d": [sequora_db_dir / "gene3d.hmm", Path("/usr/share/hmmer/gene3d/gene3d.hmm")],
                "tigrfams": [sequora_db_dir / "TIGRFAMs.hmm", Path("/usr/share/hmmer/tigrfams/TIGRFAMs.hmm")],
            }
            candidates = db_search_paths.get(database, db_search_paths["pfam"])
            db_path = next((str(p) for p in candidates if p.exists()), None)
            if not db_path:
                return ToolResult(
                    success=False,
                    data=None,
                    error=(
                        f"Pfam HMM database not found. Download it with: "
                        f"mkdir -p {sequora_db_dir} && "
                        f"wget -P {sequora_db_dir} https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz && "
                        f"gunzip {sequora_db_dir}/Pfam-A.hmm.gz && "
                        f"hmmpress {sequora_db_dir}/Pfam-A.hmm"
                    )
                )

            # Run hmmscan
            cmd = [
                self.hmmscan_bin,
                "--domtblout", out_path,
                "-E", str(evalue_threshold),
                "--domE", str(evalue_threshold),
                db_path,
                fasta_path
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
                    error=f"HMMER search failed: {result.stderr}"
                )

            # Parse results
            hits = self._parse_local_results(
                out_path,
                max_hits=max_hits,
                include_alignment=include_alignment
            )

            return ToolResult(
                success=True,
                data={
                    "sequence_length": len(sequence),
                    "database": database,
                    "num_hits": len(hits),
                    "hits": hits
                },
                metadata={
                    "source": "hmmer_local",
                    "database": database,
                    "evalue_threshold": evalue_threshold
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                data=None,
                error="Local HMMER search timed out"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Local HMMER error: {type(e).__name__}: {e}"
            )
        finally:
            Path(fasta_path).unlink(missing_ok=True)
            Path(out_path).unlink(missing_ok=True)

    def _parse_local_results(
        self,
        out_path: str,
        max_hits: int,
        include_alignment: bool
    ) -> List[Dict]:
        """Parse local HMMER domtblout format."""
        hits = []
        seen_targets = set()

        with open(out_path) as f:
            for line in f:
                if line.startswith("#"):
                    continue

                fields = line.strip().split()
                if len(fields) < 23:
                    continue

                # domtblout format:
                # target name, accession, tlen, query name, accession, qlen,
                # E-value (full), score (full), bias (full),
                # domain #, of, c-Evalue, i-Evalue, score, bias,
                # hmm from, hmm to, ali from, ali to, env from, env to, acc,
                # description of target (free text, remainder of line -- can
                # contain spaces, so it's fields[22:] joined, not one token)
                #
                # Bug found + fixed 2026-08-25: this previously read target_id
                # from fields[0] (target NAME, e.g. "Ank") and target_desc from
                # fields[1] (the ACCESSION, e.g. "PF00023.37" -- not a
                # description at all), and never extracted the real free-text
                # description ("Ankyrin repeat"). Confirmed via a real hmmscan
                # run against the restored Pfam-A.hmm (raw domtblout line
                # inspected directly). Now matches _parse_api_results'
                # convention: target_id is the bare accession (no version
                # suffix), target_description is real human-readable text.

                target_name = fields[0]
                target_accession = fields[1]
                target_id = (
                    target_accession.split(".")[0]
                    if target_accession not in ("-", "")
                    else target_name
                )
                target_desc = " ".join(fields[22:]) if len(fields) > 22 else target_name
                evalue_full = float(fields[6])
                score_full = float(fields[7])
                bias_full = float(fields[8])

                domain_num = int(fields[9])
                domain_evalue = float(fields[12])
                domain_score = float(fields[13])
                hmm_start = int(fields[15])
                hmm_end = int(fields[16])
                seq_start = int(fields[17])
                seq_end = int(fields[18])

                # Group domains by target
                if target_id not in seen_targets:
                    seen_targets.add(target_id)

                    if len(hits) >= max_hits:
                        break

                    hits.append({
                        "target_id": target_id,
                        "target_description": target_desc,
                        "evalue": evalue_full,
                        "score": score_full,
                        "bias": bias_full,
                        "domains": []
                    })

                # Add domain to last hit
                if hits:
                    hits[-1]["domains"].append({
                        "domain_number": domain_num,
                        "seq_start": seq_start,
                        "seq_end": seq_end,
                        "hmm_start": hmm_start,
                        "hmm_end": hmm_end,
                        "evalue": domain_evalue,
                        "score": domain_score
                    })

        return hits

    async def mock_execute(self, **kwargs) -> ToolResult:
        """Mock execution for testing."""
        sequence = kwargs.get("sequence", "")
        database = kwargs.get("database", "pfam")
        max_hits = kwargs.get("max_hits", 10)

        mock_hits = [
            {
                "target_id": "PF00001",
                "target_description": "7 transmembrane receptor (rhodopsin family)",
                "evalue": 1.2e-45,
                "score": 156.8,
                "bias": 2.1,
                "domains": [
                    {
                        "domain_number": 1,
                        "seq_start": 45,
                        "seq_end": 280,
                        "hmm_start": 1,
                        "hmm_end": 235,
                        "evalue": 1.2e-45,
                        "score": 156.8
                    }
                ]
            },
            {
                "target_id": "PF00002",
                "target_description": "7tm_2 domain",
                "evalue": 3.4e-12,
                "score": 45.2,
                "bias": 0.5,
                "domains": [
                    {
                        "domain_number": 1,
                        "seq_start": 50,
                        "seq_end": 120,
                        "hmm_start": 1,
                        "hmm_end": 70,
                        "evalue": 3.4e-12,
                        "score": 45.2
                    }
                ]
            }
        ]

        return ToolResult(
            success=True,
            data={
                "sequence_length": len(sequence),
                "database": database,
                "num_hits": min(max_hits, len(mock_hits)),
                "hits": mock_hits[:max_hits]
            },
            metadata={
                "source": "mock",
                "note": "Mock HMMER results for testing"
            }
        )
