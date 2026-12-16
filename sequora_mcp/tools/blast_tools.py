"""
BLAST search tools for sequence similarity analysis.

Extracted from mcp_servers/sequence_server.py

Two execution paths, local first:

  LOCAL   blastp/blastn against databases under data/blast_databases/ (seconds).
  REMOTE  NCBI's public BLAST URL API (minutes, queue-dependent).

The local path exists because the remote one is not dependable enough to be the
*only* path: in a 2026-10-04 audit every single NCBI call -- blastp, blastn,
species ID, both model and non-model queries -- came back "BLAST job timed out",
because this module polled for a fixed 30 attempts x 5s = 150s and NCBI's queue
routinely exceeds that. BLAST is the documented fallback for when MMseqs2 finds
nothing, so a fallback that always times out is worse than none at all: the agent
burns 2.5 minutes to learn nothing.

Both fixes are applied below:
  - remote polling is now a wall-clock deadline (BLAST_REMOTE_TIMEOUT, default
    600s) with backoff, instead of a 150s attempt count;
  - a local database, when present, is tried first and usually answers in <5s.
"""
import httpx
import asyncio
import os
import re
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional
from sequora_mcp.paths import DATA_DIR, find_binary
from .base import BioinformaticsTool, ToolResult, run_async

# Where makeblastdb output lives. Built by data/blast_databases/build_dbs.sh.
BLAST_DB_DIR = DATA_DIR / "blast_databases"

# Remote NCBI polling budget. 150s (the old fixed ceiling) was below NCBI's
# typical queue wait; 600s covers it with room to spare.
REMOTE_TIMEOUT = int(os.environ.get("BLAST_REMOTE_TIMEOUT", "600"))


def _find_blast_bin(name: str) -> Optional[str]:
    """Locate a BLAST+ binary (blastp/blastn), PATH first then the running env."""
    return find_binary(name)


def _local_db_path(database: str) -> Optional[str]:
    """
    Resolve a requested database name to a local makeblastdb prefix.

    NCBI's remote names are mapped onto what we actually hold locally, so a
    caller asking for 'swissprot' or 'nr' still gets served locally when
    possible. 'nr'/'refseq_protein' map to swissprot only as a *subset* --
    callers needing true nr coverage must go remote, so those are not mapped
    here; see BlastProteinTool.real_execute.
    """
    aliases = {
        "swissprot": "swissprot",
        "sprot": "swissprot",
        "uniref50": "uniref50",
        "trembl": "trembl",
        "nt": "nt",
    }
    stem = aliases.get(database.lower())
    if not stem:
        return None
    prefix = BLAST_DB_DIR / stem
    # makeblastdb writes <prefix>.p?? (protein) or .n?? (nucleotide) volumes.
    if any(BLAST_DB_DIR.glob(f"{stem}.p*")) or any(BLAST_DB_DIR.glob(f"{stem}.n*")):
        return str(prefix)
    return None


def _local_is_authoritative(database: str) -> bool:
    """
    True when our local copy IS the database the caller asked for, so a local
    search finding nothing is a real answer rather than a reason to retry remotely.

    This matters because the remote fallback now waits up to 600s: without this,
    any genuinely novel sequence searched against 'swissprot' would run locally
    in <1s, find nothing, and then burn ten minutes asking NCBI the same question
    about the same database. Only names that are a *subset* of the remote
    database (nr, refseq_protein) should escalate.
    """
    return database.lower() in {"swissprot", "sprot", "uniref50", "trembl", "nt"}


def _run_local_blast(
    program: str,
    sequence: str,
    db_prefix: str,
    max_hits: int,
    evalue_threshold: float,
    threads: Optional[int] = None,
) -> Dict:
    """
    Run blastp/blastn locally and return the same dict shape as the remote path.

    Output is tabular (outfmt 6) with staxids/stitle so organism and title
    survive into the parsed hits, matching what the JSON2 remote parser yields.
    """
    binary = _find_blast_bin(program)
    if not binary:
        return {"error": f"{program} binary not found for local BLAST"}

    threads = threads or int(
        os.environ.get("BLAST_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK") or 4
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        query = os.path.join(tmpdir, "query.fasta")
        with open(query, "w") as fh:
            fh.write(f">query\n{sequence}\n")

        fields = "qlen sseqid pident length evalue bitscore qstart qend sstart send stitle"
        cmd = [
            binary,
            "-query", query,
            "-db", db_prefix,
            "-outfmt", f"6 {fields}",
            "-evalue", str(evalue_threshold),
            "-max_target_seqs", str(max_hits),
            "-num_threads", str(threads),
        ]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return {"error": f"Local {program} timed out after 600s"}

        if proc.returncode != 0:
            return {"error": f"Local {program} failed: {proc.stderr[:400]}"}

        hits: List[Dict] = []
        seen = set()
        for line in proc.stdout.splitlines():
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 11:
                continue
            (_qlen, sseqid, pident, alnlen, evalue, bits,
             qstart, qend, sstart, send) = parts[:10]
            stitle = "\t".join(parts[10:])

            if sseqid in seen:
                continue
            seen.add(sseqid)

            # sseqid looks like sp|P61626|LYSC_HUMAN -- accession is field 2.
            accession = sseqid.split("|")[1] if "|" in sseqid else sseqid

            organism = "Unknown"
            m = re.search(r"OS=(.+?)(?:\s+OX=|\s+GN=|\s+PE=|\s+SV=|$)", stitle)
            if m:
                organism = m.group(1).strip()
            else:
                m = re.search(r"\[([^\]]+)\]\s*$", stitle)
                if m:
                    organism = m.group(1).strip()

            hits.append({
                "accession": accession,
                "title": stitle,
                "scientific_name": organism,
                "hsps": [{
                    "evalue": float(evalue),
                    "bit_score": float(bits),
                    "identity_percent": round(float(pident), 1),
                    "query_coverage": round(
                        (int(qend) - int(qstart) + 1) / max(len(sequence), 1) * 100, 1
                    ),
                    "alignment_length": int(alnlen),
                    "hit_from": int(sstart),
                    "hit_to": int(send),
                }],
            })
            if len(hits) >= max_hits:
                break

        return {
            "query_length": len(sequence),
            "program": program,
            "database": os.path.basename(db_prefix),
            "num_hits": len(hits),
            "hits": hits,
        }


async def _poll_ncbi(client, put_url: str, rid: str, deadline: float) -> Optional[object]:
    """
    Poll an NCBI BLAST RID until READY or the wall-clock deadline passes.

    Returns the final response, or None on timeout/failure. Interval backs off
    from 5s to 20s so a long queue wait costs few requests (NCBI asks callers
    not to poll more than once every ~10s for long jobs).
    """
    get_params = {"CMD": "Get", "RID": rid, "FORMAT_TYPE": "JSON2"}
    interval = 5.0
    while time.monotonic() < deadline:
        await asyncio.sleep(interval)
        interval = min(interval * 1.3, 20.0)
        try:
            response = await client.get(put_url, params=get_params)
        except Exception:
            continue
        if "Status=WAITING" in response.text:
            continue
        if "Status=FAILED" in response.text or "Status=UNKNOWN" in response.text:
            return "FAILED"
        if "Status=READY" in response.text or '"BlastOutput2"' in response.text:
            return response
    return None


class BlastNucleotideTool(BioinformaticsTool):
    """
    BLAST nucleotide search tool using NCBI BLAST API.

    Searches the NCBI nucleotide database for sequences similar to the query.
    """

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "blast_nucleotide",
            "description": "Search NCBI BLAST for similar nucleotide sequences. Returns top hits with accessions, descriptions, e-values, identity percentages, and subject hit coordinates (hit_from, hit_to). For human genome alignment use entrez_query='Homo sapiens[Organism]' to restrict search and improve speed.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "DNA or RNA sequence (A, T/U, G, C characters)"
                    },
                    "database": {
                        "type": "string",
                        "description": "Database to search",
                        "enum": ["nt", "refseq_genomic"],
                        "default": "nt"
                    },
                    "entrez_query": {
                        "type": "string",
                        "description": "Entrez query to restrict search (e.g. 'Homo sapiens[Organism]' for human-only search, greatly speeds up alignment)"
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
        database: str = "nt",
        entrez_query: str = "",
        max_hits: int = 10,
        evalue_threshold: float = 0.001
    , **kwargs) -> ToolResult:
        """
        Execute BLAST nucleotide search: local database first, then NCBI.

        Local is skipped when entrez_query is set (taxonomic restriction is an
        NCBI-server-side feature with no local equivalent) so the caller still
        gets the filtering they asked for rather than silently-unfiltered hits.
        """
        try:
            sequence_clean = re.sub(r'[^A-Za-z]', '', sequence.upper())
            local_db = None if entrez_query else _local_db_path(database)
            if local_db and len(sequence_clean) >= 10:
                local = _run_local_blast(
                    "blastn", sequence_clean, local_db, max_hits, evalue_threshold
                )
                if "error" not in local and (
                    local.get("num_hits", 0) > 0 or _local_is_authoritative(database)
                ):
                    return ToolResult(
                        success=True, data=local,
                        metadata={"database": database, "program": "blastn",
                                  "execution": "local"},
                    )

            result = run_async(self._async_blast_search(
                sequence, database, max_hits, evalue_threshold, entrez_query
            ))

            if "error" in result:
                return ToolResult(
                    success=False,
                    data=None,
                    error=result["error"]
                )

            return ToolResult(
                success=True,
                data=result,
                metadata={"database": database, "program": "blastn",
                          "execution": "remote_ncbi"}
            )

        except Exception as e:
            import traceback
            error_msg = str(e) if str(e) else type(e).__name__
            return ToolResult(
                success=False,
                data=None,
                error=f"BLAST execution failed: {error_msg}",
                metadata={"exception_type": type(e).__name__, "traceback": traceback.format_exc()}
            )

    async def _async_blast_search(
        self,
        sequence: str,
        database: str,
        max_hits: int,
        evalue_threshold: float,
        entrez_query: str = "",
    ) -> Dict:
        """
        Async BLAST search implementation.

        Extracted from mcp_servers/sequence_server.py lines 20-144.
        """
        # Clean sequence
        sequence = re.sub(r'[^A-Za-z]', '', sequence.upper())

        if len(sequence) < 10:
            return {"error": "Sequence too short (minimum 10 residues)"}

        # NCBI BLAST API endpoint
        put_url = "https://blast.ncbi.nlm.nih.gov/blast/Blast.cgi"

        async with httpx.AsyncClient(timeout=120.0) as client:
            # Submit BLAST job
            put_params = {
                "CMD": "Put",
                "PROGRAM": "blastn",  # nucleotide search
                "DATABASE": database,
                "QUERY": sequence,
                "FORMAT_TYPE": "JSON2",
                "HITLIST_SIZE": max_hits,
                "EXPECT": evalue_threshold,
                "MEGABLAST": "on",   # faster for near-identical sequences (word size 28)
            }
            if entrez_query:
                put_params["ENTREZ_QUERY"] = entrez_query

            try:
                response = await client.post(put_url, data=put_params)
                response.raise_for_status()

                # Extract RID (Request ID)
                rid_match = re.search(r'RID = (\w+)', response.text)
                if not rid_match:
                    return {"error": "Failed to submit BLAST job", "response": response.text[:500]}

                rid = rid_match.group(1)

                polled = await _poll_ncbi(
                    client, put_url, rid, time.monotonic() + REMOTE_TIMEOUT
                )
                if polled == "FAILED":
                    return {"error": f"NCBI BLAST job {rid} failed server-side"}
                if polled is None:
                    return {
                        "error": (
                            f"NCBI BLAST job {rid} did not finish within "
                            f"{REMOTE_TIMEOUT}s. NCBI's public queue is congested; "
                            f"use mmseqs_nucleotide (local, seconds) or raise "
                            f"BLAST_REMOTE_TIMEOUT."
                        )
                    }
                response = polled

                # Parse JSON results
                try:
                    data = response.json()
                except:
                    # Try to extract JSON from response
                    json_match = re.search(r'(\{.*"BlastOutput2".*\})', response.text, re.DOTALL)
                    if json_match:
                        data = json.loads(json_match.group(1))
                    else:
                        return {"error": "Failed to parse BLAST results", "raw": response.text[:1000]}

                # Extract hits
                hits = []
                try:
                    results = data.get("BlastOutput2", [{}])[0]
                    report = results.get("report", {})
                    search = report.get("results", {}).get("search", {})

                    for hit in search.get("hits", [])[:max_hits]:
                        hit_info = {
                            "accession": hit.get("description", [{}])[0].get("accession", ""),
                            "title": hit.get("description", [{}])[0].get("title", ""),
                            "scientific_name": hit.get("description", [{}])[0].get("sciname", ""),
                            "hsps": []
                        }

                        for hsp in hit.get("hsps", []):
                            hit_info["hsps"].append({
                                "evalue": hsp.get("evalue"),
                                "bit_score": hsp.get("bit_score"),
                                "identity_percent": round(hsp.get("identity", 0) / hsp.get("align_len", 1) * 100, 1),
                                "query_coverage": round((hsp.get("query_to", 0) - hsp.get("query_from", 0) + 1) / len(sequence) * 100, 1),
                                "alignment_length": hsp.get("align_len"),
                                "hit_from": hsp.get("hit_from"),
                                "hit_to": hsp.get("hit_to"),
                                "hit_strand": hsp.get("hit_strand"),
                            })

                        hits.append(hit_info)

                except Exception as e:
                    return {"error": f"Failed to parse hits: {str(e)}", "raw_data": str(data)[:1000]}

                return {
                    "query_length": len(sequence),
                    "program": "blastn",
                    "database": database,
                    "num_hits": len(hits),
                    "hits": hits
                }

            except Exception as e:
                return {"error": f"BLAST request failed: {type(e).__name__}: {e}"}

    def mock_execute(
        self,
        sequence: str,
        database: str = "nt",
        max_hits: int = 10,
        evalue_threshold: float = 0.001
    ) -> ToolResult:
        """
        Mock BLAST execution for testing.

        Returns realistic fake BLAST results.
        """
        return ToolResult(
            success=True,
            data={
                "query_length": len(sequence),
                "program": "blastn",
                "database": database,
                "num_hits": min(max_hits, 2),
                "hits": [
                    {
                        "accession": "NM_000546.6",
                        "title": "Homo sapiens tumor protein p53 (TP53), mRNA",
                        "scientific_name": "Homo sapiens",
                        "hsps": [
                            {
                                "evalue": 0.0,
                                "bit_score": 1200.0,
                                "identity_percent": 98.5,
                                "query_coverage": 95.0,
                                "alignment_length": min(len(sequence), 1000)
                            }
                        ]
                    },
                    {
                        "accession": "XM_011543509.2",
                        "title": "PREDICTED: Homo sapiens tumor protein p53 (TP53), transcript variant X1, mRNA",
                        "scientific_name": "Homo sapiens",
                        "hsps": [
                            {
                                "evalue": 1e-150,
                                "bit_score": 1150.0,
                                "identity_percent": 96.8,
                                "query_coverage": 92.0,
                                "alignment_length": min(len(sequence), 950)
                            }
                        ]
                    }
                ][:max_hits]
            },
            metadata={"mock": True}
        )


class BlastProteinTool(BioinformaticsTool):
    """
    BLAST protein search tool using NCBI BLAST API.

    Searches the NCBI protein database for sequences similar to the query.
    """

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "blast_protein",
            "description": "Search NCBI BLAST for similar protein sequences. Returns top hits with accessions, descriptions, e-values, and identity percentages.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (single letter amino acid codes)"
                    },
                    "database": {
                        "type": "string",
                        "description": "Database to search",
                        "enum": ["nr", "refseq_protein", "swissprot", "pdb"],
                        "default": "nr"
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
        database: str = "nr",
        max_hits: int = 10,
        evalue_threshold: float = 0.001
    , **kwargs) -> ToolResult:
        """
        Execute BLAST protein search: local database first, then NCBI.

        'nr' and 'refseq_protein' deliberately do NOT fall back to the local
        Swiss-Prot volume -- a caller asking for nr wants breadth Swiss-Prot
        does not have, and quietly answering from a 570k-sequence curated
        subset would look like a successful nr search. Those go straight
        remote. Explicit 'swissprot' requests are served locally in seconds.
        """
        try:
            sequence_clean = re.sub(r'[^A-Za-z]', '', sequence.upper())
            local_db = _local_db_path(database)
            if local_db and len(sequence_clean) >= 10:
                local = _run_local_blast(
                    "blastp", sequence_clean, local_db, max_hits, evalue_threshold
                )
                if "error" not in local and (
                    local.get("num_hits", 0) > 0 or _local_is_authoritative(database)
                ):
                    return ToolResult(
                        success=True, data=local,
                        metadata={"database": database, "program": "blastp",
                                  "execution": "local"},
                    )

            result = run_async(self._async_blastp_search(
                sequence, database, max_hits, evalue_threshold
            ))

            if "error" in result:
                return ToolResult(
                    success=False,
                    data=None,
                    error=result["error"]
                )

            return ToolResult(
                success=True,
                data=result,
                metadata={"database": database, "program": "blastp",
                          "execution": "remote_ncbi"}
            )

        except Exception as e:
            import traceback
            error_msg = str(e) if str(e) else type(e).__name__
            return ToolResult(
                success=False,
                data=None,
                error=f"BLASTP execution failed: {error_msg}",
                metadata={"exception_type": type(e).__name__, "traceback": traceback.format_exc()}
            )

    async def _async_blastp_search(
        self,
        sequence: str,
        database: str,
        max_hits: int,
        evalue_threshold: float
    ) -> Dict:
        """Async BLASTP search - same logic as nucleotide but with blastp program."""
        # Clean sequence
        sequence = re.sub(r'[^A-Za-z]', '', sequence.upper())

        if len(sequence) < 10:
            return {"error": "Sequence too short (minimum 10 residues)"}

        put_url = "https://blast.ncbi.nlm.nih.gov/blast/Blast.cgi"

        async with httpx.AsyncClient(timeout=120.0) as client:
            put_params = {
                "CMD": "Put",
                "PROGRAM": "blastp",  # protein search
                "DATABASE": database,
                "QUERY": sequence,
                "FORMAT_TYPE": "JSON2",
                "HITLIST_SIZE": max_hits,
                "EXPECT": evalue_threshold,
            }

            try:
                response = await client.post(put_url, data=put_params)
                response.raise_for_status()

                rid_match = re.search(r'RID = (\w+)', response.text)
                if not rid_match:
                    return {"error": "Failed to submit BLAST job"}

                rid = rid_match.group(1)

                polled = await _poll_ncbi(
                    client, put_url, rid, time.monotonic() + REMOTE_TIMEOUT
                )
                if polled == "FAILED":
                    return {"error": f"NCBI BLASTP job {rid} failed server-side"}
                if polled is None:
                    return {
                        "error": (
                            f"NCBI BLASTP job {rid} did not finish within "
                            f"{REMOTE_TIMEOUT}s. NCBI's public queue is congested; "
                            f"use mmseqs_protein (local, seconds) or raise "
                            f"BLAST_REMOTE_TIMEOUT."
                        )
                    }
                response = polled

                try:
                    data = response.json()
                except:
                    json_match = re.search(r'(\{.*"BlastOutput2".*\})', response.text, re.DOTALL)
                    if json_match:
                        data = json.loads(json_match.group(1))
                    else:
                        return {"error": "Failed to parse BLAST results"}

                hits = []
                try:
                    results = data.get("BlastOutput2", [{}])[0]
                    report = results.get("report", {})
                    search = report.get("results", {}).get("search", {})

                    for hit in search.get("hits", [])[:max_hits]:
                        hit_info = {
                            "accession": hit.get("description", [{}])[0].get("accession", ""),
                            "title": hit.get("description", [{}])[0].get("title", ""),
                            "scientific_name": hit.get("description", [{}])[0].get("sciname", ""),
                            "hsps": []
                        }

                        for hsp in hit.get("hsps", []):
                            hit_info["hsps"].append({
                                "evalue": hsp.get("evalue"),
                                "bit_score": hsp.get("bit_score"),
                                "identity_percent": round(hsp.get("identity", 0) / hsp.get("align_len", 1) * 100, 1),
                                "query_coverage": round((hsp.get("query_to", 0) - hsp.get("query_from", 0) + 1) / len(sequence) * 100, 1),
                                "alignment_length": hsp.get("align_len"),
                            })

                        hits.append(hit_info)

                except Exception as e:
                    return {"error": f"Failed to parse hits: {str(e)}"}

                return {
                    "query_length": len(sequence),
                    "program": "blastp",
                    "database": database,
                    "num_hits": len(hits),
                    "hits": hits
                }

            except Exception as e:
                return {"error": f"BLASTP request failed: {type(e).__name__}: {e}"}

    def mock_execute(
        self,
        sequence: str,
        database: str = "nr",
        max_hits: int = 10,
        evalue_threshold: float = 0.001
    ) -> ToolResult:
        """Mock BLASTP execution for testing."""
        return ToolResult(
            success=True,
            data={
                "query_length": len(sequence),
                "program": "blastp",
                "database": database,
                "num_hits": 1,
                "hits": [
                    {
                        "accession": "P04637",
                        "title": "Cellular tumor antigen p53 [Homo sapiens]",
                        "scientific_name": "Homo sapiens",
                        "hsps": [
                            {
                                "evalue": 0.0,
                                "bit_score": 800.0,
                                "identity_percent": 99.0,
                                "query_coverage": 98.0,
                                "alignment_length": min(len(sequence), 400)
                            }
                        ]
                    }
                ]
            },
            metadata={"mock": True}
        )
