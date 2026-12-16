"""
Fast species identification tools using BLAST-based approaches.

Provides intelligent, fast species identification without requiring large
Kraken databases. Uses BLAST against targeted taxonomic databases.
"""

import httpx
import asyncio
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional
from collections import Counter

from sequora_mcp.paths import DATA_DIR, find_binary
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult, run_async
from sequora_mcp.middleware.rate_limiter import get_rate_limiter


class FastSpeciesIdentificationTool(BioinformaticsTool):
    """
    Fast species identification using targeted BLAST search.

    Instead of Kraken's large database approach, this uses BLAST against
    RefSeq or nt database with taxonomic filtering for fast, accurate results.

    Strategy:
    1. BLAST against 16S/18S rRNA database for bacteria/fungi (fast)
    2. BLAST against RefSeq representative genomes (comprehensive)
    3. Parse taxonomy from BLAST hits
    4. Provide confidence based on hit quality and consensus
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "identify_species",
            "description": "Fast species identification from DNA sequence using BLAST against curated databases. Returns top species matches with confidence scores and taxonomic lineage.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "DNA sequence (ATGC characters)"
                    },
                    "database": {
                        "type": "string",
                        "description": "Database to search",
                        "enum": ["auto", "16S", "refseq_representative", "nt"],
                        "default": "auto"
                    },
                    "max_species": {
                        "type": "integer",
                        "description": "Maximum species to return (default 5)",
                        "default": 5
                    },
                    "evalue_threshold": {
                        "type": "number",
                        "description": "E-value threshold (default 1e-20 for high specificity)",
                        "default": 1e-20
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(
        self,
        sequence: str,
        database: str = "auto",
        max_species: int = 5,
        max_predictions: int = None,  # Alias for max_species
        evalue_threshold: float = 1e-20,
        **kwargs
    ) -> ToolResult:
        """Execute species identification."""
        # Handle parameter alias
        if max_predictions is not None:
            max_species = max_predictions

        # Local SILVA first. This tool previously went straight to NCBI's public
        # BLAST for everything, which in the 2026-10-04 audit took 337s and then
        # timed out -- useless for the rRNA-amplicon case it is most often asked
        # about. SILVA 138.2 SSU Ref NR99 is now built locally
        # (data/blast_databases/silva) and answers the same question in <1s with
        # a full taxonomic lineage, which is exactly what this tool returns.
        # Falls through to the remote path for non-rRNA input or no SILVA hit.
        local = self._silva_identify(sequence, max_species)
        if local is not None:
            return local

        try:
            result = run_async(self._async_identify(
                sequence, database, max_species, evalue_threshold
            ))
            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(success=True, data=result)
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Species identification failed: {type(e).__name__}: {e}"
            )

    # SILVA ships a full taxonomy string per entry, e.g.
    #   Bacteria;Pseudomonadota;Gammaproteobacteria;Enterobacterales;
    #   Enterobacteriaceae;Escherichia-Shigella
    # so lineage comes straight from the hit title with no taxonomy lookup.
    _SILVA_DB = DATA_DIR / "blast_databases" / "silva"

    def _silva_identify(self, sequence: str, max_species: int):
        """
        Identify species by BLASTN against local SILVA rRNA.

        Returns a ToolResult on success, or None to tell the caller to fall
        through to the remote path (no local DB, blastn missing, or no hit --
        e.g. the query is not rRNA).
        """
        seq = re.sub(r'[^ATGCUatgcu]', '', sequence.upper()).replace('U', 'T')
        if len(seq) < 100:
            return None
        if not any(self._SILVA_DB.parent.glob("silva.n*")):
            return None

        blastn = find_binary("blastn")
        if not blastn:
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            qpath = Path(tmpdir) / "q.fa"
            qpath.write_text(f">query\n{seq}\n")
            cmd = [
                blastn, "-query", str(qpath), "-db", str(self._SILVA_DB),
                "-outfmt", "6 pident length evalue bitscore stitle",
                "-evalue", "1e-10", "-max_target_seqs", str(max(max_species * 10, 50)),
                "-num_threads", str(
                    os.environ.get("BLAST_THREADS")
                    or os.environ.get("SLURM_CPUS_PER_TASK") or 4),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            except Exception:
                return None
            if proc.returncode != 0 or not proc.stdout.strip():
                return None

        # Consensus: group hits by organism (last field of the lineage), score
        # each by how many independent hits support it weighted by identity --
        # the same consensus logic this tool documents for the remote path.
        from collections import defaultdict
        support = defaultdict(list)
        lineage_of = {}
        for line in proc.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            pident, _alnlen, evalue, _bits = parts[0], parts[1], parts[2], parts[3]
            stitle = "\t".join(parts[4:])
            # stitle = "<accession> <semicolon;separated;lineage>"
            bits = stitle.split(None, 1)
            lineage = bits[1].strip() if len(bits) > 1 else ""
            if not lineage:
                continue
            organism = lineage.split(";")[-1].strip()
            support[organism].append((float(pident), float(evalue)))
            lineage_of.setdefault(organism, lineage)

        if not support:
            return None

        predictions = []
        for organism, hits in support.items():
            best_id = max(h[0] for h in hits)
            best_ev = min(h[1] for h in hits)
            predictions.append({
                "species": organism,
                "lineage": lineage_of[organism],
                "supporting_hits": len(hits),
                "best_identity_percent": round(best_id, 2),
                "best_evalue": best_ev,
                # Confidence blends identity with how many independent SILVA
                # entries agree, capped so a single perfect hit cannot read as
                # certainty on its own.
                "confidence": round(
                    min(best_id / 100.0 * (0.7 + 0.3 * min(len(hits), 10) / 10), 1.0), 3),
            })

        predictions.sort(key=lambda p: (-p["confidence"], -p["supporting_hits"]))
        top = predictions[:max_species]

        return ToolResult(
            success=True,
            data={
                "query_length": len(seq),
                "database": "SILVA 138.2 SSU Ref NR99 (local)",
                "best_match": top[0]["species"],
                "best_lineage": top[0]["lineage"],
                "best_identity_percent": top[0]["best_identity_percent"],
                "num_predictions": len(top),
                "predictions": top,
            },
            metadata={"execution": "local", "database": "silva"},
        )

    async def _async_identify(
        self,
        sequence: str,
        database: str,
        max_species: int,
        evalue_threshold: float
    ) -> Dict:
        """Async species identification implementation."""
        # Clean sequence
        sequence = re.sub(r'[^ATGCUatgcu]', '', sequence.upper())
        sequence = sequence.replace('U', 'T')

        if len(sequence) < 100:
            return {"error": "Sequence too short for reliable species ID (minimum 100 bp)"}

        # Auto-select database based on sequence characteristics
        if database == "auto":
            database = self._select_database(sequence)

        # Perform BLAST search
        blast_url = "https://blast.ncbi.nlm.nih.gov/blast/Blast.cgi"

        try:
            limiter = get_rate_limiter()
            await limiter.acquire("ncbi")

            async with httpx.AsyncClient(timeout=180.0) as client:
                # Submit BLAST job
                put_params = {
                    "CMD": "Put",
                    "PROGRAM": "blastn",
                    "DATABASE": self._get_blast_db(database),
                    "QUERY": sequence,
                    "FORMAT_TYPE": "JSON2",
                    "HITLIST_SIZE": 50,  # Get more hits for consensus
                    "EXPECT": evalue_threshold,
                    "MEGABLAST": "on"  # Fast, high similarity search
                }

                response = await client.post(blast_url, data=put_params)
                response.raise_for_status()

                # Extract RID
                rid_match = re.search(r'RID = (\w+)', response.text)
                if not rid_match:
                    return {"error": "Failed to submit BLAST job"}

                rid = rid_match.group(1)

                # Poll for results
                get_params = {"CMD": "Get", "RID": rid, "FORMAT_TYPE": "JSON2"}

                for attempt in range(60):  # 5 minutes max
                    await asyncio.sleep(5)
                    await limiter.acquire("ncbi")

                    response = await client.get(blast_url, params=get_params)

                    if "Status=WAITING" in response.text:
                        continue
                    elif "Status=READY" in response.text or response.headers.get("content-type", "").startswith("application/json"):
                        break
                else:
                    return {"error": "BLAST search timed out"}

                # Parse results
                data = response.json()
                species_results = self._parse_blast_taxonomy(data, max_species)

                return species_results

        except Exception as e:
            return {"error": f"BLAST error: {type(e).__name__}: {e}"}

    def _select_database(self, sequence: str) -> str:
        """Auto-select best database based on sequence."""
        # Check if sequence looks like ribosomal RNA (conserved regions)
        # This is a simplified heuristic
        if len(sequence) < 2000 and any(motif in sequence for motif in ["GTGCCAGC", "GTAGTCGG"]):
            return "16S"
        else:
            return "refseq_representative"

    def _get_blast_db(self, database: str) -> str:
        """Map database name to BLAST database."""
        mapping = {
            "16S": "16S_ribosomal_RNA",
            "refseq_representative": "refseq_representative_genomes",
            "nt": "nt"
        }
        return mapping.get(database, "refseq_representative_genomes")

    def _parse_blast_taxonomy(self, blast_data: dict, max_species: int) -> dict:
        """Parse BLAST results to extract species taxonomy."""
        search = blast_data.get("BlastOutput2", [{}])[0].get("report", {}).get("results", {}).get("search", {})
        hits = search.get("hits", [])

        if not hits:
            return {
                "species": [],
                "total_hits": 0,
                "message": "No significant matches found"
            }

        # Extract species from hit descriptions
        species_hits = []
        for hit in hits[:50]:  # Analyze top 50 hits
            description = hit.get("description", [{}])[0]
            title = description.get("title", "")
            sciname = description.get("sciname", "")

            # Get best HSP (high-scoring segment pair)
            hsps = hit.get("hsps", [])
            if hsps:
                best_hsp = hsps[0]
                identity = best_hsp.get("identity", 0) / best_hsp.get("align_len", 1)
                evalue = best_hsp.get("evalue", 1.0)
                bit_score = best_hsp.get("bit_score", 0)

                if sciname:
                    species_hits.append({
                        "species": sciname,
                        "title": title,
                        "identity": round(identity * 100, 2),
                        "evalue": evalue,
                        "bit_score": bit_score
                    })

        # Rank species by consensus and quality
        species_counts = Counter([hit["species"] for hit in species_hits])
        species_scores = {}

        for species, count in species_counts.items():
            # Get hits for this species
            species_data = [h for h in species_hits if h["species"] == species]
            avg_identity = sum(h["identity"] for h in species_data) / len(species_data)
            best_score = max(h["bit_score"] for h in species_data)

            # Confidence based on: consensus count, identity, and score
            confidence = min(100.0, (count / len(species_hits) * 50 + avg_identity / 2))

            species_scores[species] = {
                "species": species,
                "confidence": round(confidence, 1),
                "hit_count": count,
                "avg_identity": round(avg_identity, 2),
                "best_bit_score": best_score,
                "representative_hit": species_data[0]["title"]
            }

        # Sort by confidence
        ranked_species = sorted(
            species_scores.values(),
            key=lambda x: x["confidence"],
            reverse=True
        )[:max_species]

        return {
            "species": ranked_species,
            "total_hits": len(hits),
            "database_used": self._get_blast_db("refseq_representative"),
            "query_length": search.get("query_len", 0)
        }

    def mock_execute(self, sequence: str, **kwargs) -> ToolResult:
        """Mock species identification for testing."""
        return ToolResult(
            success=True,
            data={
                "species": [
                    {
                        "species": "Homo sapiens",
                        "confidence": 98.5,
                        "hit_count": 15,
                        "avg_identity": 99.2,
                        "best_bit_score": 1850.0,
                        "representative_hit": "Homo sapiens chromosome 17"
                    },
                    {
                        "species": "Pan troglodytes",
                        "confidence": 85.3,
                        "hit_count": 5,
                        "avg_identity": 98.1,
                        "best_bit_score": 1720.0,
                        "representative_hit": "Pan troglodytes isolate chimp1"
                    }
                ],
                "total_hits": 20,
                "database_used": "refseq_representative_genomes",
                "query_length": len(sequence)
            },
            metadata={"mock": True}
        )
