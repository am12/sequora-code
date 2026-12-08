"""
TD2 gene prediction tool using temporal difference 2 algorithm.

TD2 is a deep learning-based gene finder published in bioRxiv 2025.
GitHub: https://github.com/Markusjsommer/TD2
"""

import shutil
import subprocess
import tempfile
import json
from pathlib import Path
from typing import Dict, List, Optional

from sequora_mcp.paths import find_binary
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult


class TD2Tool(BioinformaticsTool):
    """
    TD2 gene prediction using temporal difference 2 algorithm.

    Deep learning-based gene finder for bacterial and eukaryotic genomes.
    More accurate than traditional methods like Prodigal and Augustus.
    """

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        # TD2 is a two-command pipeline, like its TransDecoder ancestor:
        # TD2.LongOrfs extracts candidate ORFs and writes longest_orfs.{cds,pep,gff3}
        # into -O, then TD2.Predict scores those with PSAURON and picks the best
        # ORF per transcript. Both are needed; see real_execute.
        self.longorfs_bin = self._find_bin("TD2.LongOrfs")
        self.td2_bin = self._find_bin("TD2.Predict")

    @staticmethod
    def _find_bin(name: str) -> str:
        """Resolve a TD2 entry point, preferring the sequora env's copy.

        The TD2 on PATH may be a stale user-site install whose shebang points at
        a Sherlock module python that no longer loads (`libpython3.9.so.1.0:
        cannot open shared object file`), so the env's own copy wins.
        """
        return find_binary(name, prefer_env=True) or name

    @property
    def schema(self) -> Dict:
        return {
            "name": "td2_gene_prediction",
            "description": "Predict protein-coding genes using TD2 deep learning algorithm. Works for both prokaryotic and eukaryotic genomes. More accurate than traditional gene finders.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Genomic DNA sequence (FASTA format or raw sequence)"
                    },
                    "organism_type": {
                        "type": "string",
                        "enum": ["prokaryote", "eukaryote", "auto"],
                        "default": "auto",
                        "description": "Organism type for gene prediction (auto-detect if not specified)"
                    },
                    "output_format": {
                        "type": "string",
                        "enum": ["gff3", "gtf", "json"],
                        "default": "gff3",
                        "description": "Output format for gene predictions"
                    },
                    "min_gene_length": {
                        "type": "integer",
                        "default": 60,
                        "description": "Minimum gene length in nucleotides (default 60 for 20 aa)"
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(self, sequence: str, organism_type: str = "auto",
                     output_format: str = "gff3", min_gene_length: int = 60,
                     **kwargs) -> ToolResult:
        """Execute TD2 gene prediction."""
        try:
            # Write sequence to temp file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as f:
                if not sequence.startswith('>'):
                    f.write(">input_sequence\n")
                f.write(sequence + "\n")
                input_file = f.name

            # Create output directory
            output_dir = tempfile.mkdtemp(prefix='td2_output_')

            # TD2 is a TWO-STEP pipeline, exactly like TransDecoder:
            #
            #   1. TD2.LongOrfs -t <fa> -O <dir>   -> longest_orfs.{cds,pep,gff3}
            #   2. TD2.Predict  -t <fa> -O <dir>   -> PSAURON-scored final ORFs
            #
            # This wrapper used to call only step 2, with flags TD2 has never
            # had (--input/--output_dir/--min_length/--organism), so every call
            # died on a usage error. Fixing the flags alone was still not
            # enough: Predict reads `<dir>/longest_orfs.cds`, which only
            # LongOrfs creates, so PSAURON silently failed and Predict crashed
            # in pandas with FileNotFoundError on `psauron_score.csv`. Running
            # LongOrfs first is the actual fix (verified 2026-10-04 end to end:
            # psauron_score.csv is produced and real ORFs are called).
            #
            # Note: TD2 is organism-agnostic (PSAURON scoring), so there is no
            # --organism equivalent; `organism_type` is accepted for interface
            # stability and echoed back, but does not change the computation.
            # Length filtering is expressed via LongOrfs' -m.
            longorfs_cmd = [
                self.longorfs_bin,
                "-t", input_file,
                "-O", output_dir,
            ]
            if min_gene_length:
                longorfs_cmd.extend(["-m", str(min_gene_length)])

            step1 = subprocess.run(
                longorfs_cmd, capture_output=True, text=True, timeout=3600
            )
            if step1.returncode != 0:
                detail = (step1.stderr or "").strip() or (step1.stdout or "").strip()
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"TD2.LongOrfs failed (exit {step1.returncode}): {detail[-500:]}"
                )

            # TD2.Predict writes its FINAL outputs (<input>.TD2.{gff3,pep,cds,bed})
            # to the current working directory, not to -O, so it is run with cwd
            # set to output_dir to keep everything together and avoid writing
            # into wherever the MCP server happens to be running.
            predict_cmd = [
                self.td2_bin,
                "-t", input_file,
                "-O", output_dir,
            ]

            step2 = subprocess.run(
                predict_cmd,
                capture_output=True,
                text=True,
                timeout=3600,  # 1 hour timeout
                cwd=output_dir,
            )

            if step2.returncode != 0:
                detail = (step2.stderr or "").strip() or (step2.stdout or "").strip()
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"TD2.Predict failed (exit {step2.returncode}): {detail[-500:]}"
                )

            # Parse TD2 output
            predictions = self._parse_td2_output(output_dir, output_format)

            # Calculate statistics
            stats = self._calculate_stats(predictions)

            return ToolResult(
                success=True,
                data={
                    "predicted_genes": predictions,
                    "total_genes": len(predictions),
                    "statistics": stats,
                    "output_dir": output_dir,
                    "organism_type": organism_type
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                    data=None,
                error="TD2 prediction timed out after 1 hour"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                    data=None,
                error=f"TD2 execution failed: {type(e).__name__}: {e}"
            )

    def _parse_td2_output(self, output_dir: str, output_format: str) -> List[Dict]:
        """
        Parse TD2's FINAL predictions.

        The output directory holds two kinds of GFF3 after a full run:
        `longest_orfs.gff3` (every candidate ORF, written by TD2.LongOrfs) and
        `<input>.TD2.gff3` (the PSAURON-scored best ORF per transcript, written
        by TD2.Predict). Only the latter is a prediction. Globbing `*.gff3`
        indiscriminately — as this did before the two-step fix — would report
        the union of candidates and final calls, inflating `total_genes` and
        emitting ORFs TD2 explicitly rejected.
        """
        output_path = Path(output_dir)

        targets = sorted(output_path.glob("*.TD2.gff3"))
        if not targets:
            # No final output: fall back to the candidate ORFs rather than
            # returning nothing, but note these are unscored.
            targets = sorted(output_path.glob("longest_orfs.gff3"))

        predictions = []
        for gff_file in targets:
            predictions.extend(self._parse_gff3(gff_file))

        return predictions

    def _parse_gff3(self, gff_file: Path) -> List[Dict]:
        """Parse GFF3 file from TD2."""
        genes = []

        with open(gff_file) as f:
            for line in f:
                if line.startswith('#'):
                    continue

                parts = line.strip().split('\t')
                if len(parts) < 9:
                    continue

                if parts[2] == 'gene' or parts[2] == 'CDS':
                    attributes = {}
                    for attr in parts[8].split(';'):
                        if '=' in attr:
                            key, value = attr.split('=', 1)
                            attributes[key] = value

                    gene = {
                        "gene_id": attributes.get("ID", f"gene_{len(genes)+1}"),
                        "seqid": parts[0],
                        "source": parts[1],
                        "type": parts[2],
                        "start": int(parts[3]),
                        "end": int(parts[4]),
                        "score": float(parts[5]) if parts[5] != '.' else None,
                        "strand": parts[6],
                        "phase": parts[7],
                        "attributes": attributes,
                        "length": int(parts[4]) - int(parts[3]) + 1
                    }
                    genes.append(gene)

        return genes

    def _calculate_stats(self, predictions: List[Dict]) -> Dict:
        """Calculate statistics about gene predictions."""
        if not predictions:
            return {
                "total_genes": 0,
                "avg_gene_length": 0,
                "plus_strand": 0,
                "minus_strand": 0
            }

        lengths = [g["length"] for g in predictions]
        plus_strand = sum(1 for g in predictions if g["strand"] == "+")
        minus_strand = sum(1 for g in predictions if g["strand"] == "-")

        return {
            "total_genes": len(predictions),
            "avg_gene_length": sum(lengths) / len(lengths),
            "min_gene_length": min(lengths),
            "max_gene_length": max(lengths),
            "plus_strand": plus_strand,
            "minus_strand": minus_strand
        }

    def mock_execute(self, sequence: str, organism_type: str = "auto", **kwargs) -> ToolResult:
        """Return mock gene predictions for testing."""
        seq_len = len(sequence)

        # Generate some realistic mock genes
        mock_genes = [
            {
                "gene_id": "gene_001",
                "seqid": "input_sequence",
                "source": "TD2",
                "type": "gene",
                "start": 100,
                "end": 1200,
                "score": 0.95,
                "strand": "+",
                "phase": "0",
                "length": 1101,
                "attributes": {
                    "ID": "gene_001",
                    "Name": "hypothetical_protein",
                    "confidence": "high"
                }
            },
            {
                "gene_id": "gene_002",
                "seqid": "input_sequence",
                "source": "TD2",
                "type": "gene",
                "start": 1500,
                "end": 2400,
                "score": 0.92,
                "strand": "+",
                "phase": "0",
                "length": 901,
                "attributes": {
                    "ID": "gene_002",
                    "Name": "conserved_protein",
                    "confidence": "high"
                }
            },
            {
                "gene_id": "gene_003",
                "seqid": "input_sequence",
                "source": "TD2",
                "type": "gene",
                "start": 3000,
                "end": 3900,
                "score": 0.88,
                "strand": "-",
                "phase": "0",
                "length": 901,
                "attributes": {
                    "ID": "gene_003",
                    "Name": "membrane_protein",
                    "confidence": "medium"
                }
            }
        ]

        return ToolResult(
            success=True,
            data={
                "predicted_genes": mock_genes,
                "total_genes": len(mock_genes),
                "statistics": self._calculate_stats(mock_genes),
                "organism_type": organism_type,
                "note": "Mock data for testing"
            }
        )
