"""
Prodigal prokaryotic gene prediction tool.

Fast and accurate gene finding for bacteria and archaea.
GitHub: https://github.com/hyattpd/Prodigal
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

from sequora_mcp.tools.base import BioinformaticsTool, ToolResult


class ProdigalTool(BioinformaticsTool):
    """Prodigal tool for bacterial and archaeal gene prediction."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.prodigal_bin = "prodigal"

    @property
    def schema(self) -> Dict:
        return {
            "name": "prodigal_gene_prediction",
            "description": "Predict protein-coding genes in bacterial and archaeal genomes using Prodigal. Fast and accurate for prokaryotes.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Genomic DNA sequence (FASTA format)"
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["single", "meta"],
                        "default": "single",
                        "description": "single=single genome, meta=metagenome/short contigs"
                    },
                    "output_format": {
                        "type": "string",
                        "enum": ["gff", "gbk", "proteins", "nucleotides"],
                        "default": "gff"
                    },
                    "translation_table": {
                        "type": "integer",
                        "default": 11,
                        "description": "Genetic code table (11=bacterial, 4=mycoplasma)"
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(self, sequence: str, mode: str = "single",
                     output_format: str = "gff", translation_table: int = 11,
                     **kwargs) -> ToolResult:
        """Execute Prodigal gene prediction."""
        try:
            # Write sequence to file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as f:
                if not sequence.startswith('>'):
                    f.write(">input_sequence\n")
                f.write(sequence + "\n")
                input_file = f.name

            # Output files
            output_file = tempfile.mktemp(suffix=f'.{output_format}')

            # Map output format to Prodigal format flag
            format_map = {
                "gff": "gff",
                "gbk": "gbk",
                "proteins": "faa",
                "nucleotides": "fna"
            }
            prodigal_format = format_map.get(output_format, "gff")

            # Run Prodigal
            cmd = [
                self.prodigal_bin,
                "-i", input_file,
                "-o", output_file,
                "-f", prodigal_format,
                "-p", mode,
                "-g", str(translation_table)
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600
            )

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Prodigal failed: {result.stderr}"
                )

            # Parse results
            genes = self._parse_prodigal_output(output_file, output_format)

            return ToolResult(
                success=True,
                data={
                    "predicted_genes": genes,
                    "total_genes": len(genes),
                    "mode": mode,
                    "translation_table": translation_table,
                    "output_file": output_file
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(success=False, data=None, error="Prodigal timed out")
        except Exception as e:
            return ToolResult(success=False, data=None, error=f"Prodigal failed: {type(e).__name__}: {e}")

    def _parse_prodigal_output(self, output_file: str, output_format: str) -> List[Dict]:
        """Parse Prodigal output."""
        genes = []
        if output_format == "gff":
            with open(output_file) as f:
                for line in f:
                    if line.startswith('#') or not line.strip():
                        continue
                    parts = line.strip().split('\t')
                    if len(parts) >= 9:
                        genes.append({
                            "seqid": parts[0],
                            "start": int(parts[3]),
                            "end": int(parts[4]),
                            "strand": parts[6],
                            "attributes": parts[8]
                        })
        return genes

    def mock_execute(self, **kwargs) -> ToolResult:
        """Mock Prodigal output."""
        return ToolResult(
            success=True,
            data={
                "predicted_genes": [
                    {"seqid": "seq1", "start": 100, "end": 1200, "strand": "+"},
                    {"seqid": "seq1", "start": 1500, "end": 2400, "strand": "+"}
                ],
                "total_genes": 2,
                "mode": "single",
                "note": "Mock data"
            }
        )
