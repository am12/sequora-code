"""
Barrnap tool for rRNA gene prediction.

Fast bacterial and archaeal ribosomal RNA detection.
GitHub: https://github.com/tseemann/barrnap
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

from sequora_mcp.tools.base import BioinformaticsTool, ToolResult


class BarrnapTool(BioinformaticsTool):
    """Barrnap tool for rRNA gene prediction."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.barrnap_bin = "barrnap"

    @property
    def schema(self) -> Dict:
        return {
            "name": "barrnap_rrna",
            "description": "Predict ribosomal RNA (rRNA) genes using Barrnap. Fast and accurate for bacteria, archaea, eukaryotes.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Genomic DNA sequence (FASTA format)"
                    },
                    "kingdom": {
                        "type": "string",
                        "enum": ["bac", "arc", "euk", "mito"],
                        "default": "bac",
                        "description": "Kingdom: bac=bacteria, arc=archaea, euk=eukaryote, mito=mitochondria"
                    },
                    "evalue": {
                        "type": "number",
                        "default": 1e-6,
                        "description": "E-value cutoff for rRNA detection"
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(self, sequence: str, kingdom: str = "bac",
                     evalue: float = 1e-6, **kwargs) -> ToolResult:
        """Execute Barrnap rRNA prediction."""
        try:
            # Write sequence to file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as f:
                if not sequence.startswith('>'):
                    f.write(">input_sequence\n")
                f.write(sequence + "\n")
                input_file = f.name

            # Run Barrnap
            cmd = [
                self.barrnap_bin,
                "--kingdom", kingdom,
                "--evalue", str(evalue),
                input_file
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
                    error=f"Barrnap failed: {result.stderr}"
                )

            # Parse GFF3 output
            rrnas = self._parse_barrnap_output(result.stdout)

            return ToolResult(
                success=True,
                data={
                    "rrna_genes": rrnas,
                    "total_rrnas": len(rrnas),
                    "kingdom": kingdom,
                    "evalue_threshold": evalue
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(success=False, data=None, error="Barrnap timed out")
        except Exception as e:
            return ToolResult(success=False, data=None, error=f"Barrnap failed: {type(e).__name__}: {e}")

    def _parse_barrnap_output(self, gff_output: str) -> List[Dict]:
        """Parse Barrnap GFF3 output."""
        rrnas = []
        for line in gff_output.split('\n'):
            if line.startswith('#') or not line.strip():
                continue
            parts = line.strip().split('\t')
            if len(parts) >= 9:
                attributes = {}
                for attr in parts[8].split(';'):
                    if '=' in attr:
                        key, value = attr.split('=', 1)
                        attributes[key] = value

                rrnas.append({
                    "seqid": parts[0],
                    "start": int(parts[3]),
                    "end": int(parts[4]),
                    "strand": parts[6],
                    "rrna_type": attributes.get("Name", "Unknown"),
                    "product": attributes.get("product", ""),
                    "attributes": attributes
                })
        return rrnas

    def mock_execute(self, kingdom: str = "bac", **kwargs) -> ToolResult:
        """Mock Barrnap output."""
        return ToolResult(
            success=True,
            data={
                "rrna_genes": [
                    {
                        "seqid": "seq1",
                        "start": 1000,
                        "end": 2500,
                        "strand": "+",
                        "rrna_type": "16S_rRNA",
                        "product": "16S ribosomal RNA"
                    },
                    {
                        "seqid": "seq1",
                        "start": 5000,
                        "end": 8000,
                        "strand": "+",
                        "rrna_type": "23S_rRNA",
                        "product": "23S ribosomal RNA"
                    }
                ],
                "total_rrnas": 2,
                "kingdom": kingdom,
                "note": "Mock data"
            }
        )
