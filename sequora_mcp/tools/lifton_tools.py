"""
LiftOn (Liftoff) gene annotation liftover tool.

Transfers gene annotations between genome assemblies.
GitHub: https://github.com/agshumate/Liftoff
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from sequora_mcp.tools.base import BioinformaticsTool, ToolResult


class LiftOnTool(BioinformaticsTool):
    """
    LiftOn/Liftoff tool for transferring gene annotations between genome assemblies.

    Accurately maps annotations from one genome build to another using
    minimap2-based alignment.
    """

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.liftoff_bin = "liftoff"

    @property
    def schema(self) -> Dict:
        return {
            "name": "lifton_liftover",
            "description": "Transfer gene annotations between genome assemblies using Liftoff. Maps genes, exons, and other features from source to target genome.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "source_gff": {
                        "type": "string",
                        "description": "Path to source annotation file (GFF3 format)"
                    },
                    "target_genome": {
                        "type": "string",
                        "description": "Path to target genome FASTA file"
                    },
                    "source_genome": {
                        "type": "string",
                        "description": "Path to source genome FASTA file"
                    },
                    "sequence_identity": {
                        "type": "number",
                        "default": 0.5,
                        "description": "Minimum sequence identity for mapping (0-1)"
                    },
                    "coverage": {
                        "type": "number",
                        "default": 0.5,
                        "description": "Minimum coverage for mapping (0-1)"
                    },
                    "output_format": {
                        "type": "string",
                        "enum": ["gff3", "gtf"],
                        "default": "gff3"
                    }
                },
                "required": ["source_gff", "target_genome", "source_genome"]
            }
        }

    def real_execute(self, source_gff: str, target_genome: str, source_genome: str,
                     sequence_identity: float = 0.5, coverage: float = 0.5,
                     output_format: str = "gff3", **kwargs) -> ToolResult:
        """Execute Liftoff gene annotation transfer."""
        try:
            # Create output file
            output_file = tempfile.mktemp(suffix=f'.{output_format}')
            unmapped_file = tempfile.mktemp(suffix='_unmapped.txt')

            # Run Liftoff
            cmd = [
                self.liftoff_bin,
                "-g", source_gff,
                "-o", output_file,
                "-u", unmapped_file,
                "-s", str(sequence_identity),
                "-a", str(coverage),
                target_genome,
                source_genome
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Liftoff failed: {result.stderr}"
                )

            # Parse results
            transferred = self._count_features(output_file)
            unmapped = self._parse_unmapped(unmapped_file)

            return ToolResult(
                success=True,
                data={
                    "output_file": output_file,
                    "transferred_features": transferred,
                    "unmapped_features": unmapped,
                    "transfer_rate": transferred / (transferred + unmapped) if (transferred + unmapped) > 0 else 0,
                    "parameters": {
                        "sequence_identity": sequence_identity,
                        "coverage": coverage
                    }
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                    data=None,
                error="Liftoff timed out after 1 hour"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                    data=None,
                error=f"Liftoff execution failed: {type(e).__name__}: {e}"
            )

    def _count_features(self, gff_file: str) -> int:
        """Count features in GFF file."""
        count = 0
        try:
            with open(gff_file) as f:
                for line in f:
                    if not line.startswith('#') and line.strip():
                        count += 1
        except:
            pass
        return count

    def _parse_unmapped(self, unmapped_file: str) -> int:
        """Count unmapped features."""
        count = 0
        try:
            with open(unmapped_file) as f:
                for line in f:
                    if line.strip() and not line.startswith('#'):
                        count += 1
        except:
            pass
        return count

    def mock_execute(self, **kwargs) -> ToolResult:
        """Return mock liftover results."""
        return ToolResult(
            success=True,
            data={
                "output_file": "/tmp/mock_lifted.gff3",
                "transferred_features": 4523,
                "unmapped_features": 127,
                "transfer_rate": 0.973,
                "parameters": {
                    "sequence_identity": 0.5,
                    "coverage": 0.5
                },
                "note": "Mock data for testing"
            }
        )
