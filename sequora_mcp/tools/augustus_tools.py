"""
Augustus eukaryotic gene prediction tool.

Accurate gene finding for eukaryotic genomes using HMMs.
Website: http://bioinf.uni-greifswald.de/augustus/
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

from sequora_mcp.paths import AUGUSTUS_ENV
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult


class AugustusTool(BioinformaticsTool):
    """Augustus tool for eukaryotic gene prediction."""

    # Augustus 3.5 lives in its own conda env, not the main `sequora` one.
    #
    # Two failed attempts preceded this (both 2026-10-04): bioconda's augustus
    # 3.2.2, which the main env's solver picked, links boost 1.60 against the
    # env's boost 1.82 and dies with "libboost_iostreams.so.1.60.0: cannot open
    # shared object file"; installing augustus>=3.5 next to BUSCO gave a binary
    # needing boost 1.85 against that env's 1.77, failing the same way. A
    # dedicated env lets the solver pick a matching boost:
    #   mamba create -n sequora-augustus -c bioconda -c conda-forge "augustus>=3.5"
    # Where that env lives is a site setting (augustus_env); unset = PATH only.
    _AUGUSTUS_ENV = AUGUSTUS_ENV

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.augustus_bin = self._find_augustus_binary()
        # Augustus needs AUGUSTUS_CONFIG_PATH to find its species parameter
        # files, and its own env's lib/ on the loader path -- neither is set
        # when it is invoked from a different environment's interpreter.
        self.augustus_env = None
        env = self._AUGUSTUS_ENV
        cfg = env / "config" if env else None
        if cfg and self.augustus_bin.startswith(str(env)) and cfg.is_dir():
            lib = str(self._AUGUSTUS_ENV / "lib")
            existing = os.environ.get("LD_LIBRARY_PATH", "")
            self.augustus_env = {
                **os.environ,
                "AUGUSTUS_CONFIG_PATH": str(cfg),
                "LD_LIBRARY_PATH": f"{lib}:{existing}" if existing else lib,
            }

    def _find_augustus_binary(self) -> str:
        """Prefer the isolated env's augustus 3.5, then PATH."""
        if self._AUGUSTUS_ENV:
            env_bin = self._AUGUSTUS_ENV / "bin" / "augustus"
            if env_bin.exists():
                return str(env_bin)
        return shutil.which("augustus") or "augustus"

    @property
    def schema(self) -> Dict:
        return {
            "name": "augustus_gene_prediction",
            "description": "Predict protein-coding genes in eukaryotic genomes using Augustus. Accurate for fungi, plants, animals.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Genomic DNA sequence (FASTA format)"
                    },
                    "species": {
                        "type": "string",
                        "default": "human",
                        "description": "Species model (e.g., human, arabidopsis, yeast, fly)"
                    },
                    "output_format": {
                        "type": "string",
                        "enum": ["gff3", "gtf", "both"],
                        "default": "gff3"
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(self, sequence: str, species: str = "human",
                     output_format: str = "gff3", **kwargs) -> ToolResult:
        """Execute Augustus gene prediction."""
        try:
            # Write sequence to file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as f:
                if not sequence.startswith('>'):
                    f.write(">input_sequence\n")
                f.write(sequence + "\n")
                input_file = f.name

            # Run Augustus
            cmd = [
                self.augustus_bin,
                "--species=" + species,
                "--gff3=on" if output_format in ["gff3", "both"] else "--gff3=off",
                input_file
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=1800,  # 30 minutes
                env=self.augustus_env,
            )

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Augustus failed: {result.stderr}"
                )

            # Parse output from stdout
            genes = self._parse_augustus_output(result.stdout)

            return ToolResult(
                success=True,
                data={
                    "predicted_genes": genes,
                    "total_genes": len(genes),
                    "species_model": species,
                    "output_format": output_format
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(success=False, data=None, error="Augustus timed out")
        except Exception as e:
            return ToolResult(success=False, data=None, error=f"Augustus failed: {type(e).__name__}: {e}")

    def _parse_augustus_output(self, output: str) -> List[Dict]:
        """Parse Augustus GFF output."""
        genes = []
        for line in output.split('\n'):
            if line.startswith('#') or not line.strip():
                continue
            if '\t' in line:
                parts = line.split('\t')
                if len(parts) >= 9 and parts[2] in ['gene', 'CDS']:
                    genes.append({
                        "seqid": parts[0],
                        "type": parts[2],
                        "start": int(parts[3]),
                        "end": int(parts[4]),
                        "strand": parts[6],
                        "attributes": parts[8]
                    })
        return genes

    def mock_execute(self, species: str = "human", **kwargs) -> ToolResult:
        """Mock Augustus output."""
        return ToolResult(
            success=True,
            data={
                "predicted_genes": [
                    {
                        "seqid": "seq1",
                        "type": "gene",
                        "start": 1000,
                        "end": 5000,
                        "strand": "+",
                        "attributes": "ID=gene1"
                    }
                ],
                "total_genes": 1,
                "species_model": species,
                "note": "Mock data"
            }
        )
