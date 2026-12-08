"""
BUSCO (Benchmarking Universal Single-Copy Orthologs) tool.

Dual purpose: genome completeness assessment + gene annotation.
Website: https://busco.ezlab.org/
"""

import os
import re
import subprocess
import tempfile
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from sequora_mcp.paths import BUSCO_BIN, DATA_DIR
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult


class BUSCOTool(BioinformaticsTool):
    """
    BUSCO tool for genome completeness and gene annotation.

    Assesses genome completeness using universal single-copy orthologs
    and can annotate conserved genes.
    """

    # BUSCO lives in its own conda env, not the main `sequora` one, deliberately:
    # the bioconda busco package pins an ancient BLAST (2.2.31, from 2015) and
    # installing it alongside everything else silently downgraded blast+, which
    # broke the local BLAST databases built with blast 2.17 ("Not a valid
    # version 4 database"). Isolating it keeps both usable. Created with:
    #   mamba create -n sequora-busco -c bioconda -c conda-forge "busco>=5.7"
    # Where that env lives is a site setting (busco_bin); unset = PATH only.
    _BUSCO_ENV_BIN = BUSCO_BIN

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.busco_bin = self._find_busco_binary()

    def _find_busco_binary(self) -> str:
        """Prefer the isolated env's busco, then PATH."""
        if self._BUSCO_ENV_BIN and self._BUSCO_ENV_BIN.exists():
            return str(self._BUSCO_ENV_BIN)
        return shutil.which("busco") or "busco"

    @property
    def schema(self) -> Dict:
        return {
            "name": "busco_analysis",
            "description": "Assess genome completeness using BUSCO and annotate universal single-copy ortholog genes. Provides quality metrics and gene predictions.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Genome sequence (FASTA format) or path to FASTA file"
                    },
                    "lineage": {
                        "type": "string",
                        "description": "BUSCO lineage dataset (e.g., bacteria_odb10, fungi_odb10, metazoa_odb10)",
                        "default": "auto"
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["genome", "proteins", "transcriptome"],
                        "default": "genome",
                        "description": "BUSCO mode"
                    },
                    "output_genes": {
                        "type": "boolean",
                        "default": True,
                        "description": "Whether to output gene annotations from BUSCO genes"
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(self, sequence: str, lineage: str = "auto", mode: str = "genome",
                     output_genes: bool = True, **kwargs) -> ToolResult:
        """Execute BUSCO analysis."""
        try:
            # Write sequence to file if it's not a path. `sequence` may be a raw
            # multi-KB/MB FASTA string, so guard the path check: reject anything
            # with embedded newlines or longer than a filename can be outright,
            # and swallow OSError from exists() itself (e.g. "File name too long"
            # on Linux when a long single-line string is checked as a path).
            if "\n" not in sequence and len(sequence) < 4096:
                try:
                    looks_like_path = Path(sequence).exists()
                except OSError:
                    looks_like_path = False
            else:
                looks_like_path = False

            if looks_like_path:
                input_file = sequence
            else:
                with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as f:
                    if not sequence.startswith('>'):
                        f.write(">input_sequence\n")
                    f.write(sequence + "\n")
                    input_file = f.name

            # Create output directory
            output_dir = tempfile.mkdtemp(prefix='busco_output_')

            # Run BUSCO
            cmd = [
                self.busco_bin,
                "-i", input_file,
                "-o", "busco_run",
                "-m", mode,
                "--out_path", output_dir,
                "-f"  # Force overwrite
            ]

            if lineage != "auto":
                cmd.extend(["-l", lineage])
            else:
                cmd.append("--auto-lineage")

            # Keep lineage datasets in one shared, persistent location. BUSCO
            # otherwise downloads them into the process CWD (`./busco_downloads`),
            # which means re-downloading per run and scattering multi-GB
            # datasets wherever the MCP server happened to start.
            download_dir = DATA_DIR / "busco_downloads"
            download_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--download_path", str(download_dir)])

            # BUSCO is a Python script whose shebang points at the sequora-busco
            # interpreter. Inheriting this process's PYTHONPATH/PYTHONHOME makes
            # that interpreter search the *sequora* env's site-packages instead of
            # its own, so it fails with "No module named 'busco'" even though
            # BUSCO is installed correctly. Strip those two variables and put
            # the busco env's bin first so its helper binaries resolve too.
            child_env = {
                k: v for k, v in os.environ.items()
                if k not in ("PYTHONPATH", "PYTHONHOME")
            }
            busco_bin_dir = str(Path(self.busco_bin).parent)
            child_env["PATH"] = busco_bin_dir + os.pathsep + child_env.get("PATH", "")

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=7200,  # 2 hour timeout for BUSCO
                cwd=str(download_dir.parent),
                env=child_env,
            )

            if result.returncode != 0:
                # BUSCO reports its real diagnostics on stdout, not stderr, so
                # using stderr alone produced the useless error "BUSCO failed: "
                # with no cause attached (seen 2026-10-04, where the actual
                # problem was a missing pytz in the busco env).
                detail = (result.stderr or "").strip() or (result.stdout or "").strip()
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"BUSCO failed (exit {result.returncode}): {detail[-600:]}"
                )

            # Parse BUSCO results
            busco_results = self._parse_busco_output(output_dir)

            # Extract gene annotations if requested
            gene_annotations = []
            if output_genes:
                gene_annotations = self._extract_gene_annotations(output_dir)

            return ToolResult(
                success=True,
                data={
                    "completeness": busco_results,
                    "gene_annotations": gene_annotations if output_genes else [],
                    "lineage_used": busco_results.get("lineage", lineage),
                    "mode": mode,
                    "quality_assessment": self._assess_quality(busco_results)
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                    data=None,
                error="BUSCO timed out after 2 hours"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                    data=None,
                error=f"BUSCO execution failed: {type(e).__name__}: {e}"
            )

    def _parse_busco_output(self, output_dir: str) -> Dict:
        """
        Parse BUSCO summary results, preferring the JSON summary.

        The old text parser assumed every count line carried a "(NN.N%)"
        parenthetical and did `line.split('(')[1].split('%')[0]`. BUSCO 6.x
        writes plain counts instead --

            \t0\tComplete and single-copy BUSCOs (S)\t
            \t124\tMissing BUSCOs (M)\t

        -- so split('(')[1] yields "S)\t   " and float() raised
        "could not convert string to float: 'S)\\t   '", failing the whole tool
        on a successful BUSCO run (2026-10-04). BUSCO also writes
        short_summary.*.json alongside the text, which is stable across
        versions, so that is used when present and the text format is parsed
        defensively as a fallback.
        """
        output_path = Path(output_dir) / "busco_run"

        results = {
            "complete_single_copy": 0,
            "complete_duplicated": 0,
            "fragmented": 0,
            "missing": 0,
            "total_buscos": 0,
        }

        json_files = sorted(output_path.glob("**/short_summary*.json"))
        if json_files:
            try:
                with open(json_files[0]) as f:
                    payload = json.load(f)
                res = payload.get("results", payload) or {}
                # BUSCO's JSON gives percentages for the C/S/D/F/M fields and
                # raw counts under *_percentage-free keys depending on version;
                # read percentages, which is what this tool has always returned.
                results["complete_single_copy"] = float(
                    res.get("Single copy percentage", res.get("single_copy_percentage", 0)) or 0)
                results["complete_duplicated"] = float(
                    res.get("Multi copy percentage", res.get("multi_copy_percentage", 0)) or 0)
                results["fragmented"] = float(
                    res.get("Fragmented percentage", res.get("fragmented_percentage", 0)) or 0)
                results["missing"] = float(
                    res.get("Missing percentage", res.get("missing_percentage", 0)) or 0)
                results["total_buscos"] = int(
                    res.get("n_markers", res.get("Total markers", 0)) or 0)
                lineage = payload.get("lineage_dataset") or {}
                if isinstance(lineage, dict) and lineage.get("name"):
                    results["lineage"] = lineage["name"]
                results["complete_percentage"] = (
                    results["complete_single_copy"] + results["complete_duplicated"]
                )
                return results
            except Exception:
                pass  # fall through to the text parser

        summary_files = sorted(output_path.glob("**/short_summary*.txt"))
        if not summary_files:
            return {"error": "BUSCO summary file not found"}

        with open(summary_files[0]) as f:
            content = f.read()

        # The single-line BUSCO notation carries every percentage:
        #   C:0.0%[S:0.0%,D:0.0%],F:0.0%,M:100.0%,n:124
        notation = re.search(
            r"C:([\d.]+)%\[S:([\d.]+)%,D:([\d.]+)%\],F:([\d.]+)%,M:([\d.]+)%,n:(\d+)",
            content,
        )
        if notation:
            results["complete_single_copy"] = float(notation.group(2))
            results["complete_duplicated"] = float(notation.group(3))
            results["fragmented"] = float(notation.group(4))
            results["missing"] = float(notation.group(5))
            results["total_buscos"] = int(notation.group(6))

        lineage = re.search(r"The lineage dataset is:\s*(\S+)", content)
        if lineage:
            results["lineage"] = lineage.group(1)

        results["complete_percentage"] = (
            results["complete_single_copy"] + results["complete_duplicated"]
        )

        return results

    def _extract_gene_annotations(self, output_dir: str) -> List[Dict]:
        """Extract gene annotations from BUSCO output."""
        genes = []
        output_path = Path(output_dir) / "busco_run"

        # BUSCO outputs gene predictions in various formats
        gff_files = list(output_path.glob("**/run_*/full_table*.tsv"))

        if gff_files:
            with open(gff_files[0]) as f:
                for line in f:
                    if line.startswith('#'):
                        continue
                    parts = line.strip().split('\t')
                    if len(parts) >= 3:
                        genes.append({
                            "busco_id": parts[0],
                            "status": parts[1],
                            "sequence": parts[2] if len(parts) > 2 else None
                        })

        return genes

    def _assess_quality(self, results: Dict) -> str:
        """Assess genome quality based on BUSCO completeness."""
        complete = results.get("complete_percentage", 0)

        if complete >= 95:
            return "High quality"
        elif complete >= 85:
            return "Medium quality"
        elif complete >= 70:
            return "Low quality"
        else:
            return "Poor quality"

    def mock_execute(self, lineage: str = "auto", **kwargs) -> ToolResult:
        """Return mock BUSCO results."""
        return ToolResult(
            success=True,
            data={
                "completeness": {
                    "complete_single_copy": 95.2,
                    "complete_duplicated": 1.3,
                    "fragmented": 2.1,
                    "missing": 1.4,
                    "total_buscos": 758,
                    "complete_percentage": 96.5,
                    "lineage": "fungi_odb10"
                },
                "gene_annotations": [
                    {
                        "busco_id": "EOG092C0001",
                        "status": "Complete",
                        "sequence": "gene_001"
                    },
                    {
                        "busco_id": "EOG092C0002",
                        "status": "Complete",
                        "sequence": "gene_002"
                    }
                ],
                "lineage_used": lineage if lineage != "auto" else "fungi_odb10",
                "mode": "genome",
                "quality_assessment": "High quality",
                "note": "Mock data for testing"
            }
        )
