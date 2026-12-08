"""
AGAT: Another GTF/GFF Analysis Toolkit.

AGAT provides tools to check, fix, pad, sanitize, convert, merge,
filter, and extract information from GFF/GTF files.

Citation: Dainat et al. (2022) Zenodo
Repository: https://github.com/NBISweden/AGAT
"""

import subprocess
import tempfile
import json
from typing import Dict, List, Optional
from pathlib import Path

from sequora_mcp.tools.base import BioinformaticsTool, ToolResult


class AGATTool(BioinformaticsTool):
    """
    AGAT GFF3/GTF manipulation toolkit.

    Provides operations:
    - Validation and quality control (agat_sp_statistics.pl)
    - Format conversion (agat_convert_sp_gxf2gxf.pl)
    - Feature extraction (agat_sp_extract_sequences.pl)
    - Filtering (agat_sp_filter_feature_by_attribute_value.pl)
    - Merging (agat_sp_merge_annotations.pl)

    Local only: Requires AGAT installed via conda/bioconda
    """

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.agat_available = self._check_agat_installation()

    def _check_agat_installation(self) -> bool:
        """Check if AGAT is installed."""
        try:
            result = subprocess.run(
                ["which", "agat_sp_statistics.pl"],
                capture_output=True,
                text=True,
                check=False
            )
            return result.returncode == 0
        except Exception:
            return False

    @property
    def schema(self) -> Dict:
        return {
            "name": "manipulate_gff",
            "description": "Manipulate GFF3/GTF files using AGAT toolkit. Operations: validate, convert, extract_sequences, filter, statistics.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "description": "Operation to perform (validate, convert, extract_sequences, filter, statistics, merge)",
                        "enum": ["validate", "convert", "extract_sequences", "filter", "statistics", "merge"]
                    },
                    "gff_content": {
                        "type": "string",
                        "description": "GFF3/GTF file content"
                    },
                    "fasta_content": {
                        "type": "string",
                        "description": "FASTA genome sequence (required for extract_sequences)"
                    },
                    "output_format": {
                        "type": "string",
                        "description": "Output format for convert operation (gff3, gtf)",
                        "default": "gff3"
                    },
                    "feature_type": {
                        "type": "string",
                        "description": "Feature type to extract (gene, CDS, exon, etc.)",
                        "default": "gene"
                    },
                    "attribute_filter": {
                        "type": "string",
                        "description": "Attribute filter for filtering operation (e.g., 'gene_biotype=protein_coding')"
                    }
                },
                "required": ["operation", "gff_content"]
            }
        }

    async def real_execute(
        self,
        operation: str,
        gff_content: str,
        fasta_content: Optional[str] = None,
        output_format: str = "gff3",
        feature_type: str = "gene",
        attribute_filter: Optional[str] = None
    ) -> ToolResult:
        """
        Execute AGAT operation.

        Args:
            operation: Operation to perform
            gff_content: GFF3/GTF file content
            fasta_content: FASTA genome sequence (for extract_sequences)
            output_format: Output format for conversion
            feature_type: Feature type to extract
            attribute_filter: Attribute filter string
        """
        if not self.agat_available:
            return ToolResult(
                success=False,
                data=None,
                error="AGAT toolkit not installed. Install via: conda install -c bioconda agat"
            )

        # Route to specific operation
        if operation == "validate":
            return await self._validate(gff_content)
        elif operation == "convert":
            return await self._convert(gff_content, output_format)
        elif operation == "extract_sequences":
            return await self._extract_sequences(gff_content, fasta_content, feature_type)
        elif operation == "filter":
            return await self._filter(gff_content, attribute_filter)
        elif operation == "statistics":
            return await self._statistics(gff_content)
        elif operation == "merge":
            return await self._merge(gff_content)
        else:
            return ToolResult(
                success=False,
                data=None,
                error=f"Unknown operation: {operation}"
            )

    async def _validate(self, gff_content: str) -> ToolResult:
        """Validate GFF3/GTF file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.gff', delete=False) as gff_file:
            gff_file.write(gff_content)
            gff_path = gff_file.name

        try:
            # Run agat_sp_statistics.pl (also validates)
            cmd = ["agat_sp_statistics.pl", "--gff", gff_path]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60
            )

            # AGAT writes validation messages to stderr
            validation_output = result.stderr + result.stdout

            # Check for errors
            has_errors = "ERROR" in validation_output or result.returncode != 0

            return ToolResult(
                success=not has_errors,
                data={
                    "valid": not has_errors,
                    "validation_output": validation_output,
                    "statistics": self._parse_statistics(validation_output)
                },
                metadata={
                    "source": "agat_validate",
                    "operation": "validate"
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                data=None,
                error="Validation timed out"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Validation error: {type(e).__name__}: {e}"
            )
        finally:
            Path(gff_path).unlink(missing_ok=True)

    async def _convert(self, gff_content: str, output_format: str) -> ToolResult:
        """Convert between GFF3 and GTF formats."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.gff', delete=False) as gff_file:
            gff_file.write(gff_content)
            gff_path = gff_file.name

        with tempfile.NamedTemporaryFile(mode='w', suffix=f'.{output_format}', delete=False) as out_file:
            out_path = out_file.name

        try:
            # Run agat_convert_sp_gxf2gxf.pl
            cmd = [
                "agat_convert_sp_gxf2gxf.pl",
                "--gff", gff_path,
                "--output", out_path
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60
            )

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Conversion failed: {result.stderr}"
                )

            # Read converted output
            with open(out_path) as f:
                converted_content = f.read()

            return ToolResult(
                success=True,
                data={
                    "output_format": output_format,
                    "converted_content": converted_content,
                    "num_lines": len(converted_content.split("\n"))
                },
                metadata={
                    "source": "agat_convert",
                    "operation": "convert"
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                data=None,
                error="Conversion timed out"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Conversion error: {type(e).__name__}: {e}"
            )
        finally:
            Path(gff_path).unlink(missing_ok=True)
            Path(out_path).unlink(missing_ok=True)

    async def _extract_sequences(
        self,
        gff_content: str,
        fasta_content: Optional[str],
        feature_type: str
    ) -> ToolResult:
        """Extract sequences for specific features."""
        if not fasta_content:
            return ToolResult(
                success=False,
                data=None,
                error="FASTA content required for sequence extraction"
            )

        with tempfile.NamedTemporaryFile(mode='w', suffix='.gff', delete=False) as gff_file:
            gff_file.write(gff_content)
            gff_path = gff_file.name

        with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as fasta_file:
            fasta_file.write(fasta_content)
            fasta_path = fasta_file.name

        with tempfile.NamedTemporaryFile(mode='w', suffix='_out.fasta', delete=False) as out_file:
            out_path = out_file.name

        try:
            # Run agat_sp_extract_sequences.pl
            cmd = [
                "agat_sp_extract_sequences.pl",
                "--gff", gff_path,
                "--fasta", fasta_path,
                "--type", feature_type,
                "--output", out_path
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120
            )

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Sequence extraction failed: {result.stderr}"
                )

            # Read extracted sequences
            with open(out_path) as f:
                extracted_sequences = f.read()

            # Count sequences
            num_sequences = extracted_sequences.count(">")

            return ToolResult(
                success=True,
                data={
                    "feature_type": feature_type,
                    "num_sequences": num_sequences,
                    "sequences": extracted_sequences
                },
                metadata={
                    "source": "agat_extract",
                    "operation": "extract_sequences"
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                data=None,
                error="Sequence extraction timed out"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Extraction error: {type(e).__name__}: {e}"
            )
        finally:
            Path(gff_path).unlink(missing_ok=True)
            Path(fasta_path).unlink(missing_ok=True)
            Path(out_path).unlink(missing_ok=True)

    async def _filter(
        self,
        gff_content: str,
        attribute_filter: Optional[str]
    ) -> ToolResult:
        """Filter GFF by attribute values."""
        if not attribute_filter:
            return ToolResult(
                success=False,
                data=None,
                error="Attribute filter required (format: 'attribute=value')"
            )

        # Parse filter: "attribute=value"
        if "=" not in attribute_filter:
            return ToolResult(
                success=False,
                data=None,
                error="Invalid filter format. Use: 'attribute=value'"
            )

        attribute, value = attribute_filter.split("=", 1)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.gff', delete=False) as gff_file:
            gff_file.write(gff_content)
            gff_path = gff_file.name

        with tempfile.NamedTemporaryFile(mode='w', suffix='_filtered.gff', delete=False) as out_file:
            out_path = out_file.name

        try:
            # Run agat_sp_filter_feature_by_attribute_value.pl
            cmd = [
                "agat_sp_filter_feature_by_attribute_value.pl",
                "--gff", gff_path,
                "--attribute", attribute,
                "--value", value,
                "--output", out_path
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60
            )

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Filtering failed: {result.stderr}"
                )

            # Read filtered output
            with open(out_path) as f:
                filtered_content = f.read()

            return ToolResult(
                success=True,
                data={
                    "attribute_filter": attribute_filter,
                    "filtered_content": filtered_content,
                    "num_lines": len(filtered_content.split("\n"))
                },
                metadata={
                    "source": "agat_filter",
                    "operation": "filter"
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                data=None,
                error="Filtering timed out"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Filtering error: {type(e).__name__}: {e}"
            )
        finally:
            Path(gff_path).unlink(missing_ok=True)
            Path(out_path).unlink(missing_ok=True)

    async def _statistics(self, gff_content: str) -> ToolResult:
        """Generate statistics for GFF file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.gff', delete=False) as gff_file:
            gff_file.write(gff_content)
            gff_path = gff_file.name

        try:
            cmd = ["agat_sp_statistics.pl", "--gff", gff_path]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60
            )

            output = result.stdout + result.stderr
            stats = self._parse_statistics(output)

            return ToolResult(
                success=True,
                data=stats,
                metadata={
                    "source": "agat_statistics",
                    "operation": "statistics"
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                data=None,
                error="Statistics generation timed out"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Statistics error: {type(e).__name__}: {e}"
            )
        finally:
            Path(gff_path).unlink(missing_ok=True)

    async def _merge(self, gff_content: str) -> ToolResult:
        """Merge overlapping features."""
        # This would require multiple GFF files, simplified here
        return ToolResult(
            success=False,
            data=None,
            error="Merge operation requires multiple GFF files (not yet implemented)"
        )

    def _parse_statistics(self, output: str) -> Dict:
        """Parse AGAT statistics output."""
        stats = {
            "num_genes": 0,
            "num_transcripts": 0,
            "num_exons": 0,
            "num_cds": 0
        }

        for line in output.split("\n"):
            if "Number of gene" in line:
                try:
                    stats["num_genes"] = int(line.split(":")[-1].strip())
                except:
                    pass
            elif "Number of mRNA" in line or "Number of transcript" in line:
                try:
                    stats["num_transcripts"] = int(line.split(":")[-1].strip())
                except:
                    pass
            elif "Number of exon" in line:
                try:
                    stats["num_exons"] = int(line.split(":")[-1].strip())
                except:
                    pass
            elif "Number of CDS" in line:
                try:
                    stats["num_cds"] = int(line.split(":")[-1].strip())
                except:
                    pass

        return stats

    async def mock_execute(self, **kwargs) -> ToolResult:
        """Mock execution for testing."""
        operation = kwargs.get("operation", "statistics")
        gff_content = kwargs.get("gff_content", "")

        if operation == "statistics":
            return ToolResult(
                success=True,
                data={
                    "num_genes": 1000,
                    "num_transcripts": 1500,
                    "num_exons": 8000,
                    "num_cds": 7500
                },
                metadata={
                    "source": "mock",
                    "note": "Mock AGAT statistics"
                }
            )
        elif operation == "validate":
            return ToolResult(
                success=True,
                data={
                    "valid": True,
                    "validation_output": "No errors found",
                    "statistics": {
                        "num_genes": 100,
                        "num_transcripts": 150,
                        "num_exons": 800,
                        "num_cds": 750
                    }
                },
                metadata={
                    "source": "mock",
                    "note": "Mock AGAT validation"
                }
            )
        else:
            return ToolResult(
                success=True,
                data={
                    "operation": operation,
                    "mock_result": "Mock operation completed"
                },
                metadata={
                    "source": "mock"
                }
            )
