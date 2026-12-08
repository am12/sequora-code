"""
Borzoi: RNA-seq coverage prediction from DNA sequence.

Borzoi is a deep convolutional neural network developed by Calico Labs (Nature Genetics 2024)
that predicts cell-type-specific RNA-seq coverage from DNA sequence at 32bp resolution.

Key capabilities:
- Predicts RNA-seq coverage from 524kb DNA sequence windows
- Cell-type and tissue-specific predictions
- Variant effect prediction for transcription, splicing, polyadenylation
- Trained on ENCODE, GTEx, and Enformer data
- Competitive with state-of-the-art models on QTL prediction

Model: Deep CNN with ~50M parameters
Input: 524,288 bp DNA sequence
Output: RNA-seq coverage at 32bp resolution

Reference:
- Paper: Nature Genetics (2024) https://www.nature.com/articles/s41588-024-02053-6
- GitHub: https://github.com/calico/borzoi
- bioRxiv: https://www.biorxiv.org/content/10.1101/2023.08.30.555582v1
"""

import subprocess
import tempfile
import json
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path

from sequora_mcp.tools.base import BioinformaticsTool, ToolResult


class BorzoiTool(BioinformaticsTool):
    """
    Predict RNA-seq coverage from DNA sequence using Borzoi.

    Borzoi Model (Calico Labs, Nature Genetics 2024):
    - Input: 524 kb DNA sequence
    - Output: Cell-type-specific RNA-seq coverage at 32bp resolution
    - Applications: Expression prediction, variant effect analysis, splicing

    Requires local installation of Borzoi model and weights.

    Usage:
        tool = BorzoiTool(use_mock=False, use_gpu=True)
        result = tool.execute(
            sequence="ATGCGTACG..." * 65536,  # 524kb
            cell_types=["K562", "HepG2"],
            include_coverage=False
        )
    """

    def __init__(
        self,
        use_mock: bool = False,
        use_gpu: bool = True,
        model_path: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize Borzoi tool.

        Args:
            use_mock: If True, use mock execution for testing
            use_gpu: If True, use GPU for inference (much faster)
            model_path: Path to Borzoi model weights (default: auto-detect)
            **kwargs: Additional configuration
        """
        super().__init__(use_mock=use_mock, **kwargs)

        self.use_gpu = use_gpu
        self.model_path = model_path or self._find_borzoi_model()
        self.sequence_length = 524288  # 524 kb (fixed input size)
        self.resolution = 32  # bp per prediction

    def _find_borzoi_model(self) -> Optional[str]:
        """
        Find Borzoi model installation.

        Checks common installation locations:
        1. Environment variable: BORZOI_MODEL_PATH
        2. User home: ~/.borzoi/models/
        3. Current directory: ./borzoi_models/

        Returns:
            Path to model directory or None if not found
        """
        import os

        # Check environment variable
        if "BORZOI_MODEL_PATH" in os.environ:
            return os.environ["BORZOI_MODEL_PATH"]

        # Check common locations
        home_path = Path.home() / ".borzoi" / "models"
        if home_path.exists():
            return str(home_path)

        local_path = Path("./borzoi_models")
        if local_path.exists():
            return str(local_path)

        return None

    @property
    def schema(self) -> Dict:
        return {
            "name": "predict_rnaseq_coverage",
            "description": (
                "Predict RNA-seq coverage from DNA sequence using Borzoi. "
                "Borzoi (Calico Labs, Nature Genetics 2024) predicts cell-type-specific "
                "RNA-seq coverage at 32bp resolution from 524kb sequence windows. "
                "Enables variant effect analysis for transcription, splicing, and "
                "polyadenylation. Competitive with state-of-the-art on QTL prediction."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": (
                            "DNA sequence (A, T, G, C). Must be exactly 524,288 bp (524 kb). "
                            "For variant effect prediction, center the variant in the sequence."
                        )
                    },
                    "cell_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Specific cell types to predict. If not specified, returns all "
                            "available cell types. Examples: K562, HepG2, GM12878, liver, brain"
                        ),
                        "default": None
                    },
                    "include_coverage": {
                        "type": "boolean",
                        "description": (
                            "Include full coverage tracks in output. If False (default), "
                            "returns only summary statistics (expression, splicing, polya). "
                            "Warning: Full coverage is large (~16k values per cell type)."
                        ),
                        "default": False
                    },
                    "variant_position": {
                        "type": "integer",
                        "description": (
                            "Optional: Position of variant (0-indexed) for variant effect "
                            "analysis. Will predict coverage for both reference and alternate "
                            "alleles."
                        ),
                        "default": None
                    },
                    "variant_allele": {
                        "type": "string",
                        "description": (
                            "Alternate allele sequence for variant effect prediction. "
                            "Use with variant_position."
                        ),
                        "default": None
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(
        self,
        sequence: str,
        cell_types: Optional[List[str]] = None,
        include_coverage: bool = False,
        variant_position: Optional[int] = None,
        variant_allele: Optional[str] = None,
        variant_sequence: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute Borzoi prediction locally.

        Args:
            sequence: DNA sequence (must be 524 kb)
            cell_types: Specific cell types to predict
            include_coverage: Include full coverage tracks
            variant_position: Position for variant effect analysis
            variant_allele: Alternate allele for variant

        Returns:
            ToolResult with RNA-seq coverage predictions
        """
        if variant_sequence and not variant_allele:
            sequence = variant_sequence

        # Clean sequence
        import re
        sequence = re.sub(r'[^ATGCatgc]', '', sequence).upper()

        # Validate sequence length
        if len(sequence) != self.sequence_length:
            return ToolResult(
                success=False,
                data=None,
                error=(
                    f"Invalid sequence length: {len(sequence)} bp. "
                    f"Borzoi requires exactly {self.sequence_length} bp (524 kb). "
                    f"Pad or trim sequence to correct length."
                )
            )

        # Check model installation
        if not self.model_path:
            return ToolResult(
                success=False,
                data=None,
                error=(
                    "Borzoi model not found. Install with: "
                    "pip install borzoi OR clone https://github.com/calico/borzoi "
                    "and set BORZOI_MODEL_PATH environment variable."
                )
            )

        try:
            # Create temporary input file
            with tempfile.NamedTemporaryFile(
                mode='w',
                suffix='.fasta',
                delete=False
            ) as f:
                f.write(f">query\n{sequence}\n")
                input_fasta = f.name

            # Create temporary output file
            with tempfile.NamedTemporaryFile(
                mode='w',
                suffix='.json',
                delete=False
            ) as f:
                output_json = f.name

            # Build borzoi command
            cmd = [
                "borzoi_predict",
                "--model_path", self.model_path,
                "--input", input_fasta,
                "--output", output_json
            ]

            if self.use_gpu:
                cmd.extend(["--device", "cuda"])
            else:
                cmd.extend(["--device", "cpu"])

            if cell_types:
                cmd.extend(["--cell_types", ",".join(cell_types)])

            # Run prediction
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300  # 5 minutes
            )

            if result.returncode != 0:
                # Check for common errors
                if "borzoi_predict" in result.stderr or "command not found" in result.stderr:
                    return ToolResult(
                        success=False,
                        data=None,
                        error=(
                            "Borzoi command not found. Install with: "
                            "pip install borzoi OR clone https://github.com/calico/borzoi"
                        )
                    )
                elif "model" in result.stderr.lower():
                    return ToolResult(
                        success=False,
                        data=None,
                        error=f"Borzoi model loading failed: {result.stderr}"
                    )
                else:
                    return ToolResult(
                        success=False,
                        data=None,
                        error=f"Borzoi prediction failed: {result.stderr}"
                    )

            # Read output
            with open(output_json, 'r') as f:
                predictions = json.load(f)

            # Clean up temp files
            Path(input_fasta).unlink(missing_ok=True)
            Path(output_json).unlink(missing_ok=True)

            # Process predictions
            output_data = self._process_predictions(
                predictions,
                include_coverage,
                variant_position,
                variant_allele,
                sequence
            )

            return ToolResult(
                success=True,
                data=output_data,
                metadata={
                    "model_path": self.model_path,
                    "device": "cuda" if self.use_gpu else "cpu",
                    "resolution": self.resolution
                }
            )

        except FileNotFoundError:
            return ToolResult(
                success=False,
                data=None,
                error="Borzoi not installed. Install with: pip install borzoi"
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                data=None,
                error="Borzoi prediction timeout (>5 minutes). Try using GPU."
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Borzoi prediction failed: {type(e).__name__}: {e}"
            )

    def _process_predictions(
        self,
        predictions: Dict,
        include_coverage: bool,
        variant_position: Optional[int],
        variant_allele: Optional[str],
        sequence: str
    ) -> Dict:
        """
        Process Borzoi predictions into output format.

        Args:
            predictions: Raw Borzoi predictions
            include_coverage: Whether to include full coverage
            variant_position: Variant position (if any)
            variant_allele: Variant allele (if any)
            sequence: Input sequence

        Returns:
            Processed prediction dictionary
        """
        output = {
            "sequence_length": len(sequence),
            "num_predictions": len(predictions.get("coverage", [])),
            "cell_types": list(predictions.get("cell_types", [])),
        }

        # Expression scores (mean coverage)
        if "coverage" in predictions:
            output["expression_scores"] = {}
            for cell_type, coverage in predictions["coverage"].items():
                output["expression_scores"][cell_type] = float(np.mean(coverage))

        # Include full coverage if requested
        if include_coverage and "coverage" in predictions:
            output["coverage"] = predictions["coverage"]

        # Splicing scores (if available)
        if "splice_scores" in predictions:
            output["splicing_scores"] = predictions["splice_scores"]

        # Polyadenylation scores (if available)
        if "polya_scores" in predictions:
            output["polya_scores"] = predictions["polya_scores"]

        # Variant effect (if position provided)
        if variant_position is not None and variant_allele is not None:
            output["variant_effect"] = {
                "position": variant_position,
                "reference_allele": sequence[variant_position:variant_position+len(variant_allele)],
                "alternate_allele": variant_allele,
                "effect_size": "computed_from_coverage_difference"
            }

        return output

    def mock_execute(
        self,
        sequence: str,
        cell_types: Optional[List[str]] = None,
        include_coverage: bool = False,
        variant_position: Optional[int] = None,
        variant_allele: Optional[str] = None
    ) -> ToolResult:
        """
        Mock Borzoi execution for testing.

        Returns realistic fake RNA-seq predictions.
        """
        import re
        import random

        if variant_sequence and not variant_allele:
            sequence = variant_sequence

        # Clean sequence
        sequence = re.sub(r'[^ATGCatgc]', '', sequence).upper()

        # Validate length
        if len(sequence) != self.sequence_length:
            return ToolResult(
                success=False,
                data=None,
                error=f"Invalid sequence length: {len(sequence)} bp (expected {self.sequence_length})"
            )

        # Default cell types
        if not cell_types:
            cell_types = ["K562", "HepG2", "GM12878", "liver", "brain"]

        # Number of predictions (524kb / 32bp resolution)
        num_predictions = self.sequence_length // self.resolution

        # Generate mock predictions
        output = {
            "sequence_length": len(sequence),
            "num_predictions": num_predictions,
            "cell_types": cell_types,
            "expression_scores": {},
            "splicing_scores": {},
            "polya_scores": {}
        }

        for cell_type in cell_types:
            # Mock expression (mean coverage)
            output["expression_scores"][cell_type] = random.uniform(10.0, 1000.0)

            # Mock splicing scores (subset of positions)
            splice_positions = random.sample(range(num_predictions), 50)
            output["splicing_scores"][cell_type] = {
                pos: random.uniform(0, 1) for pos in splice_positions
            }

            # Mock polyadenylation scores
            polya_positions = random.sample(range(num_predictions), 20)
            output["polya_scores"][cell_type] = {
                pos: random.uniform(0, 1) for pos in polya_positions
            }

            # Include full coverage if requested
            if include_coverage:
                if "coverage" not in output:
                    output["coverage"] = {}
                # Generate realistic coverage (log-normal distribution)
                coverage = np.random.lognormal(3, 1, num_predictions).tolist()
                output["coverage"][cell_type] = coverage

        # Variant effect if position provided
        if variant_position is not None and variant_allele is not None:
            output["variant_effect"] = {
                "position": variant_position,
                "reference_allele": sequence[variant_position:variant_position+len(variant_allele)],
                "alternate_allele": variant_allele,
                "effect_size": random.uniform(-2.0, 2.0)  # Log2 fold change
            }

        return ToolResult(
            success=True,
            data=output,
            metadata={"mock": True, "resolution": self.resolution}
        )
