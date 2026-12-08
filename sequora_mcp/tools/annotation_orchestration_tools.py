"""
High-level annotation orchestration tools for autonomous genome annotation workflows.

These tools provide agent-accessible interfaces to complex annotation pipelines,
integrating multiple low-level tools into coherent workflows.
"""

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional
try:
    import gffutils
except ImportError:
    gffutils = None
from Bio import SeqIO

from sequora_mcp.paths import OPENSPLICEAI_DIR
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult


def _format_subprocess_error(result: subprocess.CompletedProcess) -> str:
    """
    Build an error message from a failed subprocess.run() result.

    These orchestration scripts (annotation_quality_framework.py,
    refine_gff_with_splicing.py) print their real diagnostic (missing
    dependency, traceback, validation failure, etc.) to stdout via plain
    print() calls before sys.exit(1) — stderr is typically empty. Surface
    both streams so the real cause is never silently dropped.
    """
    stderr = (result.stderr or "").strip()
    stdout = (result.stdout or "").strip()
    parts = []
    if stderr:
        parts.append(f"stderr: {stderr}")
    if stdout:
        parts.append(f"stdout: {stdout}")
    if not parts:
        parts.append(f"process exited with code {result.returncode} and no output")
    return " | ".join(parts)


class ScoreAnnotationQualityTool(BioinformaticsTool):
    """Comprehensive annotation quality assessment."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "score_annotation_quality",
            "description": "Comprehensive quality scoring of genome annotations including gene structure, "
                          "functional completeness, splice site validation, and BUSCO assessment. "
                          "Returns detailed quality metrics and overall score (0-100).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gff_path": {
                        "type": "string",
                        "description": "Path to GFF3 annotation file"
                    },
                    "genome_path": {
                        "type": "string",
                        "description": "Path to genome FASTA file"
                    },
                    "sequora_predictions_dir": {
                        "type": "string",
                        "description": "Optional: Directory containing Sequora functional predictions"
                    },
                    "run_busco": {
                        "type": "boolean",
                        "default": False,
                        "description": "Whether to run BUSCO assessment (computationally intensive)"
                    },
                    "lineage": {
                        "type": "string",
                        "default": "fungi_odb10",
                        "description": "BUSCO lineage dataset to use"
                    }
                },
                "required": ["gff_path", "genome_path"]
            }
        }

    def real_execute(self, gff_path: str, genome_path: str,
                     sequora_predictions_dir: str = None, run_busco: bool = False,
                     lineage: str = "fungi_odb10", **kwargs) -> ToolResult:
        """Execute comprehensive annotation quality assessment."""
        try:
            # Create temporary output directory
            output_dir = tempfile.mkdtemp(prefix='annotation_quality_')

            # Build command for annotation quality framework
            script_path = Path(__file__).parent.parent.parent / "case_studies" / "01_candida_auris" / "scripts" / "annotation_quality_framework.py"

            cmd = [
                "python", str(script_path),
                "--genome", genome_path,
                "--gff", gff_path,
                "--output-dir", output_dir
            ]

            if sequora_predictions_dir:
                cmd.extend(["--sequora-dir", sequora_predictions_dir])

            if run_busco:
                cmd.extend(["--run-busco", "--lineage", lineage])

            # Run quality assessment
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600 if run_busco else 600
            )

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    data={},
                    error=f"Quality assessment failed: {_format_subprocess_error(result)}"
                )

            # Parse quality report
            report_path = Path(output_dir) / "annotation_quality_report.json"
            if not report_path.exists():
                return ToolResult(
                    success=False,
                    data={},
                    error="Quality report not generated"
                )

            with open(report_path) as f:
                quality_data = json.load(f)

            return ToolResult(
                success=True,
                data={
                    "overall_quality_score": quality_data.get("overall_score", 0),
                    "gene_structure_metrics": quality_data.get("gene_structure", {}),
                    "functional_annotation": quality_data.get("functional_annotation", {}),
                    "splice_site_quality": quality_data.get("splice_sites", {}),
                    "trna_completeness": quality_data.get("trna_completeness", {}),
                    "busco_results": quality_data.get("busco", {}) if run_busco else None,
                    "warnings": quality_data.get("warnings", []),
                    "output_dir": output_dir,
                    "text_report": str(Path(output_dir) / "ANNOTATION_QUALITY_REPORT.txt")
                },
                metadata={
                    "tool": "AnnotationQualityFramework",
                    "gff_file": gff_path,
                    "genome_file": genome_path
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(success=False, data={}, error="Quality assessment timed out")
        except Exception as e:
            return ToolResult(success=False, data={}, error=f"Quality assessment error: {type(e).__name__}: {e}")

    def mock_execute(self, **kwargs) -> ToolResult:
        """Mock quality assessment for testing."""
        return ToolResult(
            success=True,
            data={
                "overall_quality_score": 85.0,
                "gene_structure_metrics": {
                    "gene_density_per_mb": 420.0,
                    "coding_percentage": 62.5,
                    "avg_gene_length": 1450
                },
                "functional_annotation": {
                    "percent_annotated": 95.0,
                    "avg_confidence": 0.88,
                    "high_confidence_genes": 320
                },
                "splice_site_quality": {
                    "canonical_percent": 98.5,
                    "total_introns": 18
                },
                "warnings": ["Gene density slightly above expected range"],
                "output_dir": "/tmp/mock_quality",
                "text_report": "/tmp/mock_quality/report.txt"
            }
        )


class PredictAndScoreSpliceSitesTool(BioinformaticsTool):
    """De novo splice site prediction and scoring using OpenSpliceAI."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.openspliceai_bin = "openspliceai"
        self.model_path = str(OPENSPLICEAI_DIR / "model_10000nt_rs10.pt")

    @property
    def schema(self) -> Dict:
        return {
            "name": "predict_and_score_splice_sites",
            "description": "Predict splice donor and acceptor sites de novo using OpenSpliceAI deep learning, "
                          "optionally compare with existing GFF annotations, and score splice site quality. "
                          "Returns predicted sites, scores, and validation metrics.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "genome_path": {
                        "type": "string",
                        "description": "Path to genome FASTA file"
                    },
                    "gff_path": {
                        "type": "string",
                        "description": "Optional: Existing GFF to compare predictions against"
                    },
                    "threshold": {
                        "type": "number",
                        "default": 0.5,
                        "description": "Confidence threshold for predictions (0-1)"
                    },
                    "flanking_size": {
                        "type": "integer",
                        "default": 80,
                        "description": "Flanking sequence size for prediction"
                    },
                    "validate_canonical": {
                        "type": "boolean",
                        "default": True,
                        "description": "Validate canonical splice site motifs (GT-AG)"
                    }
                },
                "required": ["genome_path"]
            }
        }

    def real_execute(self, genome_path: str, gff_path: str = None,
                     threshold: float = 0.5, flanking_size: int = 80,
                     validate_canonical: bool = True, **kwargs) -> ToolResult:
        """Execute splice site prediction and scoring."""
        try:
            # Create output directory
            output_dir = tempfile.mkdtemp(prefix='splice_prediction_')

            # Build OpenSpliceAI command
            cmd = [
                self.openspliceai_bin,
                "predict",
                "--input-sequence", genome_path,
                "--model", self.model_path,
                "--flanking-size", str(flanking_size),
                "--output-dir", output_dir,
                "--threshold", str(threshold)
            ]

            if gff_path:
                cmd.extend(["--annotation-file", gff_path])

            # Run OpenSpliceAI
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=1800
            )

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    data={},
                    error=f"OpenSpliceAI failed: {result.stderr}"
                )

            # Parse predictions
            predictions = self._parse_openspliceai_output(output_dir)

            # Validate canonical splice sites if requested
            canonical_stats = None
            if validate_canonical and predictions:
                canonical_stats = self._validate_canonical_sites(
                    predictions, genome_path
                )

            # Compare with existing GFF if provided
            comparison = None
            if gff_path and predictions:
                comparison = self._compare_with_gff(predictions, gff_path)

            return ToolResult(
                success=True,
                data={
                    "total_predictions": len(predictions),
                    "donor_sites": len([p for p in predictions if p.get('type') == 'donor']),
                    "acceptor_sites": len([p for p in predictions if p.get('type') == 'acceptor']),
                    "high_confidence": len([p for p in predictions if p.get('score', 0) > 0.9]),
                    "canonical_validation": canonical_stats,
                    "gff_comparison": comparison,
                    "predictions": predictions[:100],  # Limit to first 100 for response size
                    "full_predictions_file": str(Path(output_dir) / "splice_predictions.json"),
                    "output_dir": output_dir
                },
                metadata={
                    "tool": "OpenSpliceAI",
                    "model": "model_10000nt_rs10.pt",
                    "threshold": threshold,
                    "flanking_size": flanking_size
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(success=False, data={}, error="OpenSpliceAI timed out")
        except Exception as e:
            return ToolResult(success=False, data={}, error=f"Splice prediction error: {type(e).__name__}: {e}")

    def _parse_openspliceai_output(self, output_dir: str) -> List[Dict]:
        """Parse OpenSpliceAI output files."""
        predictions = []
        output_path = Path(output_dir)

        # Look for TSV predictions
        for pred_file in output_path.glob("*.tsv"):
            with open(pred_file) as f:
                for line in f:
                    if line.startswith('#') or not line.strip():
                        continue
                    parts = line.strip().split('\t')
                    if len(parts) >= 4:
                        predictions.append({
                            "position": int(parts[0]),
                            "type": parts[1],
                            "score": float(parts[2]),
                            "context": parts[3] if len(parts) > 3 else ""
                        })

        # Check for JSON output
        for pred_file in output_path.glob("*.json"):
            with open(pred_file) as f:
                data = json.load(f)
                if isinstance(data, list):
                    predictions.extend(data)

        # Save consolidated predictions
        with open(output_path / "splice_predictions.json", 'w') as f:
            json.dump(predictions, f, indent=2)

        return predictions

    def _validate_canonical_sites(self, predictions: List[Dict],
                                   genome_path: str) -> Dict:
        """Validate canonical splice site motifs."""
        from pyfaidx import Fasta

        genome = Fasta(genome_path)
        canonical_donors = 0
        canonical_acceptors = 0

        for pred in predictions:
            seq_id = list(genome.keys())[0]  # Assumes single chromosome
            pos = pred['position']

            if pred['type'] == 'donor':
                # Check for GT motif
                motif = str(genome[seq_id][pos:pos+2]).upper()
                if motif == 'GT':
                    canonical_donors += 1
            elif pred['type'] == 'acceptor':
                # Check for AG motif
                motif = str(genome[seq_id][pos-2:pos]).upper()
                if motif == 'AG':
                    canonical_acceptors += 1

        total_donors = len([p for p in predictions if p['type'] == 'donor'])
        total_acceptors = len([p for p in predictions if p['type'] == 'acceptor'])

        return {
            "canonical_donors": canonical_donors,
            "total_donors": total_donors,
            "canonical_acceptors": canonical_acceptors,
            "total_acceptors": total_acceptors,
            "donor_canonical_pct": (canonical_donors / total_donors * 100) if total_donors > 0 else 0,
            "acceptor_canonical_pct": (canonical_acceptors / total_acceptors * 100) if total_acceptors > 0 else 0
        }

    def _compare_with_gff(self, predictions: List[Dict], gff_path: str) -> Dict:
        """Compare predictions with existing GFF annotations."""
        try:
            db = gffutils.create_db(
                gff_path,
                ":memory:",
                force=True,
                merge_strategy="create_unique"
            )

            # Extract intron positions from GFF
            gff_introns = set()
            for gene in db.features_of_type('gene'):
                exons = sorted(list(db.children(gene, featuretype='exon')),
                              key=lambda x: x.start)
                for i in range(len(exons) - 1):
                    donor_pos = exons[i].end
                    acceptor_pos = exons[i+1].start
                    gff_introns.add(('donor', donor_pos))
                    gff_introns.add(('acceptor', acceptor_pos))

            # Compare predictions
            predicted_sites = set((p['type'], p['position']) for p in predictions)

            matches = predicted_sites & gff_introns
            novel = predicted_sites - gff_introns
            missed = gff_introns - predicted_sites

            return {
                "total_gff_sites": len(gff_introns),
                "total_predicted_sites": len(predicted_sites),
                "matching_sites": len(matches),
                "novel_sites": len(novel),
                "missed_sites": len(missed),
                "sensitivity": (len(matches) / len(gff_introns) * 100) if gff_introns else 0,
                "precision": (len(matches) / len(predicted_sites) * 100) if predicted_sites else 0
            }
        except Exception as e:
            return {"error": f"GFF comparison failed: {type(e).__name__}: {e}"}

    def mock_execute(self, **kwargs) -> ToolResult:
        """Mock splice prediction for testing."""
        return ToolResult(
            success=True,
            data={
                "total_predictions": 45,
                "donor_sites": 22,
                "acceptor_sites": 23,
                "high_confidence": 38,
                "canonical_validation": {
                    "canonical_donors": 21,
                    "total_donors": 22,
                    "canonical_acceptors": 22,
                    "total_acceptors": 23,
                    "donor_canonical_pct": 95.5,
                    "acceptor_canonical_pct": 95.7
                },
                "gff_comparison": {
                    "total_gff_sites": 40,
                    "total_predicted_sites": 45,
                    "matching_sites": 38,
                    "novel_sites": 7,
                    "missed_sites": 2,
                    "sensitivity": 95.0,
                    "precision": 84.4
                },
                "predictions": [],
                "output_dir": "/tmp/mock_splice"
            }
        )


class GenerateRefinedGFFTool(BioinformaticsTool):
    """Generate refined GFF from multiple annotation sources."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "generate_refined_gff",
            "description": "Generate refined GFF3 annotation by integrating structural annotations, "
                          "functional predictions, splice sites, and non-coding features. "
                          "Combines NCBI/reference GFF with Sequora functional annotations and de novo predictions.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "genome_path": {
                        "type": "string",
                        "description": "Path to genome FASTA file"
                    },
                    "ncbi_gff_path": {
                        "type": "string",
                        "description": "Path to NCBI/reference GFF3 file"
                    },
                    "sequora_predictions_dir": {
                        "type": "string",
                        "description": "Directory containing Sequora functional prediction JSON files"
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Output path for refined GFF3 file"
                    },
                    "include_introns": {
                        "type": "boolean",
                        "default": True,
                        "description": "Extract and include intron features"
                    },
                    "add_splice_predictions": {
                        "type": "boolean",
                        "default": False,
                        "description": "Add de novo splice site predictions"
                    },
                    "chromosome": {
                        "type": "string",
                        "description": "Optional: Specific chromosome to process"
                    }
                },
                "required": ["genome_path", "ncbi_gff_path", "sequora_predictions_dir", "output_path"]
            }
        }

    def real_execute(self, genome_path: str, ncbi_gff_path: str,
                     sequora_predictions_dir: str, output_path: str,
                     include_introns: bool = True, add_splice_predictions: bool = False,
                     chromosome: str = None, **kwargs) -> ToolResult:
        """Execute GFF refinement pipeline."""
        try:
            # Build command for GFF refinement script
            script_path = Path(__file__).parent.parent.parent / "case_studies" / "01_candida_auris" / "scripts" / "refine_gff_with_splicing.py"

            cmd = [
                "python", str(script_path),
                "--genome", genome_path,
                "--ncbi-gff", ncbi_gff_path,
                "--sequora-dir", sequora_predictions_dir,
                "--output", output_path
            ]

            if chromosome:
                cmd.extend(["--chromosome", chromosome])

            if not include_introns:
                cmd.append("--no-introns")

            if add_splice_predictions:
                cmd.append("--add-splice-predictions")

            # Run refinement
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600
            )

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    data={},
                    error=f"GFF refinement failed: {_format_subprocess_error(result)}"
                )

            # Parse output statistics
            stats = self._parse_gff_stats(output_path)

            return ToolResult(
                success=True,
                data={
                    "output_gff": output_path,
                    "total_features": stats.get("total_features", 0),
                    "genes": stats.get("genes", 0),
                    "mrnas": stats.get("mrnas", 0),
                    "exons": stats.get("exons", 0),
                    "cds": stats.get("cds", 0),
                    "introns": stats.get("introns", 0),
                    "trnas": stats.get("trnas", 0),
                    "functionally_annotated": stats.get("functionally_annotated", 0),
                    "processing_log": result.stdout
                },
                metadata={
                    "tool": "GFFRefinement",
                    "genome": genome_path,
                    "source_gff": ncbi_gff_path
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(success=False, data={}, error="GFF refinement timed out")
        except Exception as e:
            return ToolResult(success=False, data={}, error=f"GFF refinement error: {type(e).__name__}: {e}")

    def _parse_gff_stats(self, gff_path: str) -> Dict:
        """Parse statistics from generated GFF."""
        try:
            db = gffutils.create_db(gff_path, ":memory:", force=True)

            stats = {
                "total_features": db.count_features_of_type(),
                "genes": len(list(db.features_of_type('gene'))),
                "mrnas": len(list(db.features_of_type('mRNA'))),
                "exons": len(list(db.features_of_type('exon'))),
                "cds": len(list(db.features_of_type('CDS'))),
                "introns": len(list(db.features_of_type('intron'))),
                "trnas": len(list(db.features_of_type('tRNA')))
            }

            # Count functionally annotated genes
            functionally_annotated = 0
            for gene in db.features_of_type('gene'):
                if 'sequora_function' in gene.attributes:
                    functionally_annotated += 1
            stats["functionally_annotated"] = functionally_annotated

            return stats
        except Exception as e:
            return {"error": f"Failed to parse GFF stats: {str(e)}"}

    def mock_execute(self, **kwargs) -> ToolResult:
        """Mock GFF generation for testing."""
        return ToolResult(
            success=True,
            data={
                "output_gff": "/tmp/mock_refined.gff3",
                "total_features": 1450,
                "genes": 348,
                "mrnas": 342,
                "exons": 365,
                "cds": 365,
                "introns": 20,
                "trnas": 6,
                "functionally_annotated": 342,
                "processing_log": "Mock GFF generation complete"
            }
        )


class ValidateGeneModelsTool(BioinformaticsTool):
    """Validate gene model structure and consistency."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "validate_gene_models",
            "description": "Validate gene model structure including CDS frame consistency, "
                          "splice site canonical motifs, start/stop codons, and parent-child relationships. "
                          "Returns validation report with errors and warnings.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gff_path": {
                        "type": "string",
                        "description": "Path to GFF3 file to validate"
                    },
                    "genome_path": {
                        "type": "string",
                        "description": "Path to genome FASTA file"
                    },
                    "check_frame": {
                        "type": "boolean",
                        "default": True,
                        "description": "Validate CDS reading frame consistency"
                    },
                    "check_splice_sites": {
                        "type": "boolean",
                        "default": True,
                        "description": "Validate splice site motifs (GT-AG)"
                    },
                    "check_codons": {
                        "type": "boolean",
                        "default": True,
                        "description": "Validate start (ATG) and stop codons"
                    }
                },
                "required": ["gff_path", "genome_path"]
            }
        }

    def real_execute(self, gff_path: str, genome_path: str,
                     check_frame: bool = True, check_splice_sites: bool = True,
                     check_codons: bool = True, **kwargs) -> ToolResult:
        """Execute gene model validation."""
        try:
            from pyfaidx import Fasta

            db = gffutils.create_db(gff_path, ":memory:", force=True,
                                   merge_strategy="create_unique")
            genome = Fasta(genome_path)

            errors = []
            warnings = []
            validated_genes = 0

            for gene in db.features_of_type('gene'):
                validated_genes += 1
                gene_errors = []
                gene_warnings = []

                # Get mRNAs for this gene
                mrnas = list(db.children(gene, featuretype='mRNA'))
                if not mrnas:
                    gene_warnings.append(f"{gene.id}: No mRNA features")
                    continue

                for mrna in mrnas:
                    # Get CDS features
                    cds_list = sorted(list(db.children(mrna, featuretype='CDS')),
                                     key=lambda x: x.start)

                    if check_frame and cds_list:
                        # Validate frame consistency
                        frame_issues = self._check_frame_consistency(cds_list)
                        if frame_issues:
                            gene_errors.extend(frame_issues)

                    if check_splice_sites and len(cds_list) > 1:
                        # Validate splice sites
                        splice_issues = self._check_splice_sites(
                            cds_list, genome, gene.seqid
                        )
                        if splice_issues:
                            gene_warnings.extend(splice_issues)

                    if check_codons and cds_list:
                        # Validate start/stop codons
                        codon_issues = self._check_codons(
                            cds_list, genome, gene.seqid, mrna.strand
                        )
                        if codon_issues:
                            gene_errors.extend(codon_issues)

                if gene_errors:
                    errors.extend([f"{gene.id}: {e}" for e in gene_errors])
                if gene_warnings:
                    warnings.extend([f"{gene.id}: {w}" for w in gene_warnings])

            is_valid = len(errors) == 0

            return ToolResult(
                success=True,
                data={
                    "is_valid": is_valid,
                    "validated_genes": validated_genes,
                    "total_errors": len(errors),
                    "total_warnings": len(warnings),
                    "errors": errors[:50],  # Limit for response size
                    "warnings": warnings[:50],
                    "validation_summary": {
                        "frame_check": check_frame,
                        "splice_site_check": check_splice_sites,
                        "codon_check": check_codons
                    }
                },
                metadata={
                    "tool": "GeneModelValidator",
                    "gff_file": gff_path
                }
            )

        except Exception as e:
            return ToolResult(success=False, data={}, error=f"Validation error: {type(e).__name__}: {e}")

    def _check_frame_consistency(self, cds_list: List) -> List[str]:
        """Check CDS reading frame consistency."""
        issues = []
        expected_frame = 0

        for cds in cds_list:
            if cds.frame != '.' and int(cds.frame) != expected_frame:
                issues.append(f"Frame mismatch at {cds.start}: expected {expected_frame}, got {cds.frame}")

            # Calculate next expected frame
            cds_length = cds.end - cds.start + 1
            expected_frame = (3 - (cds_length % 3)) % 3

        return issues

    def _check_splice_sites(self, cds_list: List, genome, seq_id: str) -> List[str]:
        """Check canonical splice site motifs."""
        issues = []

        for i in range(len(cds_list) - 1):
            donor_pos = cds_list[i].end
            acceptor_pos = cds_list[i+1].start

            # Check donor (GT)
            donor_motif = str(genome[seq_id][donor_pos:donor_pos+2]).upper()
            if donor_motif != 'GT':
                issues.append(f"Non-canonical donor at {donor_pos}: {donor_motif}")

            # Check acceptor (AG)
            acceptor_motif = str(genome[seq_id][acceptor_pos-3:acceptor_pos-1]).upper()
            if acceptor_motif != 'AG':
                issues.append(f"Non-canonical acceptor at {acceptor_pos}: {acceptor_motif}")

        return issues

    def _check_codons(self, cds_list: List, genome, seq_id: str, strand: str) -> List[str]:
        """Check start and stop codons."""
        issues = []

        if strand == '+':
            # Start codon
            start_pos = cds_list[0].start - 1  # 0-indexed
            start_codon = str(genome[seq_id][start_pos:start_pos+3]).upper()
            if start_codon != 'ATG':
                issues.append(f"Non-ATG start codon: {start_codon}")

            # Stop codon
            stop_pos = cds_list[-1].end - 3
            stop_codon = str(genome[seq_id][stop_pos:stop_pos+3]).upper()
            if stop_codon not in ['TAA', 'TAG', 'TGA']:
                issues.append(f"Invalid stop codon: {stop_codon}")

        return issues

    def mock_execute(self, **kwargs) -> ToolResult:
        """Mock gene validation for testing."""
        return ToolResult(
            success=True,
            data={
                "is_valid": True,
                "validated_genes": 348,
                "total_errors": 0,
                "total_warnings": 5,
                "errors": [],
                "warnings": [
                    "gene-001: No mRNA features",
                    "gene-045: Non-canonical donor at 12345: GC",
                    "gene-087: Non-canonical acceptor at 34567: AC"
                ],
                "validation_summary": {
                    "frame_check": True,
                    "splice_site_check": True,
                    "codon_check": True
                }
            }
        )
