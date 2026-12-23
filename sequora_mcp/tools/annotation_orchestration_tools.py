"""
Structural checks on a predicted annotation: reading frame, splice-site motifs
and start/stop codons, validated against the genome the annotation describes.
"""

import subprocess
from typing import Dict, List
try:
    import gffutils
except ImportError:
    gffutils = None

from sequora_mcp.tools.base import BioinformaticsTool, ToolResult


def _format_subprocess_error(result: subprocess.CompletedProcess) -> str:
    """
    Build an error message from a failed subprocess.run() result.

    The orchestration scripts these tools shell out to print their real
    diagnostic (missing dependency, traceback, validation failure, etc.) to
    stdout via plain print() calls before sys.exit(1) — stderr is typically
    empty. Surface both streams so the real cause is never silently dropped.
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

                mrnas = list(db.children(gene, featuretype='mRNA'))
                if not mrnas:
                    gene_warnings.append(f"{gene.id}: No mRNA features")
                    continue

                for mrna in mrnas:
                    cds_list = sorted(list(db.children(mrna, featuretype='CDS')),
                                     key=lambda x: x.start)

                    if check_frame and cds_list:
                        frame_issues = self._check_frame_consistency(cds_list)
                        if frame_issues:
                            gene_errors.extend(frame_issues)

                    if check_splice_sites and len(cds_list) > 1:
                        splice_issues = self._check_splice_sites(
                            cds_list, genome, gene.seqid
                        )
                        if splice_issues:
                            gene_warnings.extend(splice_issues)

                    if check_codons and cds_list:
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

            cds_length = cds.end - cds.start + 1
            expected_frame = (3 - (cds_length % 3)) % 3

        return issues

    def _check_splice_sites(self, cds_list: List, genome, seq_id: str) -> List[str]:
        """Check canonical splice site motifs."""
        issues = []

        for i in range(len(cds_list) - 1):
            donor_pos = cds_list[i].end
            acceptor_pos = cds_list[i+1].start

            donor_motif = str(genome[seq_id][donor_pos:donor_pos+2]).upper()
            if donor_motif != 'GT':
                issues.append(f"Non-canonical donor at {donor_pos}: {donor_motif}")

            acceptor_motif = str(genome[seq_id][acceptor_pos-3:acceptor_pos-1]).upper()
            if acceptor_motif != 'AG':
                issues.append(f"Non-canonical acceptor at {acceptor_pos}: {acceptor_motif}")

        return issues

    def _check_codons(self, cds_list: List, genome, seq_id: str, strand: str) -> List[str]:
        """Check start and stop codons."""
        issues = []

        if strand == '+':
            start_pos = cds_list[0].start - 1  # 0-indexed
            start_codon = str(genome[seq_id][start_pos:start_pos+3]).upper()
            if start_codon != 'ATG':
                issues.append(f"Non-ATG start codon: {start_codon}")

            stop_pos = cds_list[-1].end - 3
            stop_codon = str(genome[seq_id][stop_pos:stop_pos+3]).upper()
            if stop_codon not in ['TAA', 'TAG', 'TGA']:
                issues.append(f"Invalid stop codon: {stop_codon}")

        return issues
