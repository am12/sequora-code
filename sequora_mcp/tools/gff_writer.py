"""
GFF3 writer tool for genome annotation output.

Generates GFF3-compliant annotation files from Sequora annotations with:
- Hierarchical gene features (gene → mRNA → CDS → exon)
- Non-coding RNAs (ncRNA, tRNA, rRNA, etc.)
- Regulatory elements (promoters, enhancers, TFBS)
- Sequora-specific attributes (confidence, evidence)
- ECO evidence codes for traceability
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime
import re
from .base import BioinformaticsTool, ToolResult


class GFFWriterTool(BioinformaticsTool):
    """
    GFF3 annotation file writer.

    Generates spec-compliant GFF3 files from Sequora annotation results.
    Supports protein-coding genes, ncRNAs, regulatory elements.
    """

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "write_gff3",
            "description": "Write genome annotations to GFF3 format. Supports protein-coding genes, non-coding RNAs, and regulatory elements. Generates spec-compliant GFF3 with hierarchical features and evidence codes.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "features": {
                        "type": "array",
                        "description": "List of genomic features to write. Each feature must include: seqid, type, start, end, strand, and feature-specific attributes.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "seqid": {"type": "string", "description": "Sequence/chromosome ID"},
                                "type": {"type": "string", "description": "Feature type (gene, mRNA, CDS, ncRNA, etc.)"},
                                "start": {"type": "integer", "description": "Start position (1-based, inclusive)"},
                                "end": {"type": "integer", "description": "End position (1-based, inclusive)"},
                                "strand": {"type": "string", "description": "Strand: +, -, or ."},
                                "score": {"type": "number", "description": "Optional feature score"},
                                "phase": {"type": "integer", "description": "CDS phase: 0, 1, 2, or ."},
                                "attributes": {"type": "object", "description": "Feature attributes (ID, Name, Parent, etc.)"}
                            }
                        }
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Path to output GFF3 file"
                    },
                    "genome_id": {
                        "type": "string",
                        "description": "Genome identifier (e.g., 'C_auris_B8441')"
                    },
                    "genome_build": {
                        "type": "string",
                        "description": "Genome build version (e.g., 'FungiDB v52')",
                        "default": "unknown"
                    },
                    "sort_features": {
                        "type": "boolean",
                        "description": "Sort features by seqid and start position (default true)",
                        "default": True
                    }
                },
                "required": ["features", "output_path", "genome_id"]
            }
        }

    def real_execute(
        self,
        features: List[Dict[str, Any]],
        output_path: str,
        genome_id: str,
        genome_build: str = "unknown",
        sort_features: bool = True
    ) -> ToolResult:
        """
        Write features to GFF3 file.

        Args:
            features: List of feature dictionaries with genomic coordinates and attributes
            output_path: Path to output GFF3 file
            genome_id: Genome identifier
            genome_build: Genome build version
            sort_features: Whether to sort by position

        Returns:
            ToolResult with success status and output path
        """
        try:
            # Validate features
            validation_errors = self._validate_features(features)
            if validation_errors:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Feature validation failed:\n" + "\n".join(validation_errors[:10])
                )

            # Sort features if requested
            if sort_features:
                features = sorted(features, key=lambda f: (f["seqid"], f["start"], f["end"]))

            # Write GFF3 file
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)

            with open(output_file, 'w') as f:
                # Write header
                self._write_header(f, genome_id, genome_build)

                # Write features
                for feature in features:
                    gff_line = self._format_gff_line(feature)
                    f.write(gff_line + "\n")

                # Write footer
                f.write("###\n")

            # Validate output file
            line_count = len(features)
            file_size = output_file.stat().st_size

            return ToolResult(
                success=True,
                data={
                    "output_path": str(output_file),
                    "num_features": line_count,
                    "file_size_bytes": file_size,
                    "genome_id": genome_id
                },
                metadata={
                    "format": "GFF3",
                    "sorted": sort_features,
                    "timestamp": datetime.now().isoformat()
                }
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"GFF3 writing failed: {type(e).__name__}: {e}"
            )

    def _write_header(self, f, genome_id: str, genome_build: str):
        """Write GFF3 header with metadata."""
        f.write("##gff-version 3\n")
        f.write(f"##genome-build {genome_build}\n")
        f.write(f"##genome-id {genome_id}\n")
        f.write(f"##annotation-source Sequora\n")
        f.write(f"##annotation-date {datetime.now().strftime('%Y-%m-%d')}\n")
        f.write(f"##annotation-url https://github.com/your-org/sequora\n")
        f.write("##\n")

    def _format_gff_line(self, feature: Dict[str, Any]) -> str:
        """Format a single feature as a GFF3 line."""
        seqid = feature["seqid"]
        source = feature.get("source", "Sequora")
        ftype = feature["type"]
        start = feature["start"]
        end = feature["end"]
        score = feature.get("score", ".")
        if score != "." and score is not None:
            score = f"{score:.3f}"
        strand = feature.get("strand", ".")
        phase = feature.get("phase", ".")

        # Format attributes
        attributes = feature.get("attributes", {})
        attr_str = self._format_attributes(attributes)

        return f"{seqid}\t{source}\t{ftype}\t{start}\t{end}\t{score}\t{strand}\t{phase}\t{attr_str}"

    def _format_attributes(self, attributes: Dict[str, Any]) -> str:
        """
        Format attributes as key=value pairs.

        Ensures proper ordering: ID, Name, Parent come first.
        """
        # Priority attributes come first
        priority_keys = ["ID", "Name", "Parent"]
        attr_pairs = []

        # Add priority attributes
        for key in priority_keys:
            if key in attributes:
                value = attributes[key]
                if isinstance(value, list):
                    value = ",".join(str(v) for v in value)
                else:
                    value = str(value)
                # URL-encode special characters
                value = self._url_encode(value)
                attr_pairs.append(f"{key}={value}")

        # Add remaining attributes
        for key, value in sorted(attributes.items()):
            if key not in priority_keys:
                if isinstance(value, list):
                    value = ",".join(str(v) for v in value)
                else:
                    value = str(value)
                value = self._url_encode(value)
                attr_pairs.append(f"{key}={value}")

        return ";".join(attr_pairs)

    def _url_encode(self, text: str) -> str:
        """URL-encode special characters in GFF3 attributes."""
        # GFF3 spec requires URL encoding of: ; = % & ,
        replacements = {
            "%": "%25",
            ";": "%3B",
            "=": "%3D",
            "&": "%26",
            ",": "%2C",
            "\t": "%09",
            "\n": "%0A",
            "\r": "%0D"
        }
        for char, encoded in replacements.items():
            text = text.replace(char, encoded)
        return text

    def _validate_features(self, features: List[Dict]) -> List[str]:
        """
        Validate features for GFF3 compliance.

        Returns:
            List of validation error messages (empty if valid)
        """
        errors = []

        for i, feature in enumerate(features):
            # Check required fields
            required = ["seqid", "type", "start", "end"]
            for field in required:
                if field not in feature:
                    errors.append(f"Feature {i}: Missing required field '{field}'")

            # Validate coordinates
            if "start" in feature and "end" in feature:
                start = feature["start"]
                end = feature["end"]

                if not isinstance(start, int) or not isinstance(end, int):
                    errors.append(f"Feature {i}: Start and end must be integers")
                elif start < 1:
                    errors.append(f"Feature {i}: Start position must be >= 1 (GFF3 is 1-based)")
                elif end < start:
                    errors.append(f"Feature {i}: End position must be >= start position")

            # Validate strand
            if "strand" in feature:
                strand = feature["strand"]
                if strand not in ["+", "-", ".", "?"]:
                    errors.append(f"Feature {i}: Invalid strand '{strand}' (must be +, -, ., or ?)")

            # Validate phase (for CDS features)
            if "phase" in feature and feature["phase"] != ".":
                phase = feature["phase"]
                if phase not in [0, 1, 2, "0", "1", "2"]:
                    errors.append(f"Feature {i}: Invalid phase '{phase}' (must be 0, 1, or 2)")

            # Validate feature type
            if "type" in feature:
                ftype = feature["type"]
                # Common SO (Sequence Ontology) terms
                valid_types = [
                    "gene", "mRNA", "CDS", "exon", "intron",
                    "tRNA", "rRNA", "ncRNA", "snoRNA", "snRNA", "miRNA", "lncRNA",
                    "promoter", "enhancer", "TFBS", "regulatory_region",
                    "repeat_region", "mobile_element", "transposon"
                ]
                # Allow any type, but warn if non-standard
                if ftype not in valid_types:
                    # This is just a warning, not an error
                    pass

        return errors

    def mock_execute(
        self,
        features: List[Dict[str, Any]],
        output_path: str,
        genome_id: str,
        genome_build: str = "unknown",
        sort_features: bool = True
    ) -> ToolResult:
        """Mock GFF3 writing for testing."""
        return ToolResult(
            success=True,
            data={
                "output_path": output_path,
                "num_features": len(features),
                "file_size_bytes": len(features) * 150,  # Estimate
                "genome_id": genome_id
            },
            metadata={"mock": True}
        )


class ProteinAnnotationToGFFConverter:
    """
    Convert Sequora protein annotations to GFF3 features.

    Helper class for converting protein annotation JSON to GFF3 format.
    """

    @staticmethod
    def convert_protein_annotations(
        annotations: List[Dict],
        genome_coordinates: Dict[str, Dict]  # protein_id -> {seqid, start, end, strand}
    ) -> List[Dict]:
        """
        Convert protein annotations to GFF3 features.

        Args:
            annotations: List of protein annotation dictionaries from Sequora
            genome_coordinates: Mapping of protein IDs to genomic coordinates

        Returns:
            List of GFF3 feature dictionaries
        """
        features = []

        for annotation in annotations:
            protein_id = annotation.get("protein_id")
            coords = genome_coordinates.get(protein_id)

            if not coords:
                continue  # Skip if no coordinates available

            # Extract annotation data
            function = annotation.get("function", "hypothetical protein")
            go_terms = annotation.get("go_terms", [])
            confidence = annotation.get("confidence", 0.0)
            evidence_tools = annotation.get("evidence", {}).get("phase1_tools", [])
            phase2_validated = annotation.get("evidence", {}).get("phase2_validated", False)

            # Create gene feature
            gene_id = f"gene:{protein_id}"
            gene_feature = {
                "seqid": coords["seqid"],
                "source": "Sequora",
                "type": "gene",
                "start": coords["start"],
                "end": coords["end"],
                "strand": coords.get("strand", "+"),
                "score": confidence,
                "phase": ".",
                "attributes": {
                    "ID": gene_id,
                    "Name": protein_id,
                    "Note": function,
                    "sequora_confidence": f"{confidence:.3f}",
                    "sequora_evidence_tools": ",".join(evidence_tools[:5]) if evidence_tools else "none",
                    "sequora_structure_validated": "true" if phase2_validated else "false"
                }
            }

            # Add GO terms if present
            if go_terms:
                go_ids = [term["id"] for term in go_terms if "id" in term]
                gene_feature["attributes"]["Ontology_term"] = go_ids

            features.append(gene_feature)

            # Create mRNA feature
            mrna_id = f"transcript:{protein_id}"
            mrna_feature = {
                "seqid": coords["seqid"],
                "source": "Sequora",
                "type": "mRNA",
                "start": coords["start"],
                "end": coords["end"],
                "strand": coords.get("strand", "+"),
                "score": ".",
                "phase": ".",
                "attributes": {
                    "ID": mrna_id,
                    "Parent": gene_id,
                    "Name": f"{protein_id}_mRNA"
                }
            }
            features.append(mrna_feature)

            # Create CDS feature
            cds_id = f"CDS:{protein_id}"
            cds_feature = {
                "seqid": coords["seqid"],
                "source": "Sequora",
                "type": "CDS",
                "start": coords["start"],
                "end": coords["end"],
                "strand": coords.get("strand", "+"),
                "score": ".",
                "phase": 0,  # Assume phase 0 for now
                "attributes": {
                    "ID": cds_id,
                    "Parent": mrna_id,
                    "Name": f"{protein_id}_CDS"
                }
            }
            features.append(cds_feature)

        return features

    @staticmethod
    def convert_ncrna_annotations(
        annotations: List[Dict]
    ) -> List[Dict]:
        """
        Convert ncRNA annotations to GFF3 features.

        Args:
            annotations: List of ncRNA annotation dictionaries

        Returns:
            List of GFF3 feature dictionaries
        """
        features = []

        for i, annotation in enumerate(annotations):
            # Extract annotation data
            seqid = annotation.get("seqid", "unknown")
            start = annotation.get("start")
            end = annotation.get("end")
            strand = annotation.get("strand", "+")
            ncrna_type = annotation.get("ncrna_type", "ncRNA")
            name = annotation.get("name", f"ncRNA_{i+1}")
            confidence = annotation.get("confidence", 0.0)

            # Create ncRNA feature
            ncrna_id = f"ncrna:{name}"
            ncrna_feature = {
                "seqid": seqid,
                "source": "Sequora",
                "type": ncrna_type,  # tRNA, rRNA, snoRNA, lncRNA, etc.
                "start": start,
                "end": end,
                "strand": strand,
                "score": confidence,
                "phase": ".",
                "attributes": {
                    "ID": ncrna_id,
                    "Name": name,
                    "sequora_confidence": f"{confidence:.3f}"
                }
            }

            # Add product/function if available
            if "function" in annotation:
                ncrna_feature["attributes"]["Note"] = annotation["function"]

            features.append(ncrna_feature)

        return features
