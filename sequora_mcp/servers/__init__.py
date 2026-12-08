"""
Sequora MCP Servers

8 domain-organized MCP servers for bioinformatics tools:

1. Sequence Similarity Server (sequence_similarity_server.py)
   - BLAST nucleotide/protein search
   - DNA to protein translation

2. Protein Annotation Server (protein_annotation_server.py)
   - UniProt protein search
   - GO term annotations and search

3. Structural Prediction Server (structural_prediction_server.py)
   - ESMFold structure prediction
   - AlphaFold structure prediction

4. Genomic Context Server (genomic_context_server.py)
   - RefSeq gene annotations
   - EMBL/ENA nucleotide database
   - JASPAR transcription factor binding sites

5. Domain & Motif Server (domain_motif_server.py)
   - InterProScan motif and domain detection

6. Clinical Variants Server (clinical_variants_server.py)
   - ClinVar variant clinical significance

7. Literature & Evidence Server (literature_evidence_server.py)
   - PubMed literature search

8. Taxonomic Classification Server (taxonomic_classification_server.py)
   - Fast BLAST-based species identification
   - BLAST species ID from nucleotide sequences

All servers use FastMCP with stdio transport and integrate with Claude Agent SDK.
"""

__all__ = [
    "sequence_similarity_server",
    "protein_annotation_server",
    "structural_prediction_server",
    "genomic_context_server",
    "domain_motif_server",
    "clinical_variants_server",
    "literature_evidence_server",
    "taxonomic_classification_server",
]
