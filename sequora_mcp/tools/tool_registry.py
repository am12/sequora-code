"""
Sequora Tool Registry - Central Atlas for All Bioinformatics Tools

This module provides:
1. Standardized parameter names across all tools
2. Automatic parameter mapping between MCP interface and tool implementation
3. Server-to-tool mapping for easy configuration
4. Type validation and documentation

ADDING NEW TOOLS:
1. Create tool class in sequora_mcp/tools/{domain}_tools.py inheriting BioinformaticsTool
2. Add entry to TOOL_REGISTRY below with standardized parameter names
3. Tool is automatically available in the appropriate MCP server

PARAMETER NAMING CONVENTIONS:
- Use snake_case for all parameters
- Standardized names (use these in MCP interfaces):
  - sequence: str - DNA/RNA/protein sequence
  - query: str - Search query string
  - gene_id, gene_name: str - Gene identifiers
  - protein_id, protein_name: str - Protein identifiers
  - organism: str - Species/organism filter
  - database: str - Target database
  - max_results: int - Maximum results to return
  - max_hits: int - Maximum hits (for BLAST/MMseqs)
  - evalue: float - E-value threshold (MCP-facing name)
  - confidence: float - Confidence threshold
  - reviewed_only: bool - Swiss-Prot only flag
  - include_*: bool - Inclusion flags (include_go, include_orthologs, etc.)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Type, Callable
from enum import Enum


class Server(Enum):
    """MCP Server assignments for tools."""
    DNA_GENOMIC = "dna-genomic"
    RNA_TRANSCRIPTOMIC = "rna-transcriptomic"
    PROTEIN = "protein"
    PATHWAY_SYSTEMS = "pathway-systems"
    LITERATURE_AUXILIARY = "literature-auxiliary"


@dataclass
class ToolParameter:
    """Definition of a tool parameter with standardization info."""
    name: str                           # Standardized parameter name (MCP-facing)
    param_type: type                    # Python type
    description: str                    # Human-readable description
    default: Any = None                 # Default value (None = required)
    required: bool = False              # Is this parameter required?
    tool_name: Optional[str] = None     # Internal tool param name (if different from 'name')

    @property
    def internal_name(self) -> str:
        """Get the internal tool parameter name."""
        return self.tool_name if self.tool_name else self.name


@dataclass
class ToolDefinition:
    """Complete definition of a bioinformatics tool."""
    name: str                           # MCP tool name (snake_case)
    class_name: str                     # Python class name
    module: str                         # Module path
    server: Server                      # Which MCP server hosts this tool
    description: str                    # Tool description
    parameters: List[ToolParameter]     # Parameter definitions
    requires_api_key: Optional[str] = None  # Name of required API key env var
    requires_setup: Optional[str] = None    # Description of required setup

    def get_param_mapping(self) -> Dict[str, str]:
        """Get mapping from MCP param names to internal tool param names."""
        return {p.name: p.internal_name for p in self.parameters if p.tool_name}

    def get_required_params(self) -> List[str]:
        """Get list of required parameter names."""
        return [p.name for p in self.parameters if p.required]


# =============================================================================
# STANDARDIZED PARAMETER DEFINITIONS
# =============================================================================

# Common parameters used across multiple tools
PARAM_SEQUENCE = ToolParameter(
    name="sequence",
    param_type=str,
    description="DNA, RNA, or protein sequence",
    required=True,
)

PARAM_QUERY = ToolParameter(
    name="query",
    param_type=str,
    description="Search query string",
    required=True,
)

PARAM_GENE_ID = ToolParameter(
    name="gene_id",
    param_type=str,
    description="Gene identifier (Ensembl ID, symbol, etc.)",
    required=True,
)

PARAM_PROTEIN_ID = ToolParameter(
    name="protein_id",
    param_type=str,
    description="Protein identifier (UniProt accession, etc.)",
    required=True,
)

PARAM_ORGANISM = ToolParameter(
    name="organism",
    param_type=str,
    description="Organism/species filter (e.g., 'Homo sapiens', '9606')",
    default=None,
)

PARAM_DATABASE = ToolParameter(
    name="database",
    param_type=str,
    description="Target database to search",
    default="nr",
)

PARAM_MAX_RESULTS = ToolParameter(
    name="max_results",
    param_type=int,
    description="Maximum number of results to return",
    default=10,
)

PARAM_MAX_HITS = ToolParameter(
    name="max_hits",
    param_type=int,
    description="Maximum number of hits to return",
    default=10,
)

# E-value: MCP uses 'evalue', tools use 'evalue_threshold'
PARAM_EVALUE = ToolParameter(
    name="evalue",
    param_type=float,
    description="E-value threshold for significance",
    default=10.0,
    tool_name="evalue_threshold",  # Maps to internal tool parameter
)

PARAM_CONFIDENCE = ToolParameter(
    name="confidence",
    param_type=float,
    description="Confidence score threshold",
    default=0.7,
)

# Reviewed only: standardized to 'reviewed_only'
PARAM_REVIEWED_ONLY = ToolParameter(
    name="reviewed_only",
    param_type=bool,
    description="Only return reviewed (Swiss-Prot) entries",
    default=False,
)

PARAM_SORT_BY = ToolParameter(
    name="sort_by",
    param_type=str,
    description="Sort order for results",
    default="relevance",
    tool_name="sort",  # Maps to internal tool parameter
)


# =============================================================================
# TOOL REGISTRY - The Central Atlas
# =============================================================================

TOOL_REGISTRY: Dict[str, ToolDefinition] = {

    # =========================================================================
    # DNA/GENOMIC TOOLS
    # =========================================================================

    "mmseqs_nucleotide": ToolDefinition(
        name="mmseqs_nucleotide",
        class_name="MMseqsNucleotideTool",
        module="sequora_mcp.tools.mmseqs_tools",
        server=Server.DNA_GENOMIC,
        description="FAST nucleotide search via translation (PRIMARY - 100x faster than BLAST)",
        parameters=[
            PARAM_SEQUENCE,
            PARAM_EVALUE,
            PARAM_MAX_HITS,
        ],
        requires_setup="MMseqs2 binary and Swiss-Prot database in mmseqs_databases/",
    ),

    "blast_nucleotide": ToolDefinition(
        name="blast_nucleotide",
        class_name="BlastNucleotideTool",
        module="sequora_mcp.tools.blast_tools",
        server=Server.DNA_GENOMIC,
        description="BLAST nucleotide search (SECONDARY - use when MMseqs insufficient)",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("database", str, "BLAST database (nt, refseq_genomic)", default="nt"),
            PARAM_EVALUE,
            PARAM_MAX_HITS,
        ],
    ),

    "query_refseq": ToolDefinition(
        name="query_refseq",
        class_name="QueryRefSeqTool",
        module="sequora_mcp.tools.refseq_tools",
        server=Server.DNA_GENOMIC,
        description="Query NCBI RefSeq for gene annotations",
        parameters=[
            ToolParameter("accession", str, "RefSeq accession or gene name", required=True),
            ToolParameter("include_sequence", bool, "Include nucleotide sequence", default=False),
        ],
    ),

    "query_embl": ToolDefinition(
        name="query_embl",
        class_name="QueryEmblTool",
        module="sequora_mcp.tools.embl_tools",
        server=Server.DNA_GENOMIC,
        description="Query EMBL/ENA for genomic sequences and annotations",
        parameters=[
            ToolParameter("accession", str, "EMBL accession", required=True),
            ToolParameter("include_sequence", bool, "Include sequence", default=True),
        ],
    ),

    "scan_jaspar": ToolDefinition(
        name="scan_jaspar",
        class_name="ScanJasparTool",
        module="sequora_mcp.tools.jaspar_tools",
        server=Server.DNA_GENOMIC,
        description="Scan DNA for transcription factor binding sites using JASPAR",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("threshold", float, "Score threshold (0-1)", default=0.8),
            ToolParameter("matrix_ids", str, "Comma-separated JASPAR matrix IDs", default=None),
        ],
    ),

    "query_clinvar": ToolDefinition(
        name="query_clinvar",
        class_name="QueryClinVarTool",
        module="sequora_mcp.tools.clinvar_tools",
        server=Server.DNA_GENOMIC,
        description="Query ClinVar for clinical variant annotations",
        parameters=[
            ToolParameter("variant", str, "Variant identifier (rs#, HGVS, gene:pos)", required=True),
            ToolParameter("gene", str, "Gene symbol for filtering", default=None),
            PARAM_MAX_RESULTS,
        ],
    ),

    "identify_species": ToolDefinition(
        name="identify_species",
        class_name="FastSpeciesIdentificationTool",
        module="sequora_mcp.tools.species_identification_tools",
        server=Server.DNA_GENOMIC,
        description="Identify species from DNA sequence using BLAST",
        parameters=[
            PARAM_SEQUENCE,
            PARAM_MAX_HITS,
        ],
    ),

    "query_ensembl_gene": ToolDefinition(
        name="query_ensembl_gene",
        class_name="EnsemblGeneTool",
        module="sequora_mcp.tools.ensembl_tools",
        server=Server.DNA_GENOMIC,
        description="Query Ensembl for gene metadata and transcripts",
        parameters=[
            PARAM_GENE_ID,
            ToolParameter("species", str, "Species name", default="human"),
            ToolParameter("include_transcripts", bool, "Include transcript info", default=True),
        ],
    ),

    "query_ensembl_regulatory": ToolDefinition(
        name="query_ensembl_regulatory",
        class_name="EnsemblRegulatoryTool",
        module="sequora_mcp.tools.ensembl_regulatory_tools",
        server=Server.DNA_GENOMIC,
        description="Query Ensembl for regulatory features (enhancers, promoters)",
        parameters=[
            ToolParameter("region", str, "Genomic region (chr:start-end)", required=True),
            ToolParameter("species", str, "Species name", default="human"),
            ToolParameter("feature_type", str, "Regulatory feature type", default=None),
        ],
    ),

    "query_tflink_regulation": ToolDefinition(
        name="query_tflink_regulation",
        class_name="TFLinkTool",
        module="sequora_mcp.tools.tflink_tools",
        server=Server.DNA_GENOMIC,
        description="Query TFLink for TF-target gene regulatory relationships",
        parameters=[
            ToolParameter("gene", str, "Gene symbol", required=True),
            ToolParameter("species", str, "Species name", default="Homo sapiens"),
            PARAM_MAX_RESULTS,
        ],
    ),

    "predict_genomic_tracks": ToolDefinition(
        name="predict_genomic_tracks",
        class_name="AlphaGenomeTool",
        module="sequora_mcp.tools.alphagenome_tools",
        server=Server.DNA_GENOMIC,
        description="Predict genomic tracks using AlphaGenome (promoters, enhancers, etc.)",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("tracks", str, "Comma-separated track types", default="all"),
            ToolParameter("genome_build", str, "Reference genome build", default="GRCh38"),
        ],
        requires_setup="AlphaGenome model weights",
    ),

    # =========================================================================
    # RNA/TRANSCRIPTOMIC TOOLS
    # =========================================================================

    "query_rnacentral": ToolDefinition(
        name="query_rnacentral",
        class_name="RNACentralTool",
        module="sequora_mcp.tools.rnacentral_tools",
        server=Server.RNA_TRANSCRIPTOMIC,
        description="Query RNAcentral for non-coding RNA annotations",
        parameters=[
            PARAM_QUERY,
            ToolParameter("rna_type", str, "RNA type filter (miRNA, lncRNA, etc.)", default=None),
            PARAM_MAX_RESULTS,
        ],
    ),

    "query_gtex_expression": ToolDefinition(
        name="query_gtex_expression",
        class_name="GTExExpressionTool",
        module="sequora_mcp.tools.gtex_tools",
        server=Server.RNA_TRANSCRIPTOMIC,
        description="Query GTEx for tissue-specific gene expression",
        parameters=[
            ToolParameter("gene", str, "Gene symbol or Ensembl ID", required=True),
            ToolParameter("tissues", str, "Comma-separated tissue names", default=None),
            ToolParameter("top_tissues", int, "Number of top tissues to return", default=10),
        ],
    ),

    "predict_rnaseq_coverage": ToolDefinition(
        name="predict_rnaseq_coverage",
        class_name="BorzoiTool",
        module="sequora_mcp.tools.borzoi_tools",
        server=Server.RNA_TRANSCRIPTOMIC,
        description="Predict RNA-seq coverage from DNA sequence using Borzoi",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("cell_type", str, "Cell type for prediction", default=None),
            ToolParameter("use_gpu", bool, "Use GPU acceleration", default=False),
        ],
        requires_setup="Borzoi model weights",
    ),

    # =========================================================================
    # PROTEIN TOOLS
    # =========================================================================

    "mmseqs_protein": ToolDefinition(
        name="mmseqs_protein",
        class_name="MMseqsProteinTool",
        module="sequora_mcp.tools.mmseqs_tools",
        server=Server.PROTEIN,
        description="FAST protein search using MMseqs2 (PRIMARY - 100x faster than BLAST)",
        parameters=[
            PARAM_SEQUENCE,
            PARAM_EVALUE,
            PARAM_MAX_HITS,
        ],
        requires_setup="MMseqs2 binary and Swiss-Prot database in mmseqs_databases/",
    ),

    "blast_protein": ToolDefinition(
        name="blast_protein",
        class_name="BlastProteinTool",
        module="sequora_mcp.tools.blast_tools",
        server=Server.PROTEIN,
        description="BLAST protein search (SECONDARY - use when MMseqs insufficient)",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("database", str, "BLAST database (nr, swissprot, pdb)", default="nr"),
            PARAM_EVALUE,
            PARAM_MAX_HITS,
        ],
    ),

    "search_uniprot": ToolDefinition(
        name="search_uniprot",
        class_name="SearchUniProtTool",
        module="sequora_mcp.tools.database_tools",
        server=Server.PROTEIN,
        description="Search UniProt for protein information",
        parameters=[
            PARAM_QUERY,
            PARAM_ORGANISM,
            PARAM_REVIEWED_ONLY,
            PARAM_MAX_RESULTS,
        ],
    ),

    "translate_dna_to_protein": ToolDefinition(
        name="translate_dna_to_protein",
        class_name="TranslateDnaToProteinTool",
        module="sequora_mcp.tools.translation_tools",
        server=Server.PROTEIN,
        description="Translate DNA sequence to protein in all reading frames",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("reading_frame", str, "Reading frame (1,2,3,all,-1,-2,-3)", default="all"),
            ToolParameter("genetic_code", int, "NCBI genetic code table", default=1),
            ToolParameter("min_length", int, "Minimum ORF length", default=30,
                         tool_name="min_protein_length"),
        ],
    ),

    "search_go_annotations": ToolDefinition(
        name="search_go_annotations",
        class_name="SearchGoAnnotationsTool",
        module="sequora_mcp.tools.go_search_tools",
        server=Server.PROTEIN,
        description="Search GO annotations for a protein (with ancestor propagation)",
        parameters=[
            ToolParameter("protein_name", str, "Protein name or gene symbol (e.g., 'TP53', 'P53_HUMAN')", required=True),
            PARAM_ORGANISM,
            ToolParameter("uniprot_id", str, "Specific UniProt accession (e.g., 'P04637')", default=None),
        ],
    ),

    "search_interpro_domains": ToolDefinition(
        name="search_interpro_domains",
        class_name="InterProDomainTool",
        module="sequora_mcp.tools.interpro_tools",
        server=Server.PROTEIN,
        description="Search InterPro for protein domain annotations",
        parameters=[
            ToolParameter("protein_id", str, "UniProt accession", required=True),
            ToolParameter("include_go", bool, "Include GO term mappings", default=True),
        ],
    ),

    "scan_motifs": ToolDefinition(
        name="scan_motifs",
        class_name="ScanMotifsTool",
        module="sequora_mcp.tools.motif_tools",
        server=Server.PROTEIN,
        description="Scan protein sequence for domains and motifs",
        parameters=[
            PARAM_SEQUENCE,
            # Note: Additional params like databases, evalue not yet implemented in tool
        ],
    ),

    "esmfold_structure": ToolDefinition(
        name="esmfold_structure",
        class_name="ESMFoldTool",
        module="sequora_mcp.tools.structure_prediction_tools",
        server=Server.PROTEIN,
        description="Predict protein structure using ESMFold",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("chain_id", str, "Chain identifier", default="A"),
            ToolParameter("return_pdb", bool, "Return PDB format", default=True),
        ],
    ),

    "alphafold_structure": ToolDefinition(
        name="alphafold_structure",
        class_name="AlphaFoldTool",
        module="sequora_mcp.tools.structure_prediction_tools",
        server=Server.PROTEIN,
        description="Retrieve AlphaFold predicted structure from EMBL-EBI database",
        parameters=[
            ToolParameter("uniprot_id", str, "UniProt accession", required=True),
            ToolParameter("sequence", str, "Protein sequence (optional, for matching)", default=None),
        ],
    ),

    "alphafold3_structure": ToolDefinition(
        name="alphafold3_structure",
        class_name="AlphaFold3Tool",
        module="sequora_mcp.tools.alphafold3_tools",
        server=Server.PROTEIN,
        description="Predict multi-modal biomolecular structures using AlphaFold 3 (protein-DNA/RNA/ligand complexes)",
        parameters=[
            ToolParameter("name", str, "Structure name/identifier", required=True),
            ToolParameter("sequences", list, "List of sequence entities (protein/dna/rna/ligand)", required=True),
            ToolParameter("bonded_atom_pairs", list, "Optional covalent bonds between entities", default=None),
            ToolParameter("user_ccd", str, "Optional custom ligand CCD definition", default=None),
        ],
        requires_setup="AlphaFold 3 model weights (require authorization from Google DeepMind)",
    ),

    "predict_missense_pathogenicity": ToolDefinition(
        name="predict_missense_pathogenicity",
        class_name="AlphaMissenseTool",
        module="sequora_mcp.tools.alphamissense_tools",
        server=Server.PROTEIN,
        description="Predict pathogenicity of missense variants using AlphaMissense (71M pre-computed predictions)",
        parameters=[
            ToolParameter("variant", str, "Variant in HGVS notation (e.g., 'NM_000546.5:c.215C>G')", default=None),
            ToolParameter("protein_id", str, "Protein identifier (UniProt or Ensembl)", default=None),
            ToolParameter("position", int, "Amino acid position (1-indexed)", default=None),
            ToolParameter("reference_aa", str, "Reference amino acid (single-letter)", default=None),
            ToolParameter("alternate_aa", str, "Alternate amino acid (single-letter)", default=None),
            ToolParameter("genome_build", str, "Reference genome build", default="GRCh38"),
        ],
    ),

    "annotate_variant_vep": ToolDefinition(
        name="annotate_variant_vep",
        class_name="EnsemblVEPTool",
        module="sequora_mcp.tools.ensembl_vep_tools",
        server=Server.DNA_GENOMIC,
        description="Comprehensive variant annotation using Ensembl VEP (SIFT, PolyPhen, AlphaMissense, ClinVar, gnomAD)",
        parameters=[
            ToolParameter("variant", str, "Variant (chr:pos:ref:alt, HGVS, or rsID)", required=True),
            ToolParameter("genome_build", str, "Reference genome build (GRCh38/GRCh37)", default="GRCh38"),
            ToolParameter("include_consequences", bool, "Include transcript consequences", default=True),
            ToolParameter("include_predictions", bool, "Include SIFT/PolyPhen/AlphaMissense", default=True),
            ToolParameter("include_frequencies", bool, "Include population frequencies", default=True),
            ToolParameter("include_clinvar", bool, "Include ClinVar annotations", default=True),
            ToolParameter("canonical_only", bool, "Only canonical transcripts", default=False),
        ],
    ),

    "predict_splice_effects": ToolDefinition(
        name="predict_splice_effects",
        class_name="OpenSpliceAITool",
        module="sequora_mcp.tools.openspliceai_tools",
        server=Server.DNA_GENOMIC,
        description="Predict splice variant effects using OpenSpliceAI (acceptor/donor gain/loss delta scores)",
        parameters=[
            ToolParameter("variant", str, "Variant (chr:pos:ref:alt format)", required=True),
            ToolParameter("genome_build", str, "Reference genome build", default="GRCh38"),
            ToolParameter("sequence_context", str, "Optional DNA context for de novo prediction", default=None),
            ToolParameter("distance_threshold", int, "Max distance to report splice sites", default=50),
        ],
    ),

    "query_pdb_structures": ToolDefinition(
        name="query_pdb_structures",
        class_name="PDBTool",
        module="sequora_mcp.tools.pdb_tools",
        server=Server.PROTEIN,
        description="Query PDB for experimental protein structures",
        parameters=[
            PARAM_QUERY,
            ToolParameter("resolution_max", float, "Maximum resolution", default=3.0),
            PARAM_MAX_RESULTS,
        ],
    ),

    # =========================================================================
    # PATHWAY/SYSTEMS TOOLS
    # =========================================================================

    "search_go_terms": ToolDefinition(
        name="search_go_terms",
        class_name="SearchGoTermsTool",
        module="sequora_mcp.tools.go_database_tools",
        server=Server.PATHWAY_SYSTEMS,
        description="Search for GO terms by keyword",
        parameters=[
            PARAM_QUERY,
            ToolParameter("aspect", str, "GO aspect (P, F, C, all)", default="all"),
            PARAM_MAX_RESULTS,
        ],
    ),

    "lookup_go_term": ToolDefinition(
        name="lookup_go_term",
        class_name="LookupGoTermTool",
        module="sequora_mcp.tools.database_tools",
        server=Server.PATHWAY_SYSTEMS,
        description="Look up information about a specific GO term",
        parameters=[
            ToolParameter("go_id", str, "GO term ID (e.g., GO:0008150)", required=True),
        ],
    ),

    "query_kegg_pathway": ToolDefinition(
        name="query_kegg_pathway",
        class_name="KEGGPathwayTool",
        module="sequora_mcp.tools.kegg_tools",
        server=Server.PATHWAY_SYSTEMS,
        description="Query KEGG for metabolic and signaling pathways",
        parameters=[
            PARAM_QUERY,
            PARAM_ORGANISM,
            PARAM_MAX_RESULTS,
        ],
    ),

    "query_reactome_pathway": ToolDefinition(
        name="query_reactome_pathway",
        class_name="ReactomePathwayTool",
        module="sequora_mcp.tools.reactome_tools",
        server=Server.PATHWAY_SYSTEMS,
        description="Query Reactome for biological pathways",
        parameters=[
            PARAM_QUERY,
            ToolParameter("species", str, "Species name", default="Homo sapiens"),
            PARAM_MAX_RESULTS,
        ],
    ),

    "query_string_interactions": ToolDefinition(
        name="query_string_interactions",
        class_name="StringInteractionTool",
        module="sequora_mcp.tools.string_tools",
        server=Server.PATHWAY_SYSTEMS,
        description="Query STRING for protein-protein interactions",
        parameters=[
            # Corrected 2026-08-25: this entry documented a "proteins" param
            # that has never existed on the live tool (real signature is
            # protein_id/gene_name, either one required, neither is
            # "proteins" or comma-separated) -- found while root-causing a
            # live "Either protein_id or gene_name must be provided" failure
            # whose real cause was a caller using a wrong param name that
            # FastMCP silently drops (see string_tools.py's error message,
            # fixed same day). This entry was never live-wired into any
            # dispatch path (confirmed: nothing imports tool_registry outside
            # experiments/14_tool_audit/), so it didn't cause that bug, but
            # was independently wrong and worth fixing since it directly
            # documents this tool's params.
            ToolParameter("protein_id", str, "UniProt accession, Ensembl ID, gene symbol, or STRING ID", required=False),
            ToolParameter("gene_name", str, "Gene symbol (alternative to protein_id)", required=False),
            ToolParameter("species", int, "NCBI taxonomy ID", default=9606),
            ToolParameter("score_threshold", float, "Minimum interaction score", default=0.4,
                         tool_name="confidence_threshold"),
        ],
    ),

    "query_biogrid_interactions": ToolDefinition(
        name="query_biogrid_interactions",
        class_name="BioGRIDTool",
        module="sequora_mcp.tools.biogrid_tools",
        server=Server.PATHWAY_SYSTEMS,
        description="Query BioGRID for genetic and protein interactions",
        parameters=[
            ToolParameter("gene", str, "Gene symbol", required=True),
            PARAM_ORGANISM,
            PARAM_MAX_RESULTS,
        ],
        requires_api_key="BIOGRID_API_KEY",
    ),

    "query_omim_diseases": ToolDefinition(
        name="query_omim_diseases",
        class_name="OMIMDiseaseTool",
        module="sequora_mcp.tools.omim_tools",
        server=Server.PATHWAY_SYSTEMS,
        description="Query OMIM for Mendelian disease associations",
        parameters=[
            PARAM_QUERY,
            PARAM_MAX_RESULTS,
        ],
        requires_api_key="OMIM_API_KEY",
    ),

    "query_orthodb_orthologs": ToolDefinition(
        name="query_orthodb_orthologs",
        class_name="OrthoDBTool",
        module="sequora_mcp.tools.orthodb_tools",
        server=Server.PATHWAY_SYSTEMS,
        description="Query OrthoDB for orthologous genes across species",
        parameters=[
            ToolParameter("gene", str, "Gene symbol or ID", required=True),
            ToolParameter("level", str, "Taxonomic level for orthologs", default="Vertebrata"),
            PARAM_MAX_RESULTS,
        ],
    ),

    "query_opentargets": ToolDefinition(
        name="query_opentargets",
        class_name="OpenTargetsTool",
        module="sequora_mcp.tools.opentargets_tools",
        server=Server.PATHWAY_SYSTEMS,
        description="Query Open Targets for drug-target associations",
        parameters=[
            ToolParameter("target", str, "Target gene/protein", required=True),
            ToolParameter("disease", str, "Disease filter", default=None),
            PARAM_MAX_RESULTS,
        ],
    ),

    # =========================================================================
    # LITERATURE/AUXILIARY TOOLS
    # =========================================================================

    "search_pubmed": ToolDefinition(
        name="search_pubmed",
        class_name="SearchPubMedTool",
        module="sequora_mcp.tools.literature_tools",
        server=Server.LITERATURE_AUXILIARY,
        description="Search PubMed for scientific literature",
        parameters=[
            PARAM_QUERY,
            PARAM_MAX_RESULTS,
            PARAM_SORT_BY,
        ],
    ),

    "search_pmc": ToolDefinition(
        name="search_pmc",
        class_name="PMCSearchTool",
        module="sequora_mcp.tools.pmc_tools",
        server=Server.LITERATURE_AUXILIARY,
        description="Search PubMed Central for full-text articles",
        parameters=[
            PARAM_QUERY,
            PARAM_MAX_RESULTS,
            ToolParameter("open_access_only", bool, "Only open access articles", default=False),
        ],
    ),

    "search_biorxiv": ToolDefinition(
        name="search_biorxiv",
        class_name="BioRxivSearchTool",
        module="sequora_mcp.tools.biorxiv_tools",
        server=Server.LITERATURE_AUXILIARY,
        description="Search bioRxiv for preprints",
        parameters=[
            PARAM_QUERY,
            PARAM_MAX_RESULTS,
            ToolParameter("date_from", str, "Start date (YYYY-MM-DD)", default=None),
        ],
    ),

    "create_expression_heatmap": ToolDefinition(
        name="create_expression_heatmap",
        class_name="ExpressionHeatmapTool",
        module="sequora_mcp.tools.visualization_tools",
        server=Server.LITERATURE_AUXILIARY,
        description="Create gene expression heatmap visualization",
        parameters=[
            ToolParameter("data", dict, "Expression data matrix", required=True),
            ToolParameter("output_path", str, "Output file path", required=True),
            ToolParameter("title", str, "Plot title", default="Gene Expression Heatmap"),
        ],
    ),

    "create_sequence_logo": ToolDefinition(
        name="create_sequence_logo",
        class_name="SequenceLogoTool",
        module="sequora_mcp.tools.visualization_tools",
        server=Server.LITERATURE_AUXILIARY,
        description="Create sequence logo from aligned sequences",
        parameters=[
            ToolParameter("sequences", list, "List of aligned sequences", required=True),
            ToolParameter("output_path", str, "Output file path", required=True),
        ],
    ),

    "create_go_enrichment_plot": ToolDefinition(
        name="create_go_enrichment_plot",
        class_name="GOEnrichmentPlotTool",
        module="sequora_mcp.tools.visualization_tools",
        server=Server.LITERATURE_AUXILIARY,
        description="Create GO enrichment visualization",
        parameters=[
            ToolParameter("enrichment_results", list, "GO enrichment results", required=True),
            ToolParameter("output_path", str, "Output file path", required=True),
        ],
    ),

    "create_phylogenetic_tree": ToolDefinition(
        name="create_phylogenetic_tree",
        class_name="PhylogeneticTreeTool",
        module="sequora_mcp.tools.visualization_tools",
        server=Server.LITERATURE_AUXILIARY,
        description="Create phylogenetic tree visualization",
        parameters=[
            ToolParameter("tree_data", str, "Newick tree string", required=True),
            ToolParameter("output_path", str, "Output file path", required=True),
        ],
    ),

    "create_plot": ToolDefinition(
        name="create_plot",
        class_name="GenericPlotTool",
        module="sequora_mcp.tools.visualization_tools",
        server=Server.LITERATURE_AUXILIARY,
        description="Create generic seaborn/matplotlib plot",
        parameters=[
            ToolParameter("plot_type", str, "Plot type (scatter, bar, line, etc.)", required=True),
            ToolParameter("data", dict, "Data for plotting", required=True),
            ToolParameter("output_path", str, "Output file path", required=True),
        ],
    ),

    "generate_report": ToolDefinition(
        name="generate_report",
        class_name="ReportWriterTool",
        module="sequora_mcp.tools.report_tools",
        server=Server.LITERATURE_AUXILIARY,
        description="Generate structured analysis report",
        parameters=[
            ToolParameter("report_type", str, "Report type", required=True),
            ToolParameter("content", dict, "Report content", required=True),
            ToolParameter("format", str, "Output format (markdown, html, text)", default="markdown"),
        ],
    ),

    # =========================================================================
    # GENOME ANNOTATION TOOLS (NEW - v3.1)
    # =========================================================================

    "td2_gene_prediction": ToolDefinition(
        name="td2_gene_prediction",
        class_name="TD2Tool",
        module="sequora_mcp.tools.td2_tools",
        server=Server.DNA_GENOMIC,
        description="Deep learning gene prediction using TD2 temporal difference algorithm (cutting-edge, better than Prodigal/Augustus)",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("organism_type", str, "Organism type (prokaryote/eukaryote/auto)", default="auto"),
            ToolParameter("output_format", str, "Output format (gff3/gtf/json)", default="gff3"),
            ToolParameter("min_gene_length", int, "Minimum gene length in nucleotides", default=60),
        ],
    ),

    "prodigal_gene_prediction": ToolDefinition(
        name="prodigal_gene_prediction",
        class_name="ProdigalTool",
        module="sequora_mcp.tools.prodigal_tools",
        server=Server.DNA_GENOMIC,
        description="Bacterial and archaeal gene prediction using Prodigal (fast and accurate for prokaryotes)",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("mode", str, "Prediction mode (single=genome, meta=metagenome)", default="single"),
            ToolParameter("output_format", str, "Output format (gff/gbk/proteins/nucleotides)", default="gff"),
            ToolParameter("translation_table", int, "Genetic code table (11=bacterial, 4=mycoplasma)", default=11),
        ],
    ),

    "augustus_gene_prediction": ToolDefinition(
        name="augustus_gene_prediction",
        class_name="AugustusTool",
        module="sequora_mcp.tools.augustus_tools",
        server=Server.DNA_GENOMIC,
        description="Eukaryotic gene prediction using Augustus HMM-based gene finder",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("species", str, "Species model (human/yeast/arabidopsis/fly/etc)", default="human"),
            ToolParameter("output_format", str, "Output format (gff3/gtf/both)", default="gff3"),
        ],
        requires_setup="Augustus pre-trained models (included in bioconda install)",
    ),

    "busco_analysis": ToolDefinition(
        name="busco_analysis",
        class_name="BUSCOTool",
        module="sequora_mcp.tools.busco_tools",
        server=Server.DNA_GENOMIC,
        description="Genome completeness assessment + gene annotation using BUSCO universal single-copy orthologs",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("lineage", str, "BUSCO lineage (bacteria_odb10/fungi_odb10/metazoa_odb10/auto)", default="auto"),
            ToolParameter("mode", str, "BUSCO mode (genome/proteins/transcriptome)", default="genome"),
            ToolParameter("output_genes", bool, "Output gene annotations from BUSCO genes", default=True),
        ],
        requires_setup="BUSCO lineage datasets (download with 'busco --download <lineage>')",
    ),

    "lifton_liftover": ToolDefinition(
        name="lifton_liftover",
        class_name="LiftOnTool",
        module="sequora_mcp.tools.lifton_tools",
        server=Server.DNA_GENOMIC,
        description="Transfer gene annotations between genome assemblies using Liftoff/LiftOn",
        parameters=[
            ToolParameter("source_gff", str, "Source annotation GFF3 file path", required=True),
            ToolParameter("target_genome", str, "Target genome FASTA file path", required=True),
            ToolParameter("source_genome", str, "Source genome FASTA file path", required=True),
            ToolParameter("sequence_identity", float, "Minimum sequence identity (0-1)", default=0.5),
            ToolParameter("coverage", float, "Minimum coverage (0-1)", default=0.5),
            ToolParameter("output_format", str, "Output format (gff3/gtf)", default="gff3"),
        ],
    ),

    "trnascan_se": ToolDefinition(
        name="trnascan_se",
        class_name="tRNAscanTool",
        module="sequora_mcp.tools.trnascan_tools",
        server=Server.DNA_GENOMIC,
        description="Predict tRNA genes using tRNAscan-SE (high accuracy for all domains of life)",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("organism", str, "Organism type (bacteria/archaea/eukaryote/general)", default="bacteria"),
            ToolParameter("output_format", str, "Output format (default/gff/bed)", default="default"),
        ],
    ),

    "barrnap_rrna": ToolDefinition(
        name="barrnap_rrna",
        class_name="BarrnapTool",
        module="sequora_mcp.tools.barrnap_tools",
        server=Server.DNA_GENOMIC,
        description="Predict ribosomal RNA genes using Barrnap (fast detection for bacteria/archaea/eukaryotes)",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("kingdom", str, "Kingdom (bac=bacteria/arc=archaea/euk=eukaryote/mito=mitochondria)", default="bac"),
            ToolParameter("evalue", float, "E-value threshold for rRNA detection", default=1e-6),
        ],
    ),

    # =========================================================================
    # HIGH-PRIORITY ANNOTATION TOOLS (NEW - 2026-02-27)
    # =========================================================================

    "foldseek_structure_search": ToolDefinition(
        name="foldseek_structure_search",
        class_name="FoldseekTool",
        module="sequora_mcp.tools.foldseek_tools",
        server=Server.PROTEIN,
        description="Ultra-fast structural similarity search (4-5 orders of magnitude faster than DALI). Searches PDB, AlphaFoldDB, etc.",
        parameters=[
            ToolParameter("pdb_content", str, "PDB format structure content", default=None),
            ToolParameter("sequence", str, "Protein sequence (structure will be predicted)", default=None),
            ToolParameter("database", str, "Target database (pdb100, afdb50, afdb-swissprot, afdb-proteome)", default="afdb50"),
            PARAM_MAX_HITS,
            ToolParameter("evalue_threshold", float, "E-value threshold for significance", default=0.001,
                         tool_name="evalue_threshold"),
            ToolParameter("min_tmscore", float, "Minimum TM-score threshold (0-1)", default=0.5),
        ],
    ),

    "predict_signal_peptide": ToolDefinition(
        name="predict_signal_peptide",
        class_name="SignalPTool",
        module="sequora_mcp.tools.signalp_tools",
        server=Server.PROTEIN,
        description="Predict signal peptides using SignalP 6.0 (protein language model-based). Identifies Sec/SPI, Sec/SPII, Tat, and pilin signal peptides.",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("organism", str, "Organism type (eukarya, gram+, gram-, archaea)", default="eukarya"),
            ToolParameter("model", str, "Model version (signalp6, fast)", default="signalp6"),
        ],
    ),

    "predict_transmembrane": ToolDefinition(
        name="predict_transmembrane",
        class_name="TMMHMTool",
        module="sequora_mcp.tools.tmhmm_tools",
        server=Server.PROTEIN,
        description="Predict transmembrane helices using TMHMM 2.0 (HMM-based, 97-98% accuracy). Returns TM helix count, topology, and orientation.",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("output_format", str, "Output format (short, long)", default="short"),
        ],
    ),

    "manipulate_gff": ToolDefinition(
        name="manipulate_gff",
        class_name="AGATTool",
        module="sequora_mcp.tools.agat_tools",
        server=Server.LITERATURE_AUXILIARY,
        description="Manipulate GFF3/GTF files using AGAT toolkit. Operations: validate, convert, extract_sequences, filter, statistics.",
        parameters=[
            ToolParameter("operation", str, "Operation (validate, convert, extract_sequences, filter, statistics, merge)", required=True),
            ToolParameter("gff_content", str, "GFF3/GTF file content", required=True),
            ToolParameter("fasta_content", str, "FASTA genome sequence (for extract_sequences)", default=None),
            ToolParameter("output_format", str, "Output format for convert (gff3, gtf)", default="gff3"),
            ToolParameter("feature_type", str, "Feature type to extract (gene, CDS, exon)", default="gene"),
            ToolParameter("attribute_filter", str, "Attribute filter for filtering (e.g., 'gene_biotype=protein_coding')", default=None),
        ],
    ),

    "hmmer_domain_search": ToolDefinition(
        name="hmmer_domain_search",
        class_name="HMMERTool",
        module="sequora_mcp.tools.hmmer_tools",
        server=Server.PROTEIN,
        description="Search for protein domains using HMMER profile HMMs against Pfam-A database (27,481 families). Core engine for domain detection.",
        parameters=[
            PARAM_SEQUENCE,
            ToolParameter("database", str, "Target database (pfam, gene3d, tigrfams, custom)", default="pfam"),
            ToolParameter("evalue_threshold", float, "E-value threshold for significance", default=0.01,
                         tool_name="evalue_threshold"),
            PARAM_MAX_HITS,
            ToolParameter("include_alignment", bool, "Include alignment details", default=False),
        ],
    ),
}


# =============================================================================
# REGISTRY HELPER FUNCTIONS
# =============================================================================

def get_tool(name: str) -> Optional[ToolDefinition]:
    """Get tool definition by name."""
    return TOOL_REGISTRY.get(name)


def get_tools_for_server(server: Server) -> List[ToolDefinition]:
    """Get all tools assigned to a specific server."""
    return [tool for tool in TOOL_REGISTRY.values() if tool.server == server]


def get_all_tools() -> List[ToolDefinition]:
    """Get all registered tools."""
    return list(TOOL_REGISTRY.values())


def get_param_mapping(tool_name: str) -> Dict[str, str]:
    """Get parameter name mapping for a tool (MCP name -> internal name)."""
    tool = get_tool(tool_name)
    if tool:
        return tool.get_param_mapping()
    return {}


def map_params(tool_name: str, **mcp_params) -> Dict[str, Any]:
    """
    Map MCP parameters to internal tool parameters.

    Args:
        tool_name: Name of the tool
        **mcp_params: Parameters as passed from MCP interface

    Returns:
        Dict with parameters renamed to internal tool names
    """
    mapping = get_param_mapping(tool_name)
    result = {}
    for key, value in mcp_params.items():
        internal_key = mapping.get(key, key)  # Use mapping or keep original
        result[internal_key] = value
    return result


def validate_tool_params(tool_name: str, **params) -> List[str]:
    """
    Validate parameters against tool definition.

    Returns list of validation errors (empty if valid).
    """
    errors = []
    tool = get_tool(tool_name)
    if not tool:
        return [f"Unknown tool: {tool_name}"]

    # Check required parameters
    required = tool.get_required_params()
    for req in required:
        if req not in params:
            errors.append(f"Missing required parameter: {req}")

    return errors


def get_tools_requiring_api_key(key_name: str) -> List[str]:
    """Get tools that require a specific API key."""
    return [
        tool.name for tool in TOOL_REGISTRY.values()
        if tool.requires_api_key == key_name
    ]


def get_tools_requiring_setup() -> List[ToolDefinition]:
    """Get tools that require special setup."""
    return [tool for tool in TOOL_REGISTRY.values() if tool.requires_setup]


# =============================================================================
# SERVER CONFIGURATION EXPORT
# =============================================================================

def get_server_tool_config() -> Dict[str, List[str]]:
    """
    Get mapping of server names to tool names.
    Use this to configure MCP servers dynamically.
    """
    config = {}
    for server in Server:
        tools = get_tools_for_server(server)
        config[server.value] = [t.name for t in tools]
    return config


# Export server config for easy access
SERVER_TOOLS = get_server_tool_config()
