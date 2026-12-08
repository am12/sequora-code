"""
Bioinformatics Tools for Sequora MCP Servers

The tool implementations behind Sequora's six MCP servers (sequora_mcp/servers).
"""

# Base classes
from .base import BioinformaticsTool, ToolResult, ToolRegistry

# DNA/Genomic Tools (Server 1: dna-genomic)
from .blast_tools import BlastNucleotideTool
from .mmseqs_tools import MMseqsNucleotideTool
from .refseq_tools import QueryRefSeqTool
# from .jaspar_tools import ScanJasparTool  # FIXME: jaspar_tools.py not found
from .clinvar_tools import QueryClinVarTool
from .ensembl_tools import EnsemblGeneTool
from .ensembl_regulatory_tools import EnsemblRegulatoryTool
from .tflink_tools import TFLinkTool
from .species_identification_tools import FastSpeciesIdentificationTool

# Conditional import for ScanJasparTool (may not be available)
try:
    from .jaspar_tools import ScanJasparTool
except ImportError:
    ScanJasparTool = None

# RNA/Transcriptomic Tools (Server 2: rna-transcriptomic)
# Note: geo_tools, rnacentral_tools, gtex_tools removed as they are not currently available

# Protein Tools (Server 3: protein)
from .blast_tools import BlastProteinTool
from .mmseqs_tools import MMseqsProteinTool
from .database_tools import SearchUniProtTool
from .translation_tools import TranslateDnaToProteinTool
from .go_search_tools import SearchGoAnnotationsTool
try:
    from .interpro_tools import InterProDomainTool
except ImportError:
    InterProDomainTool = None
from .motif_tools import ScanMotifsTool
try:
    from .protein_atlas_tools import ProteinAtlasTool
except ImportError:
    ProteinAtlasTool = None
try:
    from .pdb_tools import PDBTool
except ImportError:
    PDBTool = None
# Defer structure_prediction_tools import to avoid circular dependency with HybridExecutionTool
# from .structure_prediction_tools import (
#     AlphaFoldTool, AlphaFold3Tool, ESMFoldTool
# )
# Predictive tools (may have additional dependencies like numpy)
try:
    from .alphafold3_tools import AlphaFold3Tool as AF3DirectTool
    AlphaFold3Tool = AF3DirectTool  # Alias for backward compatibility
except ImportError:
    AlphaFold3Tool = None

try:
    from .alphagenome_tools import AlphaGenomeTool
except ImportError:
    AlphaGenomeTool = None

try:
    from .alphamissense_tools import AlphaMissenseTool
except ImportError:
    AlphaMissenseTool = None

try:
    from .borzoi_tools import BorzoiTool
except ImportError:
    BorzoiTool = None

# Pathway/Systems Tools (Server 4: pathway-systems)
try:
    from .go_database_tools import SearchGoTermsTool
except ImportError:
    SearchGoTermsTool = None

try:
    from .go_propagation import propagate_go_terms
except ImportError:
    propagate_go_terms = None

from .kegg_tools import KEGGPathwayTool
from .string_tools import StringInteractionTool
from .omim_tools import OMIMDiseaseTool

try:
    from .reactome_tools import ReactomePathwayTool
except ImportError:
    ReactomePathwayTool = None

try:
    from .orthodb_tools import OrthoDBTool
except ImportError:
    OrthoDBTool = None

try:
    from .disgenet_tools import DisGeNETTool
except ImportError:
    DisGeNETTool = None

from .biogrid_tools import BioGRIDTool

try:
    from .opentargets_tools import OpenTargetsTool
except ImportError:
    OpenTargetsTool = None

try:
    from .pharmgkb_tools import PharmGKBTool
except ImportError:
    PharmGKBTool = None

# Literature/Auxiliary Tools (Server 5: literature-auxiliary)
from .literature_tools import SearchPubMedTool
from .pmc_tools import PMCSearchTool

try:
    from .biorxiv_tools import BioRxivSearchTool
except ImportError:
    BioRxivSearchTool = None

# Visualization tools (require matplotlib/seaborn)
try:
    from .visualization_tools import (
        ExpressionHeatmapTool,
        SequenceLogoTool,
        GOEnrichmentPlotTool,
        PhylogeneticTreeTool,
        GenericPlotTool
    )
except (ImportError, AttributeError):
    ExpressionHeatmapTool = None
    SequenceLogoTool = None
    GOEnrichmentPlotTool = None
    PhylogeneticTreeTool = None
    GenericPlotTool = None

from .report_tools import ReportWriterTool

# Utility Tools
from .gff_writer import GFFWriterTool, ProteinAnnotationToGFFConverter

# MOCK TOOLS REMOVED - All tools use real API calls only
# Sequora uses only real bioinformatics data for scientific integrity

__all__ = [
    # Base classes
    "BioinformaticsTool",
    "ToolResult",
    "ToolRegistry",

    # DNA/Genomic (8-9 tools)
    "BlastNucleotideTool",
    "MMseqsNucleotideTool",
    "QueryRefSeqTool",
    # "ScanJasparTool",  # Conditionally available
    "QueryClinVarTool",
    "FastSpeciesIdentificationTool",
    "EnsemblGeneTool",
    "EnsemblRegulatoryTool",
    "TFLinkTool",

    # RNA/Transcriptomic (0 tools - modules not available)

    # Protein (12 tools - AlphaFoldTool and ESMFoldTool temporarily disabled due to circular import)
    "BlastProteinTool",
    "MMseqsProteinTool",
    "SearchUniProtTool",
    "TranslateDnaToProteinTool",
    "SearchGoAnnotationsTool",
    "InterProDomainTool",
    "ScanMotifsTool",
    "ProteinAtlasTool",
    "PDBTool",
    # "AlphaFoldTool",  # Disabled: circular import with HybridExecutionTool
    "AlphaFold3Tool",
    "AF3DirectTool",
    # "ESMFoldTool",  # Disabled: circular import with HybridExecutionTool
    "AlphaGenomeTool",
    "AlphaMissenseTool",
    "BorzoiTool",

    # Pathway/Systems (10 tools)
    "SearchGoTermsTool",
    "propagate_go_terms",
    "KEGGPathwayTool",
    "StringInteractionTool",
    "OMIMDiseaseTool",
    "ReactomePathwayTool",
    "OrthoDBTool",
    "DisGeNETTool",
    "BioGRIDTool",
    "OpenTargetsTool",
    "PharmGKBTool",

    # Literature/Auxiliary (9 tools)
    "SearchPubMedTool",
    "PMCSearchTool",
    "BioRxivSearchTool",
    "ExpressionHeatmapTool",
    "SequenceLogoTool",
    "GOEnrichmentPlotTool",
    "PhylogeneticTreeTool",
    "GenericPlotTool",
    "ReportWriterTool",

    # Utilities
    "GFFWriterTool",
    "ProteinAnnotationToGFFConverter",
]

# Note: Mock tools have been permanently removed (2026-02-05)
# Sequora uses only real bioinformatics APIs to ensure scientific integrity
