"""
Pathways & Disease MCP Server

Combines protein-protein interactions, pathway context, disease associations,
and clinical/pharmacogenomic tools (formerly pathways-interactions and disease-clinical):

- query_string_interactions: STRING protein-protein interactions
- query_biogrid_interactions: BioGRID PPI (requires API key)
- query_omim_diseases: OMIM genetic disease database (requires API key)
- query_opentargets: Open Targets drug-target database
- gene_set_enrichment: GO:BP over-representation for a gene list (MSigDB C5, release selectable)

Execution: api_only
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from mcp.server.fastmcp import FastMCP
from typing import Optional, List
from sequora_mcp import __version__

# Import tool implementations
from sequora_mcp.tools.string_tools import StringInteractionTool
from sequora_mcp.tools.biogrid_tools import BioGRIDTool
from sequora_mcp.tools.omim_tools import OMIMDiseaseTool
from sequora_mcp.tools.gene_set_enrichment_tools import GeneSetEnrichmentTool

try:
    from sequora_mcp.tools.opentargets_tools import OpenTargetsTool
except ImportError:
    OpenTargetsTool = None

# Initialize FastMCP server
mcp = FastMCP("pathways-disease")
mcp._mcp_server.version = __version__

# Initialize tools
string_tool = StringInteractionTool()
biogrid_tool = BioGRIDTool()
omim_tool = OMIMDiseaseTool()
enrichment_tool = GeneSetEnrichmentTool()
opentargets_tool = OpenTargetsTool() if OpenTargetsTool else None


# =============================================================================
# PROTEIN-PROTEIN INTERACTIONS
# =============================================================================

@mcp.tool()
def query_string_interactions(
    protein_id: Optional[str] = None,
    gene_name: Optional[str] = None,
    species: str = "9606",
    network_type: str = "physical",
    confidence_threshold: float = 0.4,
    max_interactions: int = 50
) -> dict:
    """
    Query STRING database for protein-protein interactions and functional associations.

    STRING provides comprehensive protein-protein interaction networks integrating:
    - Experimental data (Y2H, co-IP, etc.)
    - Computational predictions
    - Text mining from literature
    - Co-expression data
    - Genomic context

    Returns both physical interactions and functional associations with confidence scores.

    For UniProt-accession protein_id values left at the default species, the
    correct NCBI taxon ID is now auto-resolved from UniProt before querying
    STRING -- see the species arg below for the exact trigger condition.

    Execution Mode: api_only

    Args:
        protein_id: Protein identifier (UniProt accession, Ensembl, gene name, or STRING ID)
        gene_name: Gene symbol (alternative to protein_id)
        species: NCBI taxonomy ID (default 9606 = human). Optional in practice
            for UniProt-accession protein_id values left at the default: the
            tool resolves the real taxon ID directly from UniProt before
            querying STRING, so a non-human accession (e.g. a mouse or
            macaque UniProt ID) no longer silently fails just because the
            caller didn't already know/pass its species -- previously this
            was a real, confirmed bug (STRING refuses non-human accessions
            queried against the human namespace, so any such call defaulting
            to 9606 failed outright). Auto-resolution only fires when
            protein_id looks like a genuine UniProt accession AND species is
            left at the default; an explicitly-set, non-default species is
            always honored as-is and never silently overridden. Gene-name
            queries (protein_id not accession-shaped, e.g. 'TP53') are
            completely unaffected -- pass the correct species explicitly for
            those, exactly as before.
        network_type: Network type - 'physical' (direct binding) or 'functional' (all associations)
        confidence_threshold: Minimum confidence score (0-1, default 0.4)
        max_interactions: Maximum number of interactions (default 50)

    Returns:
        Dictionary with interacting proteins, confidence scores, and evidence channels.
        Includes a `species_auto_resolved` boolean indicating whether this call's
        species value was auto-corrected from the default via UniProt resolution.
    """
    result = string_tool.execute(
        protein_id=protein_id,
        gene_name=gene_name,
        species=species,
        network_type=network_type,
        confidence_threshold=confidence_threshold,
        max_interactions=max_interactions
    )

    if result.success:
        return {
            "success": True,
            "data": result.data,
            "metadata": result.metadata
        }
    else:
        return {
            "success": False,
            "error": result.error
        }


@mcp.tool()
def query_biogrid_interactions(
    gene_name: str,
    organism: str = "Homo sapiens",
    interaction_type: str = "all",
    throughput: str = "all",
    max_results: int = 100
) -> dict:
    """
    Query BioGRID for experimentally validated protein and genetic interactions.

    BioGRID provides curated protein-protein and genetic interactions from
    low-throughput and high-throughput studies. Higher curation quality than STRING
    but fewer total interactions.

    Execution Mode: api_only (requires BioGRID API key)

    Args:
        gene_name: Gene symbol (e.g., 'BRCA1', 'TP53')
        organism: Organism name (default 'Homo sapiens')
        interaction_type: Interaction type - 'all', 'physical', 'genetic'
        throughput: Throughput filter - 'all', 'low', 'high'
        max_results: Maximum number of interactions (default 100)

    Returns:
        Dictionary with validated interactions, experimental methods, and publication details
    """
    result = biogrid_tool.execute(
        gene_name=gene_name,
        organism=organism,
        interaction_type=interaction_type,
        throughput=throughput,
        max_results=max_results
    )

    if result.success:
        return {
            "success": True,
            "data": result.data,
            "metadata": result.metadata
        }
    else:
        return {
            "success": False,
            "error": result.error
        }


# =============================================================================
# DISEASE & CLINICAL APPLICATIONS
# =============================================================================

@mcp.tool()
def query_omim_diseases(
    gene_name: Optional[str] = None,
    omim_id: Optional[str] = None,
    disease_name: Optional[str] = None,
    max_results: int = 10
) -> dict:
    """
    Query OMIM (Online Mendelian Inheritance in Man) for genetic disease information.

    OMIM is the authoritative resource for genetic disorders and their molecular basis.
    Provides comprehensive gene-phenotype relationships and inheritance patterns.

    Execution Mode: api_only (requires OMIM API key)

    Args:
        gene_name: Gene symbol (e.g., 'BRCA1', 'CFTR')
        omim_id: OMIM identifier (e.g., '113705')
        disease_name: Disease or phenotype name. Also searches OMIM's Morbid Map
            (phenotype -> gene table) and returns the matching genes in
            'associated_gene_symbols'.
        max_results: Maximum number of results (default 10)

    Returns:
        Dictionary with disease descriptions, inheritance patterns, and molecular basis;
        for disease_name queries also 'genes' / 'associated_gene_symbols'
    """
    result = omim_tool.execute(
        gene_name=gene_name,
        omim_id=omim_id,
        disease_name=disease_name,
        max_results=max_results
    )

    if result.success:
        return {
            "success": True,
            "data": result.data,
            "metadata": result.metadata
        }
    else:
        return {
            "success": False,
            "error": result.error
        }


@mcp.tool()
def gene_set_enrichment(
    genes: str,
    msigdb_version: str = "2025.1",
    top_n: int = 10
) -> dict:
    """
    Which GO biological processes are over-represented in a list of human genes?

    One-sided hypergeometric test of the gene list against every MSigDB C5 GO:BP
    gene set, ranked by p-value and then by set size, so the most specific term
    that explains the list comes first. GO terms are merged and obsoleted between
    releases, so the MSigDB release is selectable: '2025.1' (default), '2023.1',
    '7.5.1' (2022).

    Execution Mode: local

    Args:
        genes: Human gene symbols, comma- or space-separated
        msigdb_version: MSigDB release ('2025.1', '2023.1' or '7.5.1')
        top_n: Number of terms to return (default 10, max 50)

    Returns:
        Dictionary with ranked terms (readable GO term name, MSigDB set name,
        overlap, set size, p-value, BH FDR, overlapping genes) and any input genes
        not found in the collection
    """
    result = enrichment_tool.execute(genes=genes, msigdb_version=msigdb_version, top_n=top_n)
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def query_opentargets(
    gene_name: Optional[str] = None,
    disease_name: Optional[str] = None,
    therapeutic_area: Optional[str] = None,
    data_type: str = "all",
    max_results: int = 10
) -> dict:
    """
    Query Open Targets for drug-target relationships and disease associations.

    Open Targets Platform integrates genetic, genomic, and chemical data to identify
    and prioritize drug targets. Includes clinical trial information and druggability.

    Execution Mode: api_only

    Args:
        gene_name: Gene symbol (e.g., 'EGFR', 'BCR')
        disease_name: Disease or indication name
        therapeutic_area: Therapeutic area filter (e.g., 'Oncology', 'Immunology')
        data_type: Data type - 'all', 'genetics', 'drugs', 'pathways'
        max_results: Maximum number of results (default 10)

    Returns:
        Dictionary with target-disease associations, drugs, clinical trials, and evidence
    """
    if not opentargets_tool:
        return {"success": False, "error": "Open Targets tool not available (opentargets_tools module not found)"}
    result = opentargets_tool.execute(
        gene_name=gene_name,
        disease_name=disease_name,
        therapeutic_area=therapeutic_area,
        data_type=data_type,
        max_results=max_results
    )

    if result.success:
        return {
            "success": True,
            "data": result.data,
            "metadata": result.metadata
        }
    else:
        return {
            "success": False,
            "error": result.error
        }


if __name__ == "__main__":
    # Run MCP server with stdio transport
    mcp.run(transport="stdio")
