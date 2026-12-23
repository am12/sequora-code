"""
Variant & Regulation MCP Server

Genetic variants, gene regulation, and expression analysis:

- query_clinvar: ClinVar clinical variant significance
- annotate_variant_vep: Ensembl VEP comprehensive variant annotation
- predict_missense_pathogenicity: AlphaMissense (local table) + SIFT/PolyPhen-2 scores
- predict_splice_effects: OpenSpliceAI splice site prediction
- predict_genomic_tracks: AlphaGenome regulatory track predictions
- lookup_snp: NCBI dbSNP rsID -> chromosome, position, gene(s)
- query_trrust: TRRUST v2 curated TF -> target Activation/Repression
- scan_jaspar: JASPAR transcription factor binding site scan
- query_ensembl_regulatory: Ensembl Regulatory Build features
- query_gtex_expression: GTEx tissue-specific expression
- query_rnacentral: RNAcentral non-coding RNA database

Execution: api_only
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from mcp.server.fastmcp import FastMCP
from typing import Optional, List
from sequora_mcp import __version__

from sequora_mcp.tools.clinvar_tools import QueryClinVarTool
from sequora_mcp.tools.ensembl_vep_tools import EnsemblVEPTool
from sequora_mcp.tools.alphamissense_tools import AlphaMissenseTool
from sequora_mcp.tools.dbsnp_tools import DbSNPLookupTool
from sequora_mcp.tools.trrust_tools import TRRUSTTool

try:
    from sequora_mcp.tools.openspliceai_tools import OpenSpliceAITool
except ImportError:
    OpenSpliceAITool = None

from sequora_mcp.tools.alphagenome_tools import AlphaGenomeTool

try:
    from sequora_mcp.tools.jaspar_tools import ScanJasparTool
except ImportError:
    ScanJasparTool = None

from sequora_mcp.tools.ensembl_regulatory_tools import EnsemblRegulatoryTool

try:
    from sequora_mcp.tools.gtex_tools import GTExExpressionTool
except ImportError:
    GTExExpressionTool = None

from sequora_mcp.tools.rnacentral_tools import RNACentralTool

mcp = FastMCP("variant-regulation")
mcp._mcp_server.version = __version__

clinvar_tool = QueryClinVarTool()
vep_tool = EnsemblVEPTool()
alphamissense_tool = AlphaMissenseTool()
dbsnp_tool = DbSNPLookupTool()
trrust_tool = TRRUSTTool()
openspliceai_tool = OpenSpliceAITool() if OpenSpliceAITool else None
alphagenome_tool = AlphaGenomeTool()
jaspar_tool = ScanJasparTool() if ScanJasparTool else None
ensembl_reg_tool = EnsemblRegulatoryTool()
gtex_tool = GTExExpressionTool() if GTExExpressionTool else None
rnacentral_tool = RNACentralTool()


# =============================================================================
# VARIANT ANNOTATION
# =============================================================================

@mcp.tool()
def query_clinvar(
    gene_name: str,
    variant: Optional[str] = None,
    significance_filter: str = "all",
    max_results: int = 20
) -> dict:
    """
    Query ClinVar database for variant clinical significance.

    ClinVar aggregates information about genomic variation and its relationship
    to human health, including pathogenicity classifications and disease associations.

    Execution Mode: api_only

    Args:
        gene_name: Gene symbol (e.g., 'TP53', 'BRCA1')
        variant: Specific variant notation (e.g., 'c.215C>G', 'p.Arg175His')
        significance_filter: Filter by clinical significance ('all', 'pathogenic', 'benign')
        max_results: Maximum number of results (default 20)

    Returns:
        Dictionary with ClinVar variants, clinical significance, and associated conditions
    """
    result = clinvar_tool.execute(
        gene_name=gene_name,
        variant=variant,
        significance_filter=significance_filter,
        max_results=max_results
    )
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def annotate_variant_vep(
    variant: str,
    genome_build: str = "GRCh38",
    include_consequences: bool = True,
    include_predictions: bool = True,
    include_frequencies: bool = True,
    include_clinvar: bool = True,
    canonical_only: bool = False
) -> dict:
    """
    Annotate a variant using Ensembl VEP (Variant Effect Predictor).

    VEP is the gold standard for variant annotation, providing transcript consequences,
    pathogenicity predictions, population frequencies, and ClinVar annotations.
    Accepts rsIDs (e.g., 'rs699'), HGVS notation, or genomic coordinates.

    Execution Mode: api_only

    Args:
        variant: Variant identifier — rsID (e.g., 'rs699'), HGVS (e.g., 'NM_000546.5:c.215C>G'),
                 or genomic coordinate (e.g., '17:41246747:G:A')
        genome_build: Reference genome build ('GRCh38' or 'GRCh37')
        include_consequences: Include transcript-level consequences
        include_predictions: Include SIFT, PolyPhen-2, AlphaMissense predictions
        include_frequencies: Include gnomAD/1000G population frequencies
        include_clinvar: Include ClinVar clinical significance
        canonical_only: Restrict to canonical transcripts only

    Returns:
        Dictionary with variant consequences, gene context, chromosome location,
        pathogenicity predictions, and population frequencies
    """
    result = vep_tool.execute(
        variant=variant,
        genome_build=genome_build,
        include_consequences=include_consequences,
        include_predictions=include_predictions,
        include_frequencies=include_frequencies,
        include_clinvar=include_clinvar,
        canonical_only=canonical_only
    )
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def predict_missense_pathogenicity(
    variant: Optional[str] = None,
    protein_id: Optional[str] = None,
    position: Optional[int] = None,
    reference_aa: Optional[str] = None,
    alternate_aa: Optional[str] = None,
    genome_build: str = "GRCh38"
) -> dict:
    """
    Predict missense variant pathogenicity with AlphaMissense, plus SIFT and PolyPhen-2.

    AlphaMissense scores come from a local copy of the published proteome-wide table
    (216M substitutions, keyed by UniProt accession), so they do not depend on any
    web service; SIFT/PolyPhen-2 come from Ensembl VEP when it is reachable.
    Classes: likely_benign (<0.34), uncertain, likely_pathogenic (>0.564).

    Best input: protein_id = the UniProt accession + position + reference_aa +
    alternate_aa (four separate fields). A gene symbol or Ensembl protein ID also
    works; the residue is checked against the reference sequence.

    Execution Mode: api_only

    Args:
        variant: HGVS notation, e.g. 'P04637:p.R175H', 'ENSP00000269305:p.Arg175His'
            or 'NM_000546.6:c.524G>A' (use the four fields below when you can)
        protein_id: UniProt accession (preferred), Ensembl protein ID, or gene symbol
        position: Amino acid position (1-indexed)
        reference_aa: Reference amino acid (single-letter code)
        alternate_aa: Alternate amino acid (single-letter code)
        genome_build: Reference genome build ('GRCh38' or 'GRCh37')

    Returns:
        Dictionary with AlphaMissense score (0-1), class and confidence, and SIFT /
        PolyPhen-2 scores when Ensembl returned them
    """
    result = alphamissense_tool.execute(
        variant=variant,
        protein_id=protein_id,
        position=position,
        reference_aa=reference_aa,
        alternate_aa=alternate_aa,
        genome_build=genome_build
    )
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def predict_splice_effects(
    sequence: str,
    annotation_gff: Optional[str] = None,
    threshold: float = 0.5,
    flanking_size: int = 80
) -> dict:
    """
    Predict splice site effects using OpenSpliceAI.

    OpenSpliceAI predicts the effect of variants on RNA splicing, identifying
    donor and acceptor site disruptions or creation.

    Execution Mode: local_binary (requires OpenSpliceAI installation)

    Args:
        sequence: DNA sequence containing the variant and flanking context (≥162 bp)
        annotation_gff: Optional GFF annotation file path for gene context
        threshold: Minimum splice score threshold (0-1, default 0.5)
        flanking_size: Flanking sequence size around variant (default 80 bp)

    Returns:
        Dictionary with splice site predictions, positions, and scores
    """
    if not openspliceai_tool:
        return {"success": False, "error": "OpenSpliceAI tool not available (openspliceai_tools module not found)"}

    result = openspliceai_tool.execute(
        sequence=sequence,
        annotation_gff=annotation_gff,
        threshold=threshold,
        flanking_size=flanking_size
    )
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def predict_genomic_tracks(
    sequence: str,
    tracks: Optional[List[str]] = None,
    genome_build: str = "hg38",
    cell_type: Optional[str] = None
) -> dict:
    """
    Predict regulatory genomic tracks using AlphaGenome.

    AlphaGenome predicts genome-wide regulatory signals (ATAC-seq, ChIP-seq,
    RNA-seq, DNASE-seq) from raw DNA sequence.

    Execution Mode: api_only (requires ALPHAGENOME_API_KEY)

    Args:
        sequence: DNA sequence (up to 1 Mb)
        tracks: Specific track names to predict (None = all available tracks)
        genome_build: Reference genome ('hg38', 'hg19', 'mm10')
        cell_type: Cell type for context-specific predictions

    Returns:
        Dictionary with predicted track values and regulatory signal scores
    """
    result = alphagenome_tool.execute(
        sequence=sequence,
        tracks=tracks,
        genome_build=genome_build,
        cell_type=cell_type
    )
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


# =============================================================================
# REGULATORY ELEMENTS
# =============================================================================

@mcp.tool()
def lookup_snp(rsids: str) -> dict:
    """
    Look up rsIDs in NCBI dbSNP.

    Returns, per rsID, the GRCh38 chromosome and position, the GRCh37 position,
    the gene(s) dbSNP associates the variant with (NCBI gene symbols, including
    LOC genes), functional class (e.g. intron_variant, missense_variant) and SPDI
    alleles. Faster and more reliable than annotate_variant_vep when you only need
    location or gene.

    Execution Mode: api_only

    Args:
        rsids: One rsID ('rs1430464868') or a comma-separated list (max 50)

    Returns:
        Dictionary with one record per rsID
    """
    result = dbsnp_tool.execute(rsids=rsids)
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def query_trrust(
    tf: Optional[str] = None,
    target: Optional[str] = None,
    max_results: int = 50
) -> dict:
    """
    Curated human transcription-factor -> target regulation from TRRUST v2.

    TRRUST v2 (Han et al., NAR 2018) records 8,444 human TF-target interactions
    curated from 11,237 PubMed articles, each with a mode of regulation
    (Activation, Repression or Unknown) and the supporting PMIDs. Give a TF, a
    target gene, or both; with both, the result summarises the recorded mode(s).
    A pair can carry more than one mode when papers disagree or the effect is
    context-dependent.

    Execution Mode: local

    Args:
        tf: Transcription factor symbol, e.g. 'ETV4'
        target: Target gene symbol, e.g. 'ERBB2'
        max_results: Maximum interactions to list (default 50)

    Returns:
        Dictionary with the matching interactions (tf, target, mode, PMIDs) and a
        count of each mode
    """
    result = trrust_tool.execute(tf=tf, target=target, max_results=max_results)
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def scan_jaspar(
    sequence: str,
    matrix_id: Optional[str] = None,
    species: str = "vertebrates",
    threshold: float = 0.8,
    max_results: int = 20
) -> dict:
    """
    Scan a DNA sequence for transcription factor binding sites using JASPAR.

    JASPAR is the most widely used open-access database of curated transcription
    factor binding profiles (position frequency matrices).

    Execution Mode: api_only

    Args:
        sequence: DNA sequence to scan for TFBS motifs
        matrix_id: Specific JASPAR matrix ID to scan (e.g., 'MA0080.5' for SP1)
        species: Taxonomic group filter ('vertebrates', 'insects', 'plants', 'fungi')
        threshold: Relative score threshold for reporting matches (0-1, default 0.8)
        max_results: Maximum number of binding site results (default 20)

    Returns:
        Dictionary with transcription factor binding sites, positions, scores, and TF names
    """
    if not jaspar_tool:
        return {"success": False, "error": "JASPAR tool not available (jaspar_tools module not found)"}

    result = jaspar_tool.execute(
        sequence=sequence,
        matrix_id=matrix_id,
        species=species,
        threshold=threshold,
        max_results=max_results
    )
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def query_ensembl_regulatory(
    gene_id: Optional[str] = None,
    region: Optional[str] = None,
    species: str = "human",
    feature_type: str = "all",
    max_features: int = 50
) -> dict:
    """
    Query Ensembl Regulatory Build for regulatory features in a genomic region.

    Provides regulatory annotations including promoters, enhancers, CTCF binding
    sites, and open chromatin regions from the Ensembl Regulatory Build.

    Execution Mode: api_only

    Args:
        gene_id: Ensembl gene ID to find associated regulatory features
        region: Genomic region in format 'chr:start-end' (e.g., '17:41196312-41277500')
        species: Species name (default 'human')
        feature_type: Feature type filter ('all', 'promoter', 'enhancer', 'CTCF', 'open_chromatin')
        max_features: Maximum number of features to return (default 50)

    Returns:
        Dictionary with regulatory features, activity states, and genomic coordinates
    """
    result = ensembl_reg_tool.execute(
        gene_id=gene_id,
        region=region,
        species=species,
        feature_type=feature_type,
        max_features=max_features
    )
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


# =============================================================================
# EXPRESSION
# =============================================================================

@mcp.tool()
def query_gtex_expression(
    gene_symbol: str,
    dataset: str = "gtex_v8",
    top_tissues: int = 10,
    min_expression: float = 1.0
) -> dict:
    """
    Query GTEx for tissue-specific gene expression across human tissues.

    GTEx provides bulk RNA-seq expression data across 54 human tissues from
    the Genotype-Tissue Expression project.

    Execution Mode: api_only

    Args:
        gene_symbol: HGNC gene symbol (e.g., 'TP53', 'BRCA1')
        dataset: GTEx dataset version ('gtex_v8' or 'gtex_v7')
        top_tissues: Number of highest-expressing tissues to return (default 10)
        min_expression: Minimum TPM threshold for inclusion (default 1.0)

    Returns:
        Dictionary with tissue-specific median TPM values and expression rankings
    """
    if not gtex_tool:
        return {"success": False, "error": "GTEx tool not available (gtex_tools module not found)"}
    result = gtex_tool.execute(
        gene_symbol=gene_symbol,
        dataset=dataset,
        top_tissues=top_tissues,
        min_expression=min_expression
    )
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def query_rnacentral(
    query: Optional[str] = None,
    rnacentral_id: Optional[str] = None,
    rna_type: Optional[str] = None,
    organism: Optional[str] = None,
    max_results: int = 10
) -> dict:
    """
    Query RNAcentral for non-coding RNA sequences and annotations.

    RNAcentral is the comprehensive database of non-coding RNA sequences,
    integrating data from 40+ specialist RNA databases.

    Execution Mode: api_only

    Args:
        query: Search query (gene name, keywords, or RNA description)
        rnacentral_id: Specific RNAcentral identifier (e.g., 'URS0000000001')
        rna_type: RNA type filter ('rRNA', 'tRNA', 'lncRNA', 'miRNA', 'snoRNA', 'snRNA')
        organism: Organism filter (e.g., 'Homo sapiens' or NCBI taxonomy ID)
        max_results: Maximum number of results (default 10)

    Returns:
        Dictionary with RNA sequences, types, database cross-references, and annotations
    """
    result = rnacentral_tool.execute(
        query=query,
        rnacentral_id=rnacentral_id,
        rna_type=rna_type,
        organism=organism,
        max_results=max_results
    )
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


if __name__ == "__main__":
    mcp.run(transport="stdio")
