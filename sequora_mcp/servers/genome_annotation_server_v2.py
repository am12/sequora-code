"""
Genome & Gene Annotation MCP Server

Provides tools for annotating genomes, predicting genes, and assessing completeness:

GENE PREDICTION:
- prodigal_gene_prediction: Bacterial/archaeal gene prediction
- augustus_gene_prediction: Eukaryotic gene prediction
- trnascan_se: tRNA gene prediction
- barrnap_rrna: rRNA prediction

DATABASE QUERIES:
- query_refseq: NCBI RefSeq annotations
- query_ensembl_gene: Ensembl gene metadata
- lookup_gene: local NCBI Gene + GENCODE v19-v47 symbol/alias/ID -> chromosome, type

FILE MANIPULATION:
- manipulate_gff: AGAT GFF3/GTF manipulation
- lifton_liftover: Gene annotation transfer between genome assemblies (Liftoff)
- translate_dna_to_protein: Translation utility

HIGH-LEVEL ORCHESTRATION (Agent-Driven):
- score_annotation_quality: Comprehensive quality assessment with BUSCO
- generate_refined_gff: Integrate structural + functional annotations
- validate_gene_models: Validate gene structure consistency
- busco_analysis: Genome completeness assessment

Complete genome annotation pipeline from gene finding to quality validation.

Execution: Hybrid (API + local tools)
"""

import sys
from pathlib import Path
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from mcp.server.fastmcp import FastMCP
from typing import Optional

# Import tool implementations
from sequora_mcp.tools.prodigal_tools import ProdigalTool

try:
    from sequora_mcp.tools.augustus_tools import AugustusTool
except ImportError:
    AugustusTool = None

try:
    from sequora_mcp.tools.td2_tools import TD2Tool
except ImportError:
    TD2Tool = None

from sequora_mcp.tools.trnascan_tools import tRNAscanTool
from sequora_mcp.tools.barrnap_tools import BarrnapTool

try:
    from sequora_mcp.tools.busco_tools import BUSCOTool
except ImportError:
    BUSCOTool = None

from sequora_mcp.tools.refseq_tools import QueryRefSeqTool
from sequora_mcp.tools.embl_tools import QueryEmblTool
from sequora_mcp.tools.ensembl_tools import EnsemblGeneTool
from sequora_mcp.tools.gene_reference_tools import GeneReferenceTool
from sequora_mcp.tools.agat_tools import AGATTool
from sequora_mcp.tools.lifton_tools import LiftOnTool
from sequora_mcp.tools.translation_tools import TranslateDnaToProteinTool
from sequora_mcp.tools.genomic_sequence_tools import FetchGenomicSequenceTool
from sequora_mcp.tools.annotation_orchestration_tools import (
    ValidateGeneModelsTool
)

# Initialize FastMCP server
mcp = FastMCP("genome-annotation")

# Initialize tools
prodigal_tool = ProdigalTool()
augustus_tool = AugustusTool() if AugustusTool else None
td2_tool = TD2Tool() if TD2Tool else None
trnascan_tool = tRNAscanTool()
barrnap_tool = BarrnapTool()
busco_tool = BUSCOTool() if BUSCOTool else None
refseq_tool = QueryRefSeqTool()
embl_tool = QueryEmblTool()
ensembl_gene_tool = EnsemblGeneTool()
gene_reference_tool = GeneReferenceTool()
agat_tool = AGATTool()
lifton_tool = LiftOnTool()
translate_tool = TranslateDnaToProteinTool()
fetch_genomic_sequence_tool = FetchGenomicSequenceTool()

# Annotation orchestration tools
validate_models_tool = ValidateGeneModelsTool()


@mcp.tool()
def prodigal_gene_prediction(
    sequence: str,
    mode: str = "single",
    output_format: str = "gff",
    translation_table: int = 11
) -> dict:
    """
    Predict protein-coding genes in bacterial and archaeal genomes using Prodigal.

    Fast and accurate gene finding specifically designed for prokaryotes. Use for
    bacterial and archaeal genome annotation.

    Execution Mode: local (requires Prodigal binary)

    Args:
        sequence: Genomic DNA sequence (FASTA format or raw sequence)
        mode: Prediction mode - 'single' for single genome, 'meta' for metagenomes/short contigs
        output_format: Output format - 'gff', 'gbk', 'proteins', 'nucleotides'
        translation_table: Genetic code table (11=bacterial default, 4=mycoplasma)

    Returns:
        Dictionary with predicted genes, coordinates, and annotations
    """
    result = prodigal_tool.execute(
        sequence=sequence,
        mode=mode,
        output_format=output_format,
        translation_table=translation_table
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
def td2_gene_prediction(
    sequence: str,
    organism_type: str = "auto",
    output_format: str = "gff3",
    min_gene_length: int = 60
) -> dict:
    """
    Find protein-coding ORFs in transcripts using TD2 (TransDecoder successor).

    TD2 scores candidate ORFs with PSAURON, a learned protein-coding classifier,
    and selects the best ORF per transcript. It is organism-agnostic: unlike
    prodigal (prokaryotic) or AUGUSTUS (eukaryotic, species-model driven), it
    needs no training set for the input's clade, which makes it the right choice
    for transcripts from non-model organisms and for assembled transcriptomes.

    Input should be TRANSCRIPT sequences (assembled mRNA/cDNA), not raw genomic
    DNA — TD2 reports ORFs in transcript coordinates.

    Execution Mode: local (runs TD2.LongOrfs then TD2.Predict)

    Args:
        sequence: Transcript sequence(s) (FASTA format or raw sequence)
        organism_type: Accepted for interface stability and echoed back, but TD2
                       is organism-agnostic and this does not change the result
        output_format: Output format - 'gff3', 'gtf', 'json'
        min_gene_length: Minimum ORF length in amino acids (default 60)

    Returns:
        Dictionary with predicted_genes, total_genes, statistics, and output_dir
    """
    if not td2_tool:
        return {"success": False, "error": "TD2 tool not available (td2_tools module not found)"}

    result = td2_tool.execute(
        sequence=sequence,
        organism_type=organism_type,
        output_format=output_format,
        min_gene_length=min_gene_length
    )

    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def augustus_gene_prediction(
    sequence: str,
    species: str = "human",
    output_format: str = "gff3"
) -> dict:
    """
    Predict genes in eukaryotic genomes using AUGUSTUS.

    State-of-the-art gene finder for eukaryotes. Trained on many species including
    human, mouse, fly, worm, arabidopsis, etc.

    Execution Mode: local (requires AUGUSTUS binary)

    Args:
        sequence: Genomic DNA sequence (FASTA format or raw sequence)
        species: Species model to use (human, mouse, fly, arabidopsis, etc.)
        output_format: Output format - 'gff3', 'gtf', 'gff', 'proteins'

    Returns:
        Dictionary with predicted genes, exons, introns, and protein sequences
    """
    if not augustus_tool:
        return {"success": False, "error": "AUGUSTUS tool not available (augustus_tools module not found)"}

    result = augustus_tool.execute(
        sequence=sequence,
        species=species,
        output_format=output_format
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
def trnascan_se(
    sequence: str,
    organism: str = "bacteria",
    output_format: str = "default"
) -> dict:
    """
    Predict transfer RNA (tRNA) genes using tRNAscan-SE.

    The gold standard tool for tRNA gene prediction. Highly accurate with very low
    false positive rates.

    Execution Mode: local (requires tRNAscan-SE binary)

    Args:
        sequence: Genomic DNA sequence (FASTA format or raw sequence)
        organism: Organism type / search model - 'bacteria', 'archaea', 'eukaryote', 'general'
        output_format: Output format - 'default', 'gff', 'bed'

    Returns:
        Dictionary with predicted tRNA genes, anticodons, and secondary structures
    """
    result = trnascan_tool.execute(
        sequence=sequence,
        organism=organism,
        output_format=output_format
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
def barrnap_rrna(
    sequence: str,
    kingdom: str = "bac"
) -> dict:
    """
    Predict ribosomal RNA (rRNA) genes using Barrnap.

    Fast rRNA prediction tool that uses HMMER models. Detects 5S, 16S/18S, and 23S/28S rRNA.

    Execution Mode: local (requires Barrnap and HMMER)

    Args:
        sequence: Genomic DNA sequence (FASTA format or raw sequence)
        kingdom: Kingdom type - 'bac' (bacteria), 'arc' (archaea), 'euk' (eukaryote), 'mito'

    Returns:
        Dictionary with predicted rRNA genes and their types
    """
    result = barrnap_tool.execute(
        sequence=sequence,
        kingdom=kingdom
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
def busco_analysis(
    sequence: str,
    lineage: str = "auto",
    mode: str = "genome"
) -> dict:
    """
    Assess genome assembly and annotation completeness using BUSCO.

    BUSCO (Benchmarking Universal Single-Copy Orthologs) assesses genome completeness
    by searching for conserved single-copy orthologs.

    Execution Mode: local (requires BUSCO v5+)

    Args:
        sequence: Genomic sequence (FASTA format) or protein sequences
        lineage: BUSCO lineage dataset (auto, bacteria_odb10, eukaryota_odb10, etc.)
        mode: Analysis mode - 'genome', 'proteins', 'transcriptome'

    Returns:
        Dictionary with completeness scores (complete, fragmented, missing) and detailed results
    """
    if not busco_tool:
        return {"success": False, "error": "BUSCO tool not available (busco_tools module not found)"}

    result = busco_tool.execute(
        sequence=sequence,
        lineage=lineage,
        mode=mode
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
def query_refseq(
    accession: Optional[str] = None,
    gene_name: Optional[str] = None,
    organism: Optional[str] = None,
    max_results: int = 10
) -> dict:
    """
    Query NCBI RefSeq database for reference genomic annotations.

    RefSeq provides curated, non-redundant reference sequences for genomes, transcripts,
    and proteins across all organisms.

    Execution Mode: api_only

    Args:
        accession: RefSeq accession (e.g., NC_000001.11, NM_000546.6)
        gene_name: Gene symbol or name
        organism: Organism name (e.g., 'Homo sapiens', 'Escherichia coli')
        max_results: Maximum number of results to return (default 10)

    Returns:
        Dictionary with RefSeq records, annotations, and sequence metadata
    """
    result = refseq_tool.execute(
        accession=accession,
        gene_name=gene_name,
        organism=organism,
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
def query_embl(
    accession: Optional[str] = None,
    query: Optional[str] = None,
    organism: Optional[str] = None,
    max_results: int = 10
) -> dict:
    """
    Query EMBL-EBI nucleotide database for genomic sequences and annotations.

    EMBL (European Molecular Biology Laboratory) provides comprehensive nucleotide
    sequence data from public databases.

    Execution Mode: api_only

    Args:
        accession: EMBL accession number
        query: Search query (gene name, description, etc.)
        organism: Organism name filter
        max_results: Maximum number of results (default 10)

    Returns:
        Dictionary with EMBL entries, features, and sequence data
    """
    result = embl_tool.execute(
        accession=accession,
        query=query,
        organism=organism,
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
def lookup_gene(query: str) -> dict:
    """
    Resolve a human gene identifier to its official symbol, chromosome and gene type.

    Accepts an official symbol, an alias or previous symbol, an Ensembl gene ID
    (ENSG..., version suffix optional), an NCBI Gene ID, a LOC symbol, or a retired
    GENCODE clone-based name (RP11-255A11.4, CTD-2169H9.1). Answers from local NCBI
    Gene (Homo_sapiens.gene_info) and GENCODE v19-v47 tables, so it does not depend
    on Ensembl's REST service and finds names Ensembl no longer knows.

    Execution Mode: local

    Args:
        query: Gene symbol, alias, Ensembl gene ID, NCBI Gene ID or LOC/clone name

    Returns:
        Dictionary of matches, each with official symbol, chromosome (chrN), map
        location, gene type (protein-coding, ncRNA, pseudo, lncRNA, ...), Ensembl /
        NCBI / HGNC IDs, synonyms, and how the query matched (official symbol,
        synonym/alias, Ensembl ID, or a GENCODE release's gene name)
    """
    result = gene_reference_tool.execute(query=query)
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def query_ensembl_gene(
    gene_id: Optional[str] = None,
    gene_name: Optional[str] = None,
    species: str = "homo_sapiens"
) -> dict:
    """
    Query Ensembl for comprehensive gene information and annotations.

    Ensembl provides comprehensive gene annotations including transcripts, exons,
    protein products, and cross-references.

    Execution Mode: api_only

    Args:
        gene_id: Ensembl gene ID (e.g., ENSG00000139618)
        gene_name: Gene symbol (e.g., BRCA2)
        species: Species name (default 'homo_sapiens')

    Returns:
        Dictionary with gene structure, transcripts, and functional annotations
    """
    result = ensembl_gene_tool.execute(
        gene_id=gene_id,
        gene_name=gene_name,
        species=species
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
def manipulate_gff(
    input_file: str,
    operation: str,
    fasta_file: Optional[str] = None,
    output_file: Optional[str] = None,
    output_format: str = "gff3",
    feature_type: str = "gene",
    attribute_filter: Optional[str] = None
) -> dict:
    """
    Manipulate GFF3/GTF files using AGAT (Another GTF/GFF Analysis Toolkit).

    Comprehensive toolkit for GFF3/GTF file manipulation including format conversion,
    validation, filtering, merging, and statistics.

    Execution Mode: local (requires AGAT)

    Args:
        input_file: Input GFF3/GTF file path (read from disk and passed to AGAT as content)
        operation: Operation to perform - 'validate', 'convert', 'extract_sequences', 'filter', 'statistics', 'merge'
        fasta_file: Genome FASTA file path (required for 'extract_sequences')
        output_file: If given, write the operation's resulting content to this path
                     (applies to 'convert', 'filter', 'extract_sequences'; ignored for
                     'validate'/'statistics', which return metrics rather than file content)
        output_format: Output format for 'convert' operation ('gff3', 'gtf')
        feature_type: Feature type to extract for 'extract_sequences' (e.g. 'gene', 'CDS', 'exon')
        attribute_filter: Attribute filter for 'filter' operation (format: 'attribute=value')

    Returns:
        Dictionary with operation results and, if output_file was given, the written path
    """
    try:
        with open(input_file) as f:
            gff_content = f.read()
    except OSError as e:
        return {"success": False, "error": f"Could not read input_file '{input_file}': {e}"}

    fasta_content = None
    if fasta_file:
        try:
            with open(fasta_file) as f:
                fasta_content = f.read()
        except OSError as e:
            return {"success": False, "error": f"Could not read fasta_file '{fasta_file}': {e}"}

    result = agat_tool.execute(
        operation=operation,
        gff_content=gff_content,
        fasta_content=fasta_content,
        output_format=output_format,
        feature_type=feature_type,
        attribute_filter=attribute_filter
    )

    if result.success:
        response = {
            "success": True,
            "data": result.data,
            "metadata": result.metadata
        }
        # Operations that produce textual content the caller may want written to disk.
        content_key_by_operation = {
            "convert": "converted_content",
            "filter": "filtered_content",
            "extract_sequences": "sequences",
        }
        content_key = content_key_by_operation.get(operation)
        if output_file and content_key and isinstance(result.data, dict) and content_key in result.data:
            with open(output_file, "w") as f:
                f.write(result.data[content_key])
            response["output_file"] = output_file
        return response
    else:
        return {
            "success": False,
            "error": result.error
        }


@mcp.tool()
def lifton_liftover(
    source_gff: str,
    target_genome: str,
    source_genome: str,
    sequence_identity: float = 0.5,
    coverage: float = 0.5,
    output_format: str = "gff3"
) -> dict:
    """
    Transfer gene annotations between genome assemblies using Liftoff.

    NOTE: Despite the tool name, this is NOT UCSC-style coordinate liftOver (no
    chr:start-end coordinate remapping). It wraps Liftoff, which uses minimap2
    alignment to transfer whole gene/feature annotations from a source GFF3 onto
    a different (target) genome assembly, given both genome FASTAs.

    Execution Mode: local (requires Liftoff binary)

    Args:
        source_gff: Path to the source annotation file (GFF3 format)
        target_genome: Path to the target genome FASTA file (where annotations are mapped to)
        source_genome: Path to the source genome FASTA file (matching source_gff)
        sequence_identity: Minimum sequence identity for mapping (0-1, default 0.5)
        coverage: Minimum coverage for mapping (0-1, default 0.5)
        output_format: Output format - 'gff3' or 'gtf'

    Returns:
        Dictionary with transferred/unmapped feature counts, transfer rate, and output file path
    """
    result = lifton_tool.execute(
        source_gff=source_gff,
        target_genome=target_genome,
        source_genome=source_genome,
        sequence_identity=sequence_identity,
        coverage=coverage,
        output_format=output_format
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
def translate_dna_to_protein(
    sequence: str = "",
    reading_frame: int = 1,
    genetic_code: int = 1,
    find_orfs: bool = False,
    sequence_file: Optional[str] = None
) -> dict:
    """
    Translate DNA sequence to protein using specified genetic code.

    Simple translation utility supporting all genetic code tables. Can also
    find open reading frames (ORFs).

    Execution Mode: local (pure Python)

    Args:
        sequence: DNA sequence to translate
        reading_frame: Reading frame (1, 2, 3, -1, -2, -3 for reverse strand)
        genetic_code: NCBI genetic code table number (1=standard, 11=bacterial)
        find_orfs: If True, find all ORFs instead of simple translation
        sequence_file: Path to a FASTA or plain-text file holding the DNA, instead of
            `sequence`. Prefer this for long sequences: retyping hundreds of bases
            into `sequence` risks a dropped base, which shifts the frame.

    Returns:
        Dictionary with translated protein sequence(s)
    """
    if sequence_file:
        try:
            text = Path(sequence_file).read_text()
        except OSError as e:
            return {"success": False, "error": f"Cannot read sequence_file: {e}"}
        sequence = "".join(ln.strip() for ln in text.splitlines() if not ln.startswith(">"))
    if not sequence:
        return {"success": False, "error": "Provide `sequence` or `sequence_file`"}
    result = translate_tool.execute(
        sequence=sequence,
        reading_frame=reading_frame,
        genetic_code=genetic_code,
        find_orfs=find_orfs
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
def fetch_genomic_sequence(
    coordinate: str,
    strand: int = 1
) -> dict:
    """
    Fetch the exact DNA sequence at a human (hg38) genomic coordinate from NCBI.

    Maps UCSC chromosome names (chr1, chr2, ...) to RefSeq accessions and
    retrieves the nucleotide sequence via NCBI EFetch.

    Execution Mode: API call (NCBI EFetch)

    Args:
        coordinate: Genomic coordinate in 'chrN:start-end' format (hg38, 1-based)
        strand: 1 for plus strand (default), 2 for minus/reverse complement

    Returns:
        Dictionary with 'sequence' (raw uppercase DNA), 'length', 'coordinate'
    """
    result = fetch_genomic_sequence_tool.execute(
        coordinate=coordinate,
        strand=strand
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
def validate_gene_models(
    gff_path: str,
    genome_path: str,
    check_frame: bool = True,
    check_splice_sites: bool = True,
    check_codons: bool = True
) -> dict:
    """
    Validate gene model structure and consistency.

    Validates CDS reading frame consistency, canonical splice site motifs (GT-AG),
    start codons (ATG), stop codons (TAA/TAG/TGA), and parent-child feature relationships.
    Returns validation report with errors and warnings.

    HIGH-LEVEL ORCHESTRATION TOOL for agent-driven gene model validation.

    Execution Mode: local (requires GFF, genome FASTA)

    Args:
        gff_path: Path to GFF3 file to validate
        genome_path: Path to genome FASTA file
        check_frame: Validate CDS reading frame consistency (default True)
        check_splice_sites: Validate splice site motifs GT-AG (default True)
        check_codons: Validate start (ATG) and stop codons (default True)

    Returns:
        Dictionary with validation status, errors, warnings, and summary
    """
    result = validate_models_tool.execute(
        gff_path=gff_path,
        genome_path=genome_path,
        check_frame=check_frame,
        check_splice_sites=check_splice_sites,
        check_codons=check_codons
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
