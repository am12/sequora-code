"""
Sequence Search & Identification MCP Server

Provides tools for sequence similarity search and species identification:
- search_homologs: ESCALATING CASCADE across all local then remote databases (PRIMARY)
- align_to_genome: LOCAL minimap2 to any indexed assembly, or genome='auto' for species ID (PRIMARY)
- align_to_human_genome / identify_species_local: deprecated aliases of align_to_genome
- mmseqs_nucleotide: FAST 6-frame nucleotide search (1-5s)
- mmseqs_protein: FAST protein search against one named local database
- blast_nucleotide: BLASTN, local database first then NCBI
- blast_protein: BLASTP, local database first then NCBI
- trembl_uniref_search: Remote TrEMBL/UniRef via EBI (broadest, slow)
- identify_species: Consensus species ID
- blast_species_id: BLAST-based species ID

This is the FIRST STOP for "What is this sequence?" questions. For plain
"does this have homologs" questions prefer search_homologs, which runs the
others in the right order and reports which database answered.

Execution: local-first throughout (minimap2, MMseqs2, BLAST+ against databases
under data/blast_databases/ and mmseqs_databases/), falling back to EBI/NCBI
only when local databases come up empty.

Note: blat_genome and blat_identify_species were archived 2026-10-04 -- UCSC now
serves a Cloudflare bot challenge instead of BLAT output. See
sequora_mcp/tools/_archive_20261004_/README.md. All ten SPECIES_REFS assemblies
are indexed as of 2026-10-06 (data/genomes/build_species_indexes.sh).

Validated against GeneTuring's ground truth 2026-10-06 (tool-level, no agent):
Human genome DNA alignment 190/200 exact (95.0%), 194/200 correct chromosome,
and all 10 misses self-flagged `ambiguous` (repeat/segmental-duplication ties).
Multi-species DNA alignment 199/200 (99.5%); the one miss was a 30s minimap2
timeout masquerading as no-match and is fixed. See
benchmark/04_geneturing/scripts/validate_alignment_tools.py.
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from mcp.server.fastmcp import FastMCP
from typing import Optional
from sequora_mcp import __version__

# Import tool implementations
from sequora_mcp.tools.mmseqs_tools import MMseqsNucleotideTool, MMseqsProteinTool
from sequora_mcp.tools.blast_tools import BlastNucleotideTool, BlastProteinTool
from sequora_mcp.tools.trembl_uniref_tools import TremblUnirefSearchTool
from sequora_mcp.tools.species_identification_tools import FastSpeciesIdentificationTool
from sequora_mcp.tools.minimap2_tools import (
    LocalHumanAlignmentTool,
    LocalSpeciesIdentificationTool,
    Minimap2AlignmentTool,
)
from sequora_mcp.tools.homology_cascade_tools import HomologyCascadeTool

# Initialize FastMCP server
mcp = FastMCP("sequence-search")
mcp._mcp_server.version = __version__

# Initialize tools
local_human_aln_tool = LocalHumanAlignmentTool()
local_species_tool = LocalSpeciesIdentificationTool()
minimap2_tool = Minimap2AlignmentTool()
mmseqs_nt_tool = MMseqsNucleotideTool()
mmseqs_protein_tool = MMseqsProteinTool()
blast_nt_tool = BlastNucleotideTool()
blast_protein_tool = BlastProteinTool()
trembl_uniref_tool = TremblUnirefSearchTool()
species_id_tool = FastSpeciesIdentificationTool()
homology_cascade_tool = HomologyCascadeTool()


@mcp.tool()
def search_homologs(
    sequence: str,
    max_hits: int = 10,
    min_identity: float = 25.0,
    evalue: float = 0.001,
    deep: bool = True,
    include_gtdb: bool = False,
) -> dict:
    """
    PRIMARY homology search — escalating cascade, use this first.

    Runs local databases cheapest-first and stops at the first one that finds a
    real homolog, so the common case costs ~2s and only genuinely hard queries
    pay for the slow remote databases:

      1. MMseqs2 / Swiss-Prot   local, ~1s     curated; thin on non-model taxa
      2. MMseqs2 / UniRef50     local, ~40s    broad — marine + invertebrate
      3. BLASTP  / Swiss-Prot   local, ~15s    gapped; better at low identity
      4. TrEMBL  / EBI          remote, 1-5min unreviewed UniProtKB, broadest
      5. BLASTP  / NCBI nr      remote, minutes last resort

    GTDB (bacterial/archaeal) is available via include_gtdb=true but OFF by
    default: it is 1.9TB, exceeds 900s per query on this hardware even with its
    index built, and scored 0/98 on a real eukaryotic protein panel. Turn it on
    only for a prokaryotic query where UniRef50 came up empty.

    Prefer this over calling mmseqs_protein / blast_protein / trembl_uniref_search
    individually, unless you specifically need one named database. Nucleotide
    input is detected and translated automatically.

    The returned 'tiers_attempted' list records every database searched and why
    each one stopped, so a "no homologs" conclusion is auditable — tiers marked
    'skipped' were never searched and are not evidence of novelty.

    Args:
        sequence: Protein or nucleotide sequence
        max_hits: Maximum hits to return (default 10)
        min_identity: Identity % a hit must reach to stop escalation (default 25)
        evalue: E-value a hit must beat (default 0.001)
        deep: Continue into remote tiers when local ones come up empty (default True)
        include_gtdb: Also search GTDB (slow, prokaryote-only; default False)

    Returns:
        found_homologs, resolved_by (which tier answered), best_hit, hits,
        and tiers_attempted
    """
    result = homology_cascade_tool.execute(
        sequence=sequence,
        max_hits=max_hits,
        min_identity=min_identity,
        evalue_threshold=evalue,
        deep=deep,
        include_gtdb=include_gtdb,
    )
    return {"success": result.success, "data": result.data,
            "error": result.error, "metadata": result.metadata}




@mcp.tool()
def align_to_genome(
    sequence: str,
    genome: str = "hg38",
    allow_remote: bool = True
) -> dict:
    """
    Align DNA to a reference genome with minimap2 — PRIMARY tool for genomic
    coordinates AND for species identification.

    The assembly is a parameter, so one call covers both jobs:

      genome="hg38"   targeted alignment, returns 'coordinate' as chrN:start-end
      genome="auto"   scans every local genome and identifies the species

    Locally indexed assemblies (2-20s): hg38 human, mm39 mouse, rn7 rat,
    bosTau9 cow, galGal6 chicken, xenTro10 frog, danRer11 zebrafish, dm6 fly,
    ce11 worm, sacCer3 yeast. For any other assembly, falls back to NCBI BLAST
    restricted to that organism (minutes) unless allow_remote=false — that is
    the only remote multi-species aligner still working, since UCSC BLAT is
    Cloudflare-blocked and neither Ensembl nor EBI offers query alignment
    against genomes.

    Species identification requires >=90% identity AND >=40% query coverage, and
    reports failure rather than naming a species on noise — low-identity ties
    across several genomes mean no real match, not a weak one. Scored 199/200 on
    GeneTuring's multi-species set.

    For a targeted alignment, 'ambiguous' is set when the sequence maps equally
    well to several loci (repeats, segmental duplications) and 'equivalent_loci'
    lists them — report the ambiguity rather than a single coordinate.

    Args:
        sequence: DNA sequence (minimum 20bp, ATGCN characters)
        genome: UCSC assembly name, or 'auto' to identify the species
        allow_remote: Fall back to NCBI BLAST for un-indexed assemblies

    Returns:
        For an assembly: 'coordinate', 'identity_pct', 'hits'.
        For genome='auto': 'best_match_common', 'best_match_scientific',
        'best_identity_pct', 'all_matches'.
    """
    result = minimap2_tool.execute(
        sequence=sequence, genome=genome, allow_remote=allow_remote
    )
    return {"success": result.success, "data": result.data,
            "error": result.error, "metadata": result.metadata}


# The two names below are thin aliases kept for backwards compatibility:
# benchmark/04_geneturing/scripts/run_benchmark.py hardcodes them in six
# per-category prompt strings, and that benchmark's reported score (0.750) was
# produced with those names. They delegate to align_to_genome so there is only
# one implementation, and can be deleted once run_benchmark.py is updated and
# GeneTuring re-run.

@mcp.tool()
def align_to_human_genome(sequence: str) -> dict:
    """
    Align a DNA sequence to the human genome (hg38) using LOCAL minimap2.

    DEPRECATED ALIAS for align_to_genome(sequence, genome="hg38"). Prefer
    align_to_genome, which handles every assembly through one interface.

    Args:
        sequence: DNA sequence (minimum 20bp, ATGCN characters)

    Returns:
        Dictionary with 'coordinate' (e.g., 'chr8:7081648-7081782') and 'hits'
    """
    return align_to_genome(sequence=sequence, genome="hg38", allow_remote=False)


@mcp.tool()
def identify_species_local(sequence: str) -> dict:
    """
    Identify the species of a DNA sequence using LOCAL minimap2 alignment.

    DEPRECATED ALIAS for align_to_genome(sequence, genome="auto"). Prefer
    align_to_genome, which handles targeted alignment and species ID through
    one interface.

    Args:
        sequence: DNA sequence (minimum 20bp, ATGCN characters)

    Returns:
        Dictionary with 'best_match_common' (e.g., 'worm'), 'best_match_scientific',
        'best_identity_pct', and 'all_matches'
    """
    return align_to_genome(sequence=sequence, genome="auto", allow_remote=False)


@mcp.tool()
def mmseqs_nucleotide(
    sequence: str,
    evalue: float = 10.0,
    max_hits: int = 10
) -> dict:
    """
    FAST nucleotide search using MMseqs2 via 6-frame translation (PRIMARY TOOL - use this first!).

    ~100x faster than BLAST (1-10 seconds vs 4-6 minutes). Translates DNA in all 6 reading
    frames and searches against Swiss-Prot protein database for rapid gene identification.

    IMPORTANT: Use this as the PRIMARY tool for DNA/RNA homology searches.
    Only use blast_nucleotide when:
    - The sequence is non-coding RNA or regulatory DNA
    - You specifically need nucleotide-level alignment
    - You need to identify splice variants or UTRs
    - MMseqs2 returns no hits

    Args:
        sequence: Nucleotide sequence (DNA or RNA, ATGCUN characters)
        evalue: E-value threshold for significance (default 10.0)
        max_hits: Maximum number of hits to return (default 10)

    Returns:
        Dictionary with hits from all reading frames, including accession, description, e_value, identity
    """
    result = mmseqs_nt_tool.execute(
        sequence=sequence,
        evalue_threshold=evalue,
        max_hits=max_hits
    )
    return result.to_dict() if hasattr(result, 'to_dict') else {"success": result.success, "data": result.data, "error": result.error}


@mcp.tool()
def mmseqs_protein(
    sequence: str,
    evalue: float = 10.0,
    max_hits: int = 10,
    database: Optional[str] = None
) -> dict:
    """
    FAST protein search using MMseqs2 against ONE named local database.

    ~100x faster than BLAST (1-10s). Prefer search_homologs for general
    "does this have homologs" questions — it runs this tool across every local
    database in escalating order and falls back to BLAST/TrEMBL automatically.
    Use mmseqs_protein directly when you want one specific database.

    Args:
        sequence: Protein sequence (standard amino acids)
        evalue: E-value threshold for significance (default 10.0)
        max_hits: Maximum number of hits to return (default 10)
        database: Which local database to search —
                  swissprot (curated, default; thin on non-model organisms),
                  uniref50 (broad clustered UniProtKB; best for marine and
                  invertebrate queries), gtdb (bacterial/archaeal proteomes),
                  swissprot_2023 (frozen CAFA benchmark snapshot, release 2023_03),
                  swissprot_2023_01 (release 2023_01, before the 2023-03-01 cutoff).
                  Omit to use the default Swiss-Prot release.

    Returns:
        Dictionary with homology hits including accession, description, e_value, identity, coverage
    """
    result = mmseqs_protein_tool.execute(
        sequence=sequence,
        evalue_threshold=evalue,
        max_hits=max_hits,
        database=database
    )
    return result.to_dict() if hasattr(result, 'to_dict') else {"success": result.success, "data": result.data, "error": result.error}


@mcp.tool()
def blast_nucleotide(
    sequence: str,
    database: str = "nt",
    evalue: float = 10.0,
    max_hits: int = 10,
    entrez_query: str = "",
) -> dict:
    """
    Comprehensive BLAST search for nucleotide sequence similarity (SECONDARY TOOL).

    Search a DNA or RNA sequence against NCBI nucleotide databases (nt, refseq_genomic)
    to find homologous sequences. Takes 4-6 minutes - use mmseqs_nucleotide first for faster results.
    Returns hit coordinates (hit_from, hit_to) useful for genomic coordinate extraction.

    Use this tool when:
    - The sequence is non-coding RNA or regulatory DNA
    - You specifically need nucleotide-level alignment
    - You need to identify splice variants or UTRs
    - mmseqs_nucleotide returns no hits

    Args:
        sequence: Nucleotide sequence (ATGCN characters)
        database: BLAST database to search (nt, refseq_genomic)
        evalue: E-value threshold for significance (default 10.0)
        max_hits: Maximum number of hits to return (default 10)
        entrez_query: Restrict search to organism/subset (e.g. 'Homo sapiens[Organism]'
                      for human-only; greatly speeds up alignment)

    Returns:
        Dictionary with BLAST hits, alignments, scores, and hit_from/hit_to coordinates
    """
    result = blast_nt_tool.execute(
        sequence=sequence,
        database=database,
        evalue_threshold=evalue,
        max_hits=max_hits,
        entrez_query=entrez_query,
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
def blast_protein(
    sequence: str,
    database: str = "nr",
    evalue: float = 10.0,
    max_hits: int = 10,
    organism: Optional[str] = None
) -> dict:
    """
    Comprehensive BLAST search for protein sequence similarity (SECONDARY TOOL).

    Search a protein sequence against NCBI protein databases (nr, swissprot, pdb)
    to find homologous sequences. Takes several minutes - use mmseqs_protein first.

    Use this tool when you need:
    - Comprehensive coverage across all databases
    - Specific BLAST database (nr, swissprot, pdb)
    - Organism-specific filtering
    - mmseqs_protein returns insufficient hits

    Args:
        sequence: Protein sequence (standard amino acids)
        database: BLAST database to search (nr, swissprot, pdb, refseq_protein)
        evalue: E-value threshold for significance (default 10.0)
        max_hits: Maximum number of hits to return (default 10)
        organism: Optional organism filter (e.g., 'Homo sapiens')

    Returns:
        Dictionary with BLAST hits, alignments, and scores
    """
    result = blast_protein_tool.execute(
        sequence=sequence,
        database=database,
        evalue_threshold=evalue,
        max_hits=max_hits,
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
def trembl_uniref_search(
    sequence: str,
    database: str = "uniprotkb_trembl",
    evalue: float = 0.001,
    max_hits: int = 10,
) -> dict:
    """
    Remote protein search against UniProtKB/TrEMBL or UniRef via EBI (FALLBACK TOOL).

    Use this when mmseqs_protein (local Swiss-Prot) returns zero or only marginal
    hits. Swiss-Prot is manually curated but has sparse coverage for non-model
    organisms (e.g. cnidarians, other invertebrates); TrEMBL is unreviewed but far
    larger and taxonomically broader. Asynchronous EBI job (submit/poll/fetch) --
    typically 30-150s, longer than mmseqs_protein or even blast_protein.

    Args:
        sequence: Protein sequence (standard amino acids)
        database: uniprotkb_trembl (broadest, default), uniprotkb (SwissProt+TrEMBL),
                  uniref90/uniref50/uniref100 (clustered, less redundant)
        evalue: E-value threshold for significance (default 0.001)
        max_hits: Maximum number of hits to return (default 10)

    Returns:
        Dictionary with hits including accession, organism, gene name, e-value, identity
    """
    result = trembl_uniref_tool.execute(
        sequence=sequence,
        database=database,
        evalue_threshold=evalue,
        max_hits=max_hits,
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
def identify_species(
    sequence: str,
    database: str = "auto",
    max_predictions: int = 5
) -> dict:
    """
    Fast species identification using intelligent BLAST-based approach.

    Automatically selects optimal database (16S rRNA for bacteria, RefSeq for others)
    and always provides consensus-based confidence scoring (ranks species by how many
    independent hits support them, weighted by identity). No large local database required.

    Args:
        sequence: DNA sequence for species identification
        database: Database selection ('auto', '16S_ribosomal_RNA', 'refseq_genomic')
        max_predictions: Maximum number of species predictions (default 5)

    Returns:
        Dictionary with species predictions, confidence scores, and taxonomy
    """
    result = species_id_tool.execute(
        sequence=sequence,
        database=database,
        max_predictions=max_predictions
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
def blast_species_id(
    sequence: str,
    database: str = "nt",
    organism_filter: Optional[str] = None,
    max_hits: int = 10
) -> dict:
    """
    Species identification using direct BLAST search.

    Alternative to identify_species for users who want direct control over
    BLAST parameters. Returns raw BLAST hits with organism information.

    Args:
        sequence: DNA sequence for species identification
        database: BLAST database (nt, refseq_genomic, 16S_ribosomal_RNA)
        organism_filter: Optional taxonomic filter (e.g., 'bacteria', 'vertebrata'); passed
                          to NCBI as an Entrez organism query (see blast_nucleotide's entrez_query)
        max_hits: Maximum number of BLAST hits (default 10)

    Returns:
        Dictionary with BLAST hits and organism information
    """
    result = blast_nt_tool.execute(
        sequence=sequence,
        database=database,
        entrez_query=f"{organism_filter}[Organism]" if organism_filter else "",
        max_hits=max_hits,
        evalue_threshold=1e-5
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
