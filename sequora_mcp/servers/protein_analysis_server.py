"""
Protein Function & Structure MCP Server

Provides tools for understanding what proteins do and their 3D structures:
- calculate_protein_properties: BioPython ProtParam physicochemical properties
- search_uniprot: UniProt protein database
- search_go_annotations: Gene Ontology annotations
- retrieve_uniprot_go_terms: Flat propagated GO ID list for a UniProt accession
- search_interpro_domains: InterPro protein domains
- get_residue_context: UniProt site/PTM features + AlphaFold pLDDT at one residue
- hmmer_domain_search: HMMER Pfam domain search
- scan_motifs: InterProScan motif scanning
- esmfold_structure: ESMFold fast structure prediction
- alphafold_structure: AlphaFold 2 structure prediction
- predict_signal_peptide: SignalP 6.0 signal peptide prediction
- predict_transmembrane: TMHMM transmembrane helix prediction
- query_pdb_structures: PDB experimental structures
- foldseek_structure_search: Structural similarity
- search_go_terms: GO term search
- lookup_go_term: GO term lookup
- query_kegg_pathway: KEGG pathway associations
- query_reactome_pathway: Reactome pathway associations
- query_orthodb_orthologs: OrthoDB evolutionary orthologs

Complete protein characterization from sequence to structure to function to evolution.

Execution: Hybrid
"""

import sys
import os
import hashlib

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from mcp.server.fastmcp import FastMCP
from typing import Optional, List
from sequora_mcp import __version__
from sequora_mcp.paths import DATA_DIR

_ESMFOLD_PDB_DIR = DATA_DIR / "esmfold_structures"
_ESMFOLD_PDB_DIR.mkdir(parents=True, exist_ok=True)
_ALPHAFOLD_PDB_DIR = DATA_DIR / "alphafold_structures"
_ALPHAFOLD_PDB_DIR.mkdir(parents=True, exist_ok=True)

# Import tool implementations
from sequora_mcp.tools.database_tools import SearchUniProtTool
from sequora_mcp.tools.go_search_tools import SearchGoAnnotationsTool, RetrieveUniprotGoTermsTool
from sequora_mcp.tools.interpro_tools import InterProDomainTool
from sequora_mcp.tools.residue_context_tools import ResidueContextTool
from sequora_mcp.tools.esm_atlas_tools import (
    ESMAtlasSimilarityTool, ESMSAEFeatureDetailTool, ESMSAEFeaturesTool,
)

try:
    from sequora_mcp.tools.hmmer_tools import HMMERTool
except ImportError:
    HMMERTool = None

from sequora_mcp.tools.motif_tools import ScanMotifsTool

try:
    from sequora_mcp.tools.structure_prediction_tools import ESMFoldTool, AlphaFoldTool, summarize_confidence
except ImportError:
    ESMFoldTool = None
    AlphaFoldTool = None


try:
    from sequora_mcp.tools.openfold_tools import OpenFoldTool
except ImportError:
    OpenFoldTool = None

from sequora_mcp.tools.signalp_tools import SignalPTool
from sequora_mcp.tools.tmhmm_tools import TMMHMTool
from sequora_mcp.tools.pdb_tools import PDBTool

from sequora_mcp.tools.foldseek_tools import FoldseekTool

try:
    from sequora_mcp.tools.go_database_tools import SearchGoTermsTool
except ImportError:
    SearchGoTermsTool = None

from sequora_mcp.tools.database_tools import LookupGoTermTool
from sequora_mcp.tools.kegg_tools import KEGGPathwayTool

try:
    from sequora_mcp.tools.reactome_tools import ReactomePathwayTool
except ImportError:
    ReactomePathwayTool = None

try:
    from sequora_mcp.tools.orthodb_tools import OrthoDBTool
except ImportError:
    OrthoDBTool = None

from sequora_mcp.tools.protparam_tools import ProtParamTool

# Initialize FastMCP server
mcp = FastMCP("protein-analysis")
mcp._mcp_server.version = __version__

# Initialize tools
uniprot_tool = SearchUniProtTool()
go_annotations_tool = SearchGoAnnotationsTool()
retrieve_go_tool = RetrieveUniprotGoTermsTool()
interpro_tool = InterProDomainTool()
residue_context_tool = ResidueContextTool()
esm_sae_tool = ESMSAEFeaturesTool()
esm_similarity_tool = ESMAtlasSimilarityTool()
esm_feature_detail_tool = ESMSAEFeatureDetailTool()
hmmer_tool = HMMERTool() if HMMERTool else None
motif_tool = ScanMotifsTool()
esmfold_tool = ESMFoldTool() if ESMFoldTool else None
alphafold_tool = AlphaFoldTool() if AlphaFoldTool else None
openfold_tool = OpenFoldTool() if OpenFoldTool else None
signalp_tool = SignalPTool()
tmhmm_tool = TMMHMTool()
pdb_tool = PDBTool()
foldseek_tool = FoldseekTool()
search_go_tool = SearchGoTermsTool() if SearchGoTermsTool else None
lookup_go_tool = LookupGoTermTool()
kegg_tool = KEGGPathwayTool()
reactome_tool = ReactomePathwayTool() if ReactomePathwayTool else None
orthodb_tool = OrthoDBTool() if OrthoDBTool else None
protparam_tool = ProtParamTool()


@mcp.tool()
def calculate_protein_properties(sequence: str) -> dict:
    """
    Calculate physicochemical properties of a protein sequence using BioPython ProtParam.

    Computes molecular weight, theoretical pI, amino acid composition, instability index,
    GRAVY (hydropathy), aromaticity, and secondary structure predictions.

    Execution Mode: local_only

    Args:
        sequence: Protein sequence (single-letter amino acid codes)

    Returns:
        Dictionary with physicochemical properties including:
        - molecular_weight: Daltons
        - theoretical_pI: Isoelectric point
        - amino_acid_composition: Percentage of each amino acid
        - instability_index: Stability prediction (>40 = unstable)
        - gravy: Hydropathy index (negative = hydrophilic, positive = hydrophobic)
        - aromaticity: Fraction of aromatic residues (Phe+Trp+Tyr)
        - secondary_structure_fraction: Predicted helix, turn, sheet fractions
    """
    result = protparam_tool.execute(sequence=sequence)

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
def search_uniprot(
    query: str,
    organism: Optional[str] = None,
    reviewed_only: bool = False,
    max_results: int = 10
) -> dict:
    """
    Search UniProtKB for proteins by name, gene, or keyword.

    UniProt provides comprehensive protein sequence and functional annotations.
    Returns protein entries with function, GO terms, and domains.

    Execution Mode: api_only

    Args:
        query: Search query (protein name, gene name, or keyword)
        organism: Optional organism filter (e.g., 'human', 'Homo sapiens', '9606')
        reviewed_only: Only return Swiss-Prot (reviewed) entries
        max_results: Maximum results (default 10)

    Returns:
        Dictionary with protein entries, functions, GO terms, and domains
    """
    result = uniprot_tool.execute(
        query=query,
        organism=organism,
        reviewed_only=reviewed_only,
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
def search_go_annotations(
    protein_id: Optional[str] = None,
    sequence: Optional[str] = None,
    organism: Optional[str] = None
) -> dict:
    """
    Search for Gene Ontology (GO) annotations for a protein.

    Returns GO terms describing molecular function, biological process, and
    cellular component for the query protein.

    Execution Mode: api_only

    Args:
        protein_id: UniProt accession or gene name
        sequence: Protein sequence (if protein_id not provided)
        organism: Organism name (optional filter)

    Returns:
        Dictionary with GO annotations organized by aspect (MF, BP, CC)
    """
    result = go_annotations_tool.execute(
        protein_name=protein_id if protein_id and not protein_id.startswith("P") else None,
        uniprot_id=protein_id if protein_id and protein_id.startswith("P") else None,
        sequence=sequence,
        organism=organism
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
def retrieve_uniprot_go_terms(uniprot_id: str, propagate: bool = True) -> dict:
    """
    Retrieve all GO annotations for a UniProt accession as a flat list of GO IDs.

    When propagate=True (default), the returned list includes all ancestor terms
    via is_a and part_of edges — giving the complete inherited annotation set.
    When propagate=False, only the directly curated UniProt annotations are returned.

    Execution Mode: api_only

    Args:
        uniprot_id: UniProt accession (e.g., 'P04637', 'Q99798', 'P0ABJ6')
        propagate: Expand to ancestor terms (default: True)

    Returns:
        {"uniprot_id": str, "go_terms": [str], "n_direct": int, "n_total": int}
    """
    result = retrieve_go_tool.execute(uniprot_id=uniprot_id, propagate=propagate)
    if result.success:
        return {"success": True, "data": result.data}
    return {"success": False, "error": result.error}


@mcp.tool()
def get_residue_context(
    uniprot_accession: str,
    position: int,
    reference_aa: Optional[str] = None,
    window: int = 5
) -> dict:
    """
    Describe what one residue of a protein does, for judging a substitution there.

    Returns the UniProt features covering the position (active site, binding/metal
    site, modified residue such as a phosphosite or ubiquitination lysine, disulfide,
    domain, motif, region, transmembrane/topological domain, signal peptide),
    annotated functional sites within +/- window residues, secondary structure, and
    the AlphaFold pLDDT at the position (below 50 usually means disordered, where
    substitutions are more often tolerated). Per-substitution records (UniProt
    Mutagenesis / Natural variant) are not returned; read primary experiments with
    search_variant_literature instead.

    Execution Mode: api_only

    Args:
        uniprot_accession: UniProt accession, e.g. 'P04637'
        position: 1-based residue number in the canonical UniProt sequence
        reference_aa: Optional expected residue (one letter); reported as a match/mismatch
        window: Residues on each side to scan for nearby functional sites (default 5)

    Returns:
        Dictionary with the residue, local sequence, features at the position,
        nearby functional sites, secondary structure and AlphaFold pLDDT
    """
    result = residue_context_tool.execute(
        uniprot_accession=uniprot_accession, position=position,
        reference_aa=reference_aa, window=window
    )
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def esm_sae_features(
    sequence: str,
    positions: Optional[List[int]] = None,
    top_k: int = 10
) -> dict:
    """
    What the ESMC protein language model "sees" in this protein, and where.

    An ESMC-6B sparse autoencoder decomposes the model's layer-60 representation
    into 16,384 labelled features (64 active per residue), each with per-residue
    activations. So unlike a domain hit, a label arrives with the residues that
    drive it: 'Walker A P-loop lysine', 'Hydrophobic transmembrane helices',
    'GxSxG catalytic serine loop'.

    Use it for residue-level questions a domain boundary cannot answer -- what
    this exact position does, whether a region is a folded core or a disordered
    tail -- and as an independent evidence channel when homology is thin. It is
    orthogonal to UniProt: features come from learned sequence patterns, so they
    can flag a site that was never curated.

    Coverage: sequences already in the ESM Atlas (UniParc + MGnify, so most
    UniProt/RefSeq/ENA proteins; measured 92-100% of the human and CAFA
    benchmark cohorts, but only ~10% of Liftoff-derived non-model-organism
    proteins). A sequence that is absent returns an error saying so -- it is not
    a statement about the protein.

    Labels are agent-generated hypotheses from large-scale activation patterns,
    not curated annotations: weigh them like a domain-family hit and check
    'reliability'. Pair with get_residue_context (curated UniProt sites) for the
    same position.

    Execution Mode: api_only

    Args:
        sequence: Protein sequence (one-letter codes)
        positions: Optional 1-based residues to describe, e.g. a variant position (max 20)
        top_k: Protein-level features to return (default 10, max 30)

    Returns:
        Top features with their residue regions and summaries; for each requested
        position, the features active there with activation and reliability, plus
        ESMFold2 pLDDT at that residue
    """
    result = esm_sae_tool.execute(sequence=sequence, positions=positions, top_k=top_k)
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def esm_atlas_similarity_search(
    sequence: str,
    top_k: int = 10,
    min_similarity: float = 0.5,
    uncharacterized_only: bool = False
) -> dict:
    """
    Search the ESM Atlas (6.8B proteins) for proteins with a similar ESMC feature profile.

    This is similarity in the language model's learned feature space (cosine
    similarity of SAE profiles), NOT sequence alignment and NOT structural
    superposition. It can therefore relate proteins that MMseqs2/BLAST miss and
    that Foldseek would need a structure for.

    PASS THE COMPLETE SEQUENCE, as the database has it. Similarity is computed
    over the whole sequence, and removing a large fraction of a short protein
    changes the answer: hen lysozyme scores 0.934 against the C-type lysozyme
    family at full length but 0.353 against unrelated clusters with its
    18-residue signal peptide removed (12% of 147 residues), because
    signal/propeptide features then dominate the profile. The same trim costs
    EGFR nothing (24 of 1,210 residues; 0.865 to 0.916). So a low score on a
    short, hand-trimmed or partial sequence is not evidence of novelty.

    Measured on full-length queries (lysozyme, HRAS, EGFR, HBA1, calmodulin),
    the top hit was same-family in 5/5 at similarity 0.87-0.95. Scores below
    ~0.4 are usually generic. Still confirm a family assignment with domain or
    homology evidence; a hit means a similar feature profile, which can also
    reflect shared localisation or architecture rather than shared function.

    Its distinctive use is the opposite direction: uncharacterized_only=True
    finds Atlas clusters with no characterized Pfam domain that nonetheless
    resemble your query, which is a question no sequence-identity search can pose.

    Each top hit carries its cluster's Pfam composition, percent characterized
    and taxonomy, so you can see whether a hit means anything.

    Execution Mode: api_only

    Args:
        sequence: Protein sequence, up to 2,048 residues
        top_k: Hits to return (default 10, max 25)
        min_similarity: Cosine-similarity floor (default 0.5; below ~0.4 hits are usually generic)
        uncharacterized_only: Only clusters with no characterized Pfam domains

    Returns:
        Hits with similarity score, cluster size/Pfam/taxonomy, and the SAE
        features shared across hits
    """
    result = esm_similarity_tool.execute(
        sequence=sequence, top_k=top_k, min_similarity=min_similarity,
        uncharacterized_only=uncharacterized_only,
    )
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def esm_sae_feature_detail(feature_index: int) -> dict:
    """
    Explain one ESMC SAE feature (0-16383) returned by esm_sae_features.

    Use when a feature label is suggestive but ambiguous and the claim depends on
    what it really represents: returns the full description, where and how it
    activates, its category, exemplar protein families, how many UniRef90
    proteins carry it (a rare feature is more informative than a ubiquitous one),
    the top Swiss-Prot proteins that activate it, and related features.

    Execution Mode: api_only

    Args:
        feature_index: Feature number from esm_sae_features output

    Returns:
        Feature description, activation pattern, exemplar families and top activators
    """
    result = esm_feature_detail_tool.execute(feature_index=feature_index)
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def search_interpro_domains(
    protein_id: Optional[str] = None,
    sequence: Optional[str] = None,
    include_go: bool = True,
    include_pathways: bool = True
) -> dict:
    """
    Search InterPro database for protein domains, families, and functional sites.

    InterPro integrates Pfam, SMART, PROSITE, PANTHER, and other protein
    signature databases for comprehensive functional annotation.

    Execution Mode: api_only

    Args:
        protein_id: UniProt accession or ID
        sequence: Protein sequence (alternative to protein_id)
        include_go: Include GO term associations (default: true)
        include_pathways: Include pathway information (default: true)

    Returns:
        Dictionary with domains, families, sites, and functional annotations
    """
    result = interpro_tool.execute(
        protein_id=protein_id,
        sequence=sequence,
        include_go=include_go,
        include_pathways=include_pathways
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
def hmmer_domain_search(
    sequence: str,
    database: str = "pfam",
    evalue_threshold: float = 0.01,
    max_hits: int = 50
) -> dict:
    """
    Search for protein domains using HMMER against Pfam and other HMM databases.

    HMMER provides sensitive protein domain detection using profile hidden Markov models.

    Execution Mode: hybrid (API or local HMMER)

    Args:
        sequence: Protein sequence
        database: HMM database - 'pfam', 'tigrfam', 'gene3d'
        evalue_threshold: E-value cutoff (default 0.01)
        max_hits: Maximum number of hits to return (default 50)

    Returns:
        Dictionary with domain hits, alignments, and functional annotations
    """
    if not hmmer_tool:
        return {"success": False, "error": "HMMER tool not available (hmmer_tools module not found)"}
    result = hmmer_tool.execute(
        sequence=sequence,
        database=database,
        evalue_threshold=evalue_threshold,
        max_hits=max_hits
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
def scan_motifs(
    sequence: str,
    scan_type: str = "comprehensive"
) -> dict:
    """
    Scan protein sequence for functional motifs and post-translational modifications.

    Uses InterProScan to detect conserved motifs, active sites, binding sites,
    and PTM sites.

    Execution Mode: hybrid (API or local InterProScan)

    Args:
        sequence: Protein sequence
        scan_type: Scan type - 'comprehensive' (all databases) or 'fast' (Pfam only)

    Returns:
        Dictionary with motifs, sites, and functional predictions
    """
    result = motif_tool.execute(
        sequence=sequence,
        scan_type=scan_type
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
def esmfold_structure(
    sequence: str,
    database: str = "pdb100"
) -> dict:
    """
    Predict a structure with ESMFold2 and search it against known structures with Foldseek.

    Two things no sequence-level tool gives you, in seconds and with no MSA:

    1. Is this region actually folded? Per-residue pLDDT plus explicit
       likely-disordered segments and a secondary-structure string. A domain
       call over a pLDDT<50 stretch is a weak claim; a catalytic-site claim in a
       confidently folded core is a strong one. pTM reports the global fold.
    2. What does it look like? Foldseek returns structural homologs with
       TM-scores, which can identify a protein whose sequence homology is too
       remote for MMseqs2/BLAST to resolve -- the standard remote-homology case.

    Worth calling when: homology searches came back thin or ambiguous; the
    question is whether a residue/region is structured; or a fold-level
    assignment would change the annotation. Not worth calling when a confident
    close homolog already answers the question.

    Up to 700 residues. For a longer protein, locate the domain first
    (hmmer_domain_search / search_interpro_domains) and fold that subsequence.
    The raw PDB is written to disk rather than returned, since it is far too
    large to read; pdb_path points at it.

    Args:
        sequence: Protein sequence, up to 700 residues
        database: Foldseek database (pdb100, afdb50, afdb-swissprot, afdb-proteome)

    Returns:
        pTM, per-residue pLDDT summary with disordered regions, secondary
        structure, pdb_path, and Foldseek structural hits
    """
    # Check if ESMFold is available
    if not esmfold_tool:
        return {"success": False, "error": "ESMFold tool not available (structure_prediction_tools module not found)"}

    # Step 1: Predict structure
    fold_result = esmfold_tool.execute(sequence=sequence)
    if not fold_result.success:
        return {"success": False, "error": fold_result.error}

    pdb_content = fold_result.data.get("pdb_structure", "")
    mean_plddt = fold_result.data.get("mean_plddt", 0.0)

    # Step 2: Save PDB to file (do NOT return raw content — too large)
    seq_hash = hashlib.md5(sequence.encode()).hexdigest()[:12]
    pdb_path = _ESMFOLD_PDB_DIR / f"{seq_hash}.pdb"
    pdb_path.write_text(pdb_content)

    # Step 3: Run Foldseek structural search
    foldseek_result = foldseek_tool.execute(pdb_content=pdb_content, database=database, max_hits=5)

    # Standard {success, data, metadata} envelope -- every other tool in every
    # server returns this shape, and consumers (e.g. extract_structure_metrics.py)
    # read result['data']['mean_plddt']. This function used to return its fields
    # flat at the top level with no 'data' key at all, so those consumers saw an
    # empty result from an otherwise-successful fold+search (caught in the
    # otherwise an otherwise-successful fold+search reports success with data={}.
    data = {
        "mean_plddt": mean_plddt,
        "sequence_length": len(sequence),
        "pdb_path": str(pdb_path),
        "method": fold_result.data.get("method", "ESMFold"),
    }
    # Residue-level detail from the fold. Without these the tool reported only a
    # single mean pLDDT, which says nothing about WHERE the model is confident --
    # the part an annotation decision actually turns on.
    for key in ("ptm", "ptm_interpretation", "confidence", "secondary_structure", "warning"):
        if fold_result.data.get(key) is not None:
            data[key] = fold_result.data[key]
    if foldseek_result.success:
        hits = foldseek_result.data.get("hits", [])
        data["foldseek_hits"] = hits
        data["foldseek_database"] = database
        data["num_structural_homologs"] = len(hits)
    else:
        data["foldseek_error"] = foldseek_result.error
        data["num_structural_homologs"] = 0

    return {
        "success": True,
        "data": data,
        "metadata": {"tool": "esmfold+foldseek", "foldseek_database": database},
    }


@mcp.tool()
def alphafold_structure(
    sequence: str,
    model_preset: str = "monomer",
    uniprot_id: Optional[str] = None
) -> dict:
    """
    High-accuracy protein structure prediction using AlphaFold.

    Retrieves a precomputed AlphaFold structure when possible and falls back to
    local execution if available. Public parameters match AlphaFoldTool so the
    agent sees the callable signature that the backend actually supports.

    Args:
        sequence: Protein sequence
        model_preset: AlphaFold preset to use for fallback execution
        uniprot_id: Optional UniProt accession for direct retrieval

    Returns:
        pdb_path to the structure on disk, a pLDDT summary with likely disordered regions, and model metadata
    """
    if not alphafold_tool:
        return {"success": False, "error": "AlphaFold tool not available (structure_prediction_tools module not found)"}

    result = alphafold_tool.execute(
        sequence=sequence,
        model_preset=model_preset,
        uniprot_id=uniprot_id
    )

    if result.success:
        # The raw PDB (~580k characters for an 893-residue protein) is past the
        # CLI's tool-output limit, so the agent never saw any of this result.
        # Write it to disk and summarize pLDDT, as esmfold_structure does.
        data = dict(result.data)
        pdb_content = data.pop("pdb_structure", None)
        if pdb_content:
            name = data.get("uniprot_id") or hashlib.md5(sequence.encode()).hexdigest()[:12]
            pdb_path = _ALPHAFOLD_PDB_DIR / f"{name}.pdb"
            pdb_path.write_text(pdb_content)
            data["pdb_path"] = str(pdb_path)
        plddt = data.pop("plddt_scores", None)
        if plddt:
            data["confidence"] = summarize_confidence(plddt)
        return {
            "success": True,
            "data": data,
            "metadata": result.metadata
        }
    else:
        return {
            "success": False,
            "error": result.error
        }



@mcp.tool()
def openfold_structure(
    sequence: str,
    model_preset: str = "model_1_ptm",
    msa_mode: str = "colabfold",
    execution: str = "auto"
) -> dict:
    """
    Predict a structure by running AlphaFold2 inference locally via OpenFold.

    This is the accurate-but-slow option, and the only one that runs real AF2
    inference on an MSA here rather than retrieving a precomputed model. Choose
    between the three structure tools like this:

      alphafold_structure  FIRST if the sequence is likely in AlphaFold DB
                           (any well-known natural protein) -- instant lookup
      esmfold_structure    when speed matters: seconds, single-sequence, and it
                           chains straight into a Foldseek homolog search
      openfold_structure   when accuracy matters for a sequence NOT in AFDB --
                           designed/engineered proteins, non-model organisms

    Execution Mode: GPU SLURM job preferred, in-process CPU fallback (<=300 aa)

    PRIVACY: with msa_mode='colabfold' (the default) the query sequence is sent
    to ColabFold's external MMseqs2 service to build the alignment, i.e. off
    this cluster to a third party. Use msa_mode='single_sequence' to keep the
    sequence local, at a substantial accuracy cost.

    Args:
        sequence: Protein sequence (single-letter amino acids)
        model_preset: AF2 model - model_1, model_1_ptm (default), model_2_ptm,
                      model_3_ptm. The _ptm variants also return PAE and pTM.
        msa_mode: 'colabfold' (accurate, sends sequence off-cluster) or
                  'single_sequence' (local only, much less accurate)
        execution: 'auto' (GPU job, CPU fallback), 'gpu', or 'cpu'

    Returns:
        Dictionary with mean_plddt, plddt_scores, pdb_path, msa_depth,
        and (for _ptm models) mean_pae and predicted_tm_score
    """
    if not openfold_tool:
        return {"success": False, "error": "OpenFold tool not available (openfold_tools module not found)"}

    result = openfold_tool.execute(
        sequence=sequence,
        model_preset=model_preset,
        msa_mode=msa_mode,
        execution=execution
    )

    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


_SIGNALP_ORGANISM_ALIASES = {
    "gram_positive": "gram+",
    "gram-positive": "gram+",
    "grampositive": "gram+",
    "gram_negative": "gram-",
    "gram-negative": "gram-",
    "gramnegative": "gram-",
}


@mcp.tool()
def predict_signal_peptide(
    sequence: str,
    organism: str = "eukarya"
) -> dict:
    """
    Predict signal peptides and cleavage sites using SignalP 6.0.

    SignalP predicts secretion signal peptides and their cleavage positions.
    Supports Sec/SPI, Sec/SPII (lipoprotein), Tat/SPI, Tat/SPII, and pilin signals.

    Execution Mode: hybrid (API or local SignalP)

    Args:
        sequence: Protein sequence
        organism: Organism type - 'eukarya', 'archaea', 'gram+' (or 'gram_positive'),
            'gram-' (or 'gram_negative')

    Returns:
        Dictionary with signal peptide prediction, type, and cleavage site position
    """
    # SignalPTool.real_execute() declares its organism kwarg as `organism`
    # (values eukarya/gram+/gram-/archaea). This wrapper used to send
    # `organism_type=`, which real_execute's **kwargs silently swallowed --
    # every call ran with the "eukarya" default no matter what was
    # requested. Also normalize the friendlier gram_positive/gram_negative
    # spelling this docstring advertises into the tool's actual gram+/gram-.
    normalized_organism = _SIGNALP_ORGANISM_ALIASES.get(organism.strip().lower(), organism)

    result = signalp_tool.execute(
        sequence=sequence,
        organism=normalized_organism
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
def predict_transmembrane(
    sequence: str
) -> dict:
    """
    Predict transmembrane helices using TMHMM 2.0.

    TMHMM predicts transmembrane topology including number of helices,
    their positions, and inside/outside orientation.

    Execution Mode: hybrid (API or local TMHMM)

    Args:
        sequence: Protein sequence

    Returns:
        Dictionary with TM helix predictions, topology, and membrane orientation
    """
    result = tmhmm_tool.execute(
        sequence=sequence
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
def query_pdb_structures(
    query: Optional[str] = None,
    pdb_id: Optional[str] = None,
    max_results: int = 10
) -> dict:
    """
    Query Protein Data Bank (PDB) for experimental protein structures.

    Search the PDB for experimentally determined structures (X-ray, NMR, cryo-EM).
    Returns structure metadata, resolution, and experimental details.

    Execution Mode: api_only

    Args:
        query: Exact gene symbol of the source organism's gene (e.g. 'MVP', 'TP53');
            protein names and free text return no hits
        pdb_id: Specific PDB ID (e.g., 1ABC)
        max_results: Maximum number of results (default 10)

    Returns:
        Dictionary with PDB entries, resolution, method, and structure quality metrics
    """
    # PDBTool.real_execute()/_async_query() takes the gene/protein search term
    # as `gene_name`, not `query` -- passing `query=` here used to be silently
    # absorbed by _async_query's **kwargs, leaving gene_name=None and making
    # the tool's documented primary use case (search by gene name) always
    # fail with "Either gene_name or pdb_id must be provided".
    result = pdb_tool.execute(
        gene_name=query,
        pdb_id=pdb_id,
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
def foldseek_structure_search(
    sequence: Optional[str] = None,
    pdb_file: Optional[str] = None,
    database: str = "pdb100",
    max_hits: int = 10,
    sensitivity: float = 7.5,
    evalue_threshold: float = 0.001
) -> dict:
    """
    Ultra-fast structural similarity search using Foldseek.

    Foldseek enables fast and sensitive comparisons of large structure sets.
    ~1000x faster than traditional structural alignment while maintaining high sensitivity.

    Execution Mode: hybrid (local Foldseek)

    Args:
        sequence: Protein sequence (predicts structure first via ESMFold)
        pdb_file: Path to PDB file (direct structural search)
        database: Structure database to search - 'pdb100', 'afdb50', 'afdb-swissprot',
            or 'afdb-proteome' (these are the only names FoldseekTool/the hosted
            search.foldseek.com API accept; a bare 'pdb'/'afdb' used to be
            silently substituted with a different database with no warning)
        max_hits: Maximum number of hits to return (default 10)
        sensitivity: Search sensitivity (1.0-10.0, default 7.5, higher = more sensitive but slower).
            Only takes effect for local foldseek execution -- the hosted web API has no
            equivalent tuning knob.
        evalue_threshold: E-value threshold for reporting hits (default 0.001)

    Returns:
        Dictionary with structural matches including probability-based confidence
        ("tmscore"), percent identity, bit score, and query/target alignment ranges
    """
    result = foldseek_tool.execute(
        sequence=sequence,
        pdb_file=pdb_file,
        database=database,
        max_hits=max_hits,
        sensitivity=sensitivity,
        evalue_threshold=evalue_threshold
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
def search_go_terms(
    query: str,
    aspect: Optional[str] = None,
    max_results: int = 20
) -> dict:
    """
    Search Gene Ontology (GO) terms by keyword or description.

    Search the GO database for terms matching your query. Returns GO IDs,
    definitions, and hierarchy information.

    Execution Mode: api_only

    Args:
        query: Search query (keyword or description)
        aspect: GO aspect filter - 'molecular_function', 'biological_process', 'cellular_component'
        max_results: Maximum number of results (default 20)

    Returns:
        Dictionary with matching GO terms, definitions, and relationships
    """
    if not search_go_tool:
        return {"success": False, "error": "GO search tool not available (go_database_tools module not found)"}

    result = search_go_tool.execute(
        query=query,
        aspect=aspect,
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
def lookup_go_term(
    go_id: str,
    include_ancestors: bool = True,
    include_descendants: bool = False
) -> dict:
    """
    Look up detailed information for a specific GO term.

    Retrieve complete information about a GO term including definition,
    synonyms, and hierarchical relationships.

    Execution Mode: api_only

    Args:
        go_id: GO identifier (e.g., 'GO:0006915')
        include_ancestors: Include parent terms in hierarchy (default true)
        include_descendants: Include child terms in hierarchy (default false)

    Returns:
        Dictionary with GO term details, definition, and hierarchy
    """
    # LookupGoTermTool does not currently support ancestor/descendant expansion.
    result = lookup_go_tool.execute(go_id=go_id)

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
def query_kegg_pathway(
    gene_id: Optional[str] = None,
    pathway_id: Optional[str] = None,
    organism: str = "hsa"
) -> dict:
    """
    Query KEGG for metabolic and signaling pathway information.

    KEGG (Kyoto Encyclopedia of Genes and Genomes) provides comprehensive
    pathway maps for metabolism, signaling, and cellular processes.

    Execution Mode: api_only

    Args:
        gene_id: Gene identifier (e.g., 'BRCA1', 'hsa:672')
        pathway_id: KEGG pathway ID (e.g., 'hsa04110')
        organism: KEGG organism code (default 'hsa' for human)

    Returns:
        Dictionary with pathway associations, genes, and pathway maps
    """
    result = kegg_tool.execute(
        gene_name=gene_id,
        pathway_id=pathway_id,
        organism=organism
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
def query_reactome_pathway(
    gene_name: Optional[str] = None,
    pathway_id: Optional[str] = None,
    species: str = "Homo sapiens"
) -> dict:
    """
    Query Reactome for biological pathway annotations.

    Reactome provides manually curated pathway data covering human biology
    and model organisms.

    Execution Mode: api_only

    Args:
        gene_name: Gene symbol (e.g., 'TP53')
        pathway_id: Reactome pathway ID (e.g., 'R-HSA-109581')
        species: Species name (default 'Homo sapiens')

    Returns:
        Dictionary with pathway associations, reactions, and hierarchical organization
    """
    if not reactome_tool:
        return {"success": False, "error": "Reactome tool not available (reactome_tools module not found)"}
    result = reactome_tool.execute(
        gene_name=gene_name,
        pathway_id=pathway_id,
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
def query_orthodb_orthologs(
    gene_id: Optional[str] = None,
    species: Optional[str] = None,
    level: str = "vertebrates"
) -> dict:
    """
    Query OrthoDB for evolutionary orthologs and gene phylogeny.

    OrthoDB provides comprehensive orthology relationships across species
    enabling evolutionary and comparative genomics analysis.

    Execution Mode: api_only

    Args:
        gene_id: Gene identifier or protein accession
        species: Species name or taxonomy ID
        level: Taxonomic level - 'vertebrates', 'metazoa', 'eukaryota', etc.

    Returns:
        Dictionary with ortholog groups, species distribution, and evolutionary conservation
    """
    if not orthodb_tool:
        return {"success": False, "error": "OrthoDB tool not available (orthodb_tools module not found)"}

    result = orthodb_tool.execute(
        gene_id=gene_id,
        species=species,
        level=level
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
