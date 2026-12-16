"""
Sequora MCP - Model Context Protocol Servers

5 biologically-organized MCP servers for comprehensive bioinformatics analysis
following central dogma: DNA → RNA → Protein → Pathways → Literature/Visualization

Servers:
1. dna-genomic: Genomic sequences, variants, species identification, regulatory elements (10 tools)
2. rna-transcriptomic: RNA analysis and gene expression (3 tools)
3. protein: Protein sequences, structure, function, domains, expression (10 tools)
4. pathway-systems: Biological pathways, disease, drug, and systems analysis (11 tools)
5. literature-auxiliary: Literature search, synthesis, visualization, and reporting (9 tools)

Total: 43 tools across 5 servers

Version History:
- v0.6.0 (current): Adds 10 new Tier 2 & Tier 3 tools for comprehensive gene annotation
  Tier 2 (5 tools):
    - Reactome: Curated biological pathways
    - Protein Atlas: Protein expression and subcellular localization
    - OrthoDB: Orthologous genes across 5000+ species
    - DisGeNET: Gene-disease associations from literature and databases
    - Ensembl Regulatory: Regulatory elements (enhancers, promoters, CTCF, TF binding)
  Tier 3 (5 tools):
    - BioGRID: Genetic and protein interactions
    - OpenTargets: Drug-target associations and tractability
    - PharmGKB: Pharmacogenomics and drug response genetics
    - TFLink: Transcription factor regulatory networks
    - PDB: Experimental protein structures from X-ray, NMR, Cryo-EM

- v0.4.0: Added 5 Tier 1 tools (STRING, GTEx, InterPro, Ensembl, OMIM)
- v0.3.0: Initial release with 28 core tools

Architecture:
- Hybrid execution: API-first with SLURM fallback
- Rate limiting and authentication
- SLURM job management
- fastMCP + stdio transport
- Unified visual identity (seaborn, 300 DPI, colorblind-friendly)
- Modular design for easy tool addition
"""

__version__ = "0.6.0"

from . import execution
from . import middleware
from . import config

# Server module mapping for programmatic access
SERVERS = {
    "dna-genomic": "sequora_mcp.servers.dna_genomic_server",
    "rna-transcriptomic": "sequora_mcp.servers.rna_transcriptomic_server",
    "protein": "sequora_mcp.servers.protein_server",
    "pathway-systems": "sequora_mcp.servers.pathway_systems_server",
    "literature-auxiliary": "sequora_mcp.servers.literature_auxiliary_server",
}

# Tool count per server (v0.6.0)
TOOL_COUNTS = {
    "dna-genomic": 10,          # BLAST, RefSeq, EMBL, JASPAR, ClinVar, species ID (2x), Ensembl, Ensembl Regulatory, TFLink
    "rna-transcriptomic": 3,    # GEO, RNAcentral, GTEx
    "protein": 10,              # BLAST, UniProt, translate, ESMFold, AlphaFold, motifs, GO, InterPro, Protein Atlas, PDB
    "pathway-systems": 11,      # GO (2x), KEGG, STRING, OMIM, Reactome, OrthoDB, DisGeNET, BioGRID, OpenTargets, PharmGKB
    "literature-auxiliary": 9,  # PubMed, PMC, bioRxiv, 5 visualization, report writer
}

__all__ = ["execution", "middleware", "config", "SERVERS", "TOOL_COUNTS"]
