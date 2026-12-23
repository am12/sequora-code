"""
Literature & Utilities MCP Server

Provides tools for literature search, visualization, and reporting:
- search_pubmed: PubMed literature search
- search_pmc: PMC full-text articles
- search_variant_literature: papers + sentences mentioning one amino-acid substitution
- search_biorxiv: bioRxiv preprints
- create_expression_heatmap: Expression heatmap visualization
- create_sequence_logo: Sequence logo visualization
- create_go_enrichment_plot: GO enrichment bar plot
- create_phylogenetic_tree: Phylogenetic tree visualization
- create_plot: Generic seaborn plotting
- generate_report: Automated report generation

Supporting tools for documentation and visualization.

Execution: api_only
"""

import sys
import os
import tempfile

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from mcp.server.fastmcp import FastMCP
from typing import Optional, List, Dict, Any
from sequora_mcp import __version__

# Import tool implementations
from sequora_mcp.tools.literature_tools import SearchPubMedTool
from sequora_mcp.tools.pmc_tools import PMCSearchTool
from sequora_mcp.tools.variant_literature_tools import VariantLiteratureTool

try:
    from sequora_mcp.tools.biorxiv_tools import BioRxivSearchTool
except ImportError:
    BioRxivSearchTool = None

from sequora_mcp.tools.visualization_tools import (
    ExpressionHeatmapTool,
    SequenceLogoTool,
    GOEnrichmentPlotTool,
    PhylogeneticTreeTool,
    GenericPlotTool
)
from sequora_mcp.tools.report_tools import ReportWriterTool

# Initialize FastMCP server
mcp = FastMCP("literature-utilities")
mcp._mcp_server.version = __version__

# Initialize tools
pubmed_tool = SearchPubMedTool()
pmc_tool = PMCSearchTool()
variant_lit_tool = VariantLiteratureTool()
biorxiv_tool = BioRxivSearchTool() if BioRxivSearchTool else None
heatmap_tool = ExpressionHeatmapTool()
logo_tool = SequenceLogoTool()
go_plot_tool = GOEnrichmentPlotTool()
tree_tool = PhylogeneticTreeTool()
plot_tool = GenericPlotTool()
report_tool = ReportWriterTool()


def _output_path(output_file: Optional[str], suffix: str) -> str:
    if output_file:
        return output_file
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.close()
    return tmp.name


@mcp.tool()
def search_pubmed(
    query: str,
    max_results: int = 10,
    date_range: Optional[str] = None,
    sort_by: str = "relevance",
    max_date: Optional[str] = None
) -> dict:
    """
    Search PubMed for biomedical literature.

    PubMed contains over 35 million citations for biomedical literature from
    MEDLINE, life science journals, and online books.

    Execution Mode: api_only

    Args:
        query: Search query (keywords, gene names, disease terms, etc.)
        max_results: Maximum number of results (default 10)
        date_range: DEPRECATED, ignored. Use max_date for a real date ceiling.
        sort_by: Sort order - 'relevance', 'date', 'citations'
        max_date: Publication-date ceiling, 'YYYY/MM/DD'. Enforced server-side by
            NCBI, so later papers are never returned. Set automatically when the
            agent runs under a knowledge cutoff.

    Returns:
        Dictionary with articles including title, abstract, authors, and PMID
    """
    # Map sort_by values to the format expected by the tool
    sort_map = {
        "relevance": "relevance",
        "date": "date",
        "citations": "relevance",  # citations not directly supported, use relevance
        "first_author": "first_author"
    }
    sort_param = sort_map.get(sort_by, "relevance")

    # `date_range` was historically accepted and silently ignored. It is kept only so
    # existing callers don't break; `max_date` is the parameter that actually filters.
    result = pubmed_tool.execute(
        query=query,
        max_results=max_results,
        sort=sort_param,
        max_date=max_date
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
def search_pmc(
    query: str,
    max_results: int = 10,
    open_access_only: bool = True
) -> dict:
    """
    Search PubMed Central (PMC) for full-text articles.

    PMC is a free archive of biomedical and life sciences journal literature.
    Returns full-text articles with figures and supplementary data.

    Execution Mode: api_only

    Args:
        query: Search query (keywords, topics, etc.)
        max_results: Maximum number of results (default 10)
        open_access_only: Only return open access articles (default true)

    Returns:
        Dictionary with full-text articles, figures, and supplementary materials
    """
    result = pmc_tool.execute(
        query=query,
        max_results=max_results,
        open_access_only=open_access_only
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
def search_variant_literature(
    gene: str,
    variant: str,
    max_papers: int = 6,
    max_date: Optional[str] = None
) -> dict:
    """
    Find papers that mention one specific amino-acid substitution, with the sentences.

    Searches Europe PMC full text for the gene together with every common notation
    of the substitution (K523R, Lys523Arg, p.Lys523Arg, Lys-523-Arg) and returns,
    per paper, the verbatim sentences that mention it -- usually the experimental
    result ("the K523R mutant is not monoubiquitinated", "D422A had no effect on
    binding"). Use this instead of search_pubmed when the question is about one
    variant: free-text PubMed queries for a single substitution usually return
    nothing because the variant is named only in the full text.

    Execution Mode: api_only

    Args:
        gene: Gene symbol, e.g. 'FANCI'
        variant: Protein change, e.g. 'K523R', 'p.Lys523Arg' or 'Lys523Arg'
        max_papers: Maximum papers to return (default 6, max 15)
        max_date: Optional publication-date ceiling, 'YYYY-MM-DD'

    Returns:
        Dictionary with total hits and, per paper, PMID/PMCID, title, year and the
        sentences mentioning the substitution
    """
    result = variant_lit_tool.execute(
        gene=gene, variant=variant, max_papers=max_papers, max_date=max_date
    )
    if result.success:
        return {"success": True, "data": result.data, "metadata": result.metadata}
    return {"success": False, "error": result.error}


@mcp.tool()
def search_biorxiv(
    query: str,
    max_results: int = 10,
    server: str = "biorxiv",
    date_range: Optional[str] = None,
    max_date: Optional[str] = None
) -> dict:
    """
    Search bioRxiv/medRxiv for preprint articles.

    bioRxiv and medRxiv are preprint servers for biology and medicine.
    Access the latest research before peer review publication.

    Execution Mode: api_only

    Args:
        query: Search query (keywords, topics, etc.)
        max_results: Maximum number of results (default 10)
        server: Server to search - 'biorxiv' or 'medrxiv'
        date_range: Date range filter (e.g., '2024-01-01 to 2024-12-31')
        max_date: Posting-date ceiling, 'YYYY-MM-DD'. Preprints posted after this
            are excluded. Set automatically when the agent runs under a knowledge
            cutoff; preprints are the fastest-moving leak channel, so this matters.

    Returns:
        Dictionary with preprints including title, abstract, authors, and DOI
    """
    if not biorxiv_tool:
        return {"success": False, "error": "bioRxiv tool not available (biorxiv_tools module not found)"}

    result = biorxiv_tool.execute(
        query=query,
        max_results=max_results,
        server=server,
        date_range=date_range,
        max_date=max_date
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
def create_expression_heatmap(
    data: Dict[str, Any],
    title: str = "Expression Heatmap",
    output_file: Optional[str] = None,
    colormap: str = "RdBu_r",
    cluster_rows: bool = True,
    cluster_cols: bool = True
) -> dict:
    """
    Create expression heatmap visualization with hierarchical clustering.

    Generates professional publication-quality heatmaps for gene expression,
    protein abundance, or other matrix data.

    Execution Mode: local (matplotlib/seaborn)

    Args:
        data: Expression data as dictionary (genes x samples)
        title: Plot title (default 'Expression Heatmap')
        output_file: Output file path (optional, PNG format)
        colormap: Matplotlib colormap (default 'RdBu_r')
        cluster_rows: Cluster rows (genes) hierarchically (default true)
        cluster_cols: Cluster columns (samples) hierarchically (default true)

    Returns:
        Dictionary with plot file path and clustering results
    """
    result = heatmap_tool.execute(
        expression_data=data,
        title=title,
        output_path=_output_path(output_file, ".png"),
        colormap=colormap,
        cluster_rows=cluster_rows,
        cluster_cols=cluster_cols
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
def create_sequence_logo(
    sequences: List[str],
    title: str = "Sequence Logo",
    output_file: Optional[str] = None,
    sequence_type: str = "dna"
) -> dict:
    """
    Create sequence logo visualization for motif analysis.

    Generates sequence logos showing nucleotide or amino acid conservation
    at each position in aligned sequences.

    Execution Mode: local (logomaker)

    Args:
        sequences: List of aligned sequences
        title: Plot title (default 'Sequence Logo')
        output_file: Output file path (optional, PNG format)
        sequence_type: Sequence type - 'dna', 'rna', or 'protein'

    Returns:
        Dictionary with plot file path and conservation scores
    """
    result = logo_tool.execute(
        sequences=sequences,
        title=title,
        output_path=_output_path(output_file, ".png"),
        logo_type="probability",
        sequence_type=sequence_type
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
def create_go_enrichment_plot(
    go_terms: List[Dict[str, Any]],
    title: str = "GO Enrichment",
    output_file: Optional[str] = None,
    top_n: int = 20
) -> dict:
    """
    Create GO enrichment bar plot visualization.

    Visualizes Gene Ontology enrichment analysis results with p-values
    and fold enrichment.

    Execution Mode: local (matplotlib/seaborn)

    Args:
        go_terms: List of GO terms with p-values and enrichment
        title: Plot title (default 'GO Enrichment')
        output_file: Output file path (optional, PNG format)
        top_n: Number of top terms to show (default 20)

    Returns:
        Dictionary with plot file path
    """
    normalized_terms = [
        {**term, "term_name": term.get("term_name") or term.get("name") or term.get("term")}
        for term in go_terms
    ]
    result = go_plot_tool.execute(
        go_terms=normalized_terms,
        title=title,
        output_path=_output_path(output_file, ".png"),
        top_n=top_n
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
def create_phylogenetic_tree(
    sequences: Dict[str, str],
    title: str = "Phylogenetic Tree",
    output_file: Optional[str] = None,
    method: str = "neighbor_joining",
    show_branch_lengths: bool = True
) -> dict:
    """
    Create phylogenetic tree visualization.

    Constructs and visualizes phylogenetic trees from aligned sequences
    using various methods.

    Execution Mode: local (Bio.Phylo)

    Args:
        sequences: Dictionary of sequence_id: sequence
        title: Plot title (default 'Phylogenetic Tree')
        output_file: Output file path (optional, PNG format)
        method: Tree construction method - 'neighbor_joining', 'upgma', 'maximum_likelihood'
        show_branch_lengths: Show branch lengths (default true)

    Returns:
        Dictionary with plot file path and tree in Newick format
    """
    # Build a REAL tree from the actual sequence content (pairwise
    # distances + genuine neighbor-joining/UPGMA construction), not a
    # fabricated star topology from the sequence names. See
    # PhylogeneticTreeTool.build_tree_from_sequences for the real
    # inference; 'maximum_likelihood' is refused with a clear error since
    # no ML backend (RAxML/IQ-TREE) is installed in this environment.
    try:
        tree, distance_label = tree_tool.build_tree_from_sequences(sequences, method=method)
    except ValueError as e:
        return {"success": False, "error": str(e)}

    result = tree_tool.execute(
        tree_data=tree,
        title=title,
        output_path=_output_path(output_file, ".png"),
        tree_format="newick",
        show_bootstrap=False,  # distance trees have no bootstrap values to show
        show_branch_lengths=show_branch_lengths,
        method_label=distance_label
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
def create_plot(
    data: Dict[str, Any],
    plot_type: str,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    output_file: Optional[str] = None,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    hue_col: Optional[str] = None,
) -> dict:
    """
    Create generic plots using seaborn/matplotlib.

    Flexible plotting function supporting various plot types: scatter, line,
    bar, box, violin, histogram, etc.

    Execution Mode: local (matplotlib/seaborn)

    Args:
        data: Data dictionary or DataFrame
        plot_type: Plot type - 'scatter', 'line', 'bar', 'box', 'violin', 'hist', etc.
        title: Plot title (optional)
        xlabel: X-axis label (optional)
        ylabel: Y-axis label (optional)
        output_file: Output file path (optional, PNG format)
        x_col: Column to plot on x (defaults to 'x' when data has x/y keys)
        y_col: Column to plot on y (defaults to 'y' when data has x/y keys)
        hue_col: Column to colour series by (optional)

    Returns:
        Dictionary with plot file path
    """
    # Keyword-only extras, named rather than collected: a **kwargs parameter makes
    # FastMCP emit a *required* "kwargs" field, so every ordinary call fails schema
    # validation before reaching this function.
    if isinstance(data, dict) and "x" in data and "y" in data:
        x_col = x_col or "x"
        y_col = y_col or "y"
    result = plot_tool.execute(
        data=data,
        plot_type=plot_type,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        output_path=_output_path(output_file, ".png"),
        x_col=x_col,
        y_col=y_col,
        hue_col=hue_col,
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
def generate_report(
    data: Dict[str, Any],
    template: str = "standard",
    output_file: Optional[str] = None,
    format: str = "html"
) -> dict:
    """
    Generate automated analysis report from results.

    Creates professional HTML or PDF reports from analysis results including
    text, tables, and figures.

    Execution Mode: local (Jinja2 templates)

    Args:
        data: Analysis results and metadata
        template: Report template - 'standard', 'detailed', 'summary'
        output_file: Output file path (optional)
        format: Output format - 'html', 'pdf', 'markdown'

    Returns:
        Dictionary with report file path
    """
    report_type_map = {"standard": "general", "detailed": "general", "summary": "general"}
    # Previously anything but format=="html" got a ".md" temp file created
    # up front (via _output_path), even for format="pdf"/"text" -- which
    # report_tool then renamed via .with_suffix(), leaving an orphaned
    # empty .md file behind. Map every documented format to its real
    # suffix so the file actually created matches what's written.
    format_suffix_map = {"html": ".html", "pdf": ".pdf", "text": ".txt", "markdown": ".md"}
    result = report_tool.execute(
        report_type=report_type_map.get(template, "general"),
        output_path=_output_path(output_file, format_suffix_map.get(format, ".md")),
        title=data.get("title", "Sequora Report"),
        data=data,
        format=format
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
