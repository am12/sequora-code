"""
Biological Visualization Tools

Creates publication-quality visualizations for bioinformatics data following
clean, minimal design principles with seaborn and matplotlib.

Design Philosophy:
- One plot per file
- Clean, minimal aesthetics (no clutter)
- 300 DPI PNG format
- Colorblind-friendly palettes
- Separate captions file
- Seaborn preferred for statistical plots
"""

import os
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from datetime import datetime

from .base import BioinformaticsTool, ToolResult


# Sequora unified visual identity
SEQUORA_STYLE = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Open Sans', 'DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.titleweight': 'normal',
    'axes.labelsize': 12,
    'axes.labelweight': 'normal',
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'legend.frameon': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.2,
    'grid.linestyle': '-',
    'grid.linewidth': 0.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
}

# Colorblind-friendly palettes
SEQUORA_COLORS = {
    'categorical': ['#0173B2', '#029E73', '#DE8F05', '#CC78BC', '#CA9161', '#949494'],
    'sequential_blue': sns.color_palette('YlGnBu', as_cmap=False),
    'sequential_orange': sns.color_palette('YlOrRd', as_cmap=False),
    'diverging': sns.color_palette('RdBu_r', as_cmap=False),
}

# Sequence-logo alphabets. DNA/RNA share a 4-symbol palette; protein needs
# all 20 standard amino acids, not just the 4 nucleotide letters (A/C/G/T
# are themselves valid amino acid codes, so silently reusing the DNA
# alphabet for protein input doesn't crash -- it just produces a wrong,
# mostly-empty logo).
DNA_ALPHABET = ['A', 'C', 'G', 'T']
RNA_ALPHABET = ['A', 'C', 'G', 'U']
PROTEIN_ALPHABET = list('ACDEFGHIKLMNPQRSTVWY')  # 20 standard amino acids

NUCLEOTIDE_LOGO_COLORS = {'A': '#0173B2', 'C': '#029E73', 'G': '#DE8F05', 'T': '#CC78BC', 'U': '#CC78BC'}
PROTEIN_LOGO_COLORS = dict(zip(PROTEIN_ALPHABET, sns.color_palette('tab20', len(PROTEIN_ALPHABET))))


def apply_sequora_style():
    """Apply Sequora unified style."""
    plt.rcParams.update(SEQUORA_STYLE)
    sns.set_palette(SEQUORA_COLORS['categorical'])


def save_figure_with_caption(
    fig: plt.Figure,
    output_path: str,
    caption: str,
    dpi: int = 300
) -> Dict[str, str]:
    """
    Save figure with caption.

    Args:
        fig: Matplotlib figure
        output_path: Path to save PNG
        caption: Figure caption text
        dpi: Resolution (default 300)

    Returns:
        Dictionary with file paths
    """
    # Ensure output directory exists
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save figure
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    # Save caption to captions file in same directory
    caption_file = output_path.parent / "figure_captions.txt"

    # Append caption
    with open(caption_file, 'a') as f:
        try:
            if caption_file.stat().st_size == 0:
                # First caption - add header
                f.write(f"Sequora Visualizations - Figure Captions\n")
                f.write(f"{'=' * 70}\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        except FileNotFoundError:
            # File just created
            f.write(f"Sequora Visualizations - Figure Captions\n")
            f.write(f"{'=' * 70}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write(f"{output_path.name}\n")
        f.write(f"{'-' * len(output_path.name)}\n")
        f.write(f"{caption}\n\n")

    return {
        "figure_path": str(output_path),
        "caption_file": str(caption_file)
    }


class ExpressionHeatmapTool(BioinformaticsTool):
    """Create gene expression heatmaps."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        apply_sequora_style()

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "create_expression_heatmap",
            "description": "Create gene expression heatmap visualization with hierarchical clustering.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression_data": {
                        "type": "array",
                        "description": "Gene expression matrix (genes x samples)"
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Output file path for PNG"
                    },
                    "sample_labels": {
                        "type": "array",
                        "description": "Sample names for columns"
                    },
                    "gene_labels": {
                        "type": "array",
                        "description": "Gene names for rows"
                    },
                    "cluster_rows": {
                        "type": "boolean",
                        "description": "Cluster genes hierarchically",
                        "default": True
                    },
                    "cluster_cols": {
                        "type": "boolean",
                        "description": "Cluster samples hierarchically",
                        "default": True
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional plot title"
                    }
                },
                "required": ["expression_data", "output_path"]
            }
        }

    def real_execute(
        self,
        expression_data: Any,
        output_path: str,
        sample_labels: Optional[List[str]] = None,
        gene_labels: Optional[List[str]] = None,
        cluster_rows: bool = True,
        cluster_cols: bool = True,
        colormap: str = "RdBu_r",
        title: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Create gene expression heatmap."""
        try:
            # Convert to DataFrame.
            #
            # Documented shape is {gene: {sample: value}} i.e. genes x samples.
            # A bare pd.DataFrame(dict_of_dicts) puts the OUTER keys (genes)
            # as COLUMNS and the INNER keys (samples) as the row index --
            # the transpose of the documented orientation. orient="index"
            # fixes that: outer keys (genes) become the row index, inner
            # keys (samples) become columns.
            if isinstance(expression_data, pd.DataFrame):
                df = expression_data
            elif isinstance(expression_data, dict) and expression_data and all(
                isinstance(v, dict) for v in expression_data.values()
            ):
                df = pd.DataFrame.from_dict(expression_data, orient="index")
            else:
                df = pd.DataFrame(expression_data)

            # Apply labels
            if gene_labels:
                df.index = gene_labels
            if sample_labels:
                df.columns = sample_labels

            # Create clustermap
            g = sns.clustermap(
                df,
                cmap=colormap,
                center=0,
                row_cluster=cluster_rows,
                col_cluster=cluster_cols,
                figsize=(10, 8),
                cbar_kws={'label': 'Expression (log2 fold change)'},
                linewidths=0,
                yticklabels=True if len(df) <= 50 else False,
                xticklabels=True
            )

            if title:
                g.fig.suptitle(title, y=1.02)

            # Generate caption
            caption = (
                f"Gene expression heatmap showing {len(df)} genes across "
                f"{len(df.columns)} samples. "
            )
            if cluster_rows or cluster_cols:
                caption += "Hierarchical clustering applied to "
                if cluster_rows and cluster_cols:
                    caption += "both genes and samples. "
                elif cluster_rows:
                    caption += "genes. "
                else:
                    caption += "samples. "
            caption += f"Color scale represents log2 fold change."

            # Save
            files = save_figure_with_caption(g.fig, output_path, caption)

            return ToolResult(
                success=True,
                data=files,
                metadata={"plot_type": "expression_heatmap"}
            )

        except Exception as e:
            return ToolResult(
                success=False,
                    data=None,
                error=f"Heatmap generation failed: {type(e).__name__}: {e}"
            )

    def mock_execute(
        self,
        expression_data: Any = None,
        output_path: str = "/tmp/mock_heatmap.png",
        sample_labels: Optional[List[str]] = None,
        gene_labels: Optional[List[str]] = None,
        cluster_rows: bool = True,
        cluster_cols: bool = True,
        colormap: str = "RdBu_r",
        title: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Mock execution for testing."""
        return ToolResult(
            success=True,
            data={
                "figure_path": output_path,
                "caption_file": str(Path(output_path).parent / "figure_captions.txt")
            },
            metadata={"plot_type": "expression_heatmap", "source": "mock"}
        )


class SequenceLogoTool(BioinformaticsTool):
    """Create sequence logos for motifs."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        apply_sequora_style()

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "create_sequence_logo",
            "description": "Create sequence logo from aligned sequences showing nucleotide frequencies.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequences": {
                        "type": "array",
                        "description": "List of aligned sequences (same length)"
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Output file path for PNG"
                    },
                    "logo_type": {
                        "type": "string",
                        "description": "Logo type ('probability' or 'information')",
                        "default": "probability"
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional plot title"
                    }
                },
                "required": ["sequences", "output_path"]
            }
        }

    def real_execute(
        self,
        sequences: List[str],
        output_path: str,
        logo_type: str = "probability",
        sequence_type: str = "dna",
        title: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Create sequence logo from aligned sequences."""
        try:
            if not sequences:
                return ToolResult(success=False, data=None, error="No sequences provided")

            sequence_type_key = (sequence_type or "dna").strip().lower()
            if sequence_type_key == "protein":
                alphabet, colors = PROTEIN_ALPHABET, PROTEIN_LOGO_COLORS
            elif sequence_type_key == "rna":
                alphabet, colors = RNA_ALPHABET, NUCLEOTIDE_LOGO_COLORS
            elif sequence_type_key == "dna":
                alphabet, colors = DNA_ALPHABET, NUCLEOTIDE_LOGO_COLORS
            else:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Unknown sequence_type '{sequence_type}': expected 'dna', 'rna', or 'protein'"
                )

            # Calculate position weight matrix over the correct alphabet
            pwm = self._calculate_pwm(sequences, alphabet)

            # Create figure
            fig, ax = plt.subplots(figsize=(12, 4))

            # Plot simple stacked-bar-based logo
            positions = range(len(pwm))
            bottom = np.zeros(len(pwm))
            for sym in alphabet:
                heights = [pwm[i].get(sym, 0) for i in positions]
                ax.bar(positions, heights, bottom=bottom, color=colors[sym], label=sym, width=1.0, edgecolor='white', linewidth=0.5)
                bottom += np.array(heights)

            ax.set_xlim(-0.5, len(pwm) - 0.5)
            ax.set_ylim(0, 1.0)
            ax.set_xlabel('Position')
            ax.set_ylabel('Frequency')
            if title:
                ax.set_title(title)
            ax.legend(ncol=min(len(alphabet), 10), loc='upper right', fontsize=8 if len(alphabet) > 4 else 10)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

            # Generate caption
            unit = "amino acid" if sequence_type_key == "protein" else "nucleotide"
            caption = (
                f"Sequence logo showing {sequence_type_key.upper()} {unit} frequencies at each position for "
                f"{len(sequences)} aligned sequences of length {len(pwm)}. "
                f"Height of each letter represents its frequency at that position."
            )

            # Save
            files = save_figure_with_caption(fig, output_path, caption)

            return ToolResult(
                success=True,
                data=files,
                metadata={"plot_type": "sequence_logo", "sequence_type": sequence_type_key}
            )

        except Exception as e:
            return ToolResult(
                success=False,
                    data=None,
                error=f"Sequence logo generation failed: {type(e).__name__}: {e}"
            )

    def mock_execute(
        self,
        sequences: List[str] = None,
        output_path: str = "/tmp/mock_logo.png",
        logo_type: str = "probability",
        title: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Mock execution for testing."""
        return ToolResult(
            success=True,
            data={
                "figure_path": output_path,
                "caption_file": str(Path(output_path).parent / "figure_captions.txt")
            },
            metadata={"plot_type": "sequence_logo", "source": "mock"}
        )

    def _calculate_pwm(self, sequences: List[str], alphabet: List[str]) -> List[Dict[str, float]]:
        """Calculate position weight matrix over the given alphabet.

        `alphabet` determines which symbols are counted -- 4 nucleotides
        for dna/rna, 20 amino acids for protein. Characters outside the
        alphabet (ambiguity codes, gaps, etc.) are excluded from both the
        numerator and the per-position denominator, so they don't silently
        get folded into an unrelated letter's frequency.
        """
        if not sequences:
            return []

        length = len(sequences[0])
        pwm = []

        for pos in range(length):
            counts = {sym: 0 for sym in alphabet}
            for seq in sequences:
                if pos < len(seq):
                    sym = seq[pos].upper()
                    if sym in counts:
                        counts[sym] += 1

            total = sum(counts.values())
            freqs = {k: (v / total if total > 0 else 0) for k, v in counts.items()}
            pwm.append(freqs)

        return pwm


class GOEnrichmentPlotTool(BioinformaticsTool):
    """Create GO enrichment visualization."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        apply_sequora_style()

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "create_go_enrichment_plot",
            "description": "Create GO enrichment bar plot showing top enriched terms.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "go_terms": {
                        "type": "array",
                        "description": "List of GO terms with enrichment data (must include 'term_name', 'p_value')"
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Output file path for PNG"
                    },
                    "top_n": {
                        "type": "integer",
                        "description": "Number of top terms to show",
                        "default": 20
                    },
                    "metric": {
                        "type": "string",
                        "description": "Metric to plot ('p_value', 'fold_enrichment')",
                        "default": "p_value"
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional plot title"
                    }
                },
                "required": ["go_terms", "output_path"]
            }
        }

    def real_execute(
        self,
        go_terms: List[Dict],
        output_path: str,
        top_n: int = 20,
        metric: str = "p_value",
        title: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Create GO enrichment bar plot."""
        try:
            # Convert to DataFrame
            df = pd.DataFrame(go_terms)

            # Sort and select top N
            if metric == "p_value":
                df['neg_log_p'] = -np.log10(df['p_value'])
                df = df.nlargest(top_n, 'neg_log_p')
                plot_col = 'neg_log_p'
                xlabel = '-log10(p-value)'
            else:
                df = df.nlargest(top_n, metric)
                plot_col = metric
                xlabel = 'Fold Enrichment'

            # Create figure
            fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))

            # Horizontal bar plot
            sns.barplot(
                data=df,
                y='term_name',
                x=plot_col,
                palette='viridis',
                ax=ax
            )

            ax.set_xlabel(xlabel)
            ax.set_ylabel('')
            if title:
                ax.set_title(title)

            # Generate caption
            caption = (
                f"GO enrichment analysis showing top {top_n} enriched terms. "
                f"Bar length represents {xlabel}. Terms are ordered by statistical "
                f"significance. Longer bars indicate stronger enrichment."
            )

            # Save
            files = save_figure_with_caption(fig, output_path, caption)

            return ToolResult(
                success=True,
                data=files,
                metadata={"plot_type": "go_enrichment"}
            )

        except Exception as e:
            return ToolResult(
                success=False,
                    data=None,
                error=f"GO enrichment plot failed: {type(e).__name__}: {e}"
            )

    def mock_execute(
        self,
        go_terms: List[Dict] = None,
        output_path: str = "/tmp/mock_go_plot.png",
        top_n: int = 20,
        metric: str = "p_value",
        title: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Mock execution for testing."""
        return ToolResult(
            success=True,
            data={
                "figure_path": output_path,
                "caption_file": str(Path(output_path).parent / "figure_captions.txt")
            },
            metadata={"plot_type": "go_enrichment", "source": "mock"}
        )


class PhylogeneticTreeTool(BioinformaticsTool):
    """Create phylogenetic tree visualizations."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        apply_sequora_style()

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "create_phylogenetic_tree",
            "description": "Create phylogenetic tree visualization from Newick format.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "tree_data": {
                        "type": "string",
                        "description": "Tree in newick format"
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Output file path for PNG"
                    },
                    "tree_format": {
                        "type": "string",
                        "description": "Tree format ('newick', 'nexus')",
                        "default": "newick"
                    },
                    "show_bootstrap": {
                        "type": "boolean",
                        "description": "Show bootstrap values",
                        "default": True
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional plot title"
                    }
                },
                "required": ["tree_data", "output_path"]
            }
        }

    # Tree-construction methods we can genuinely compute with BioPython.
    # 'maximum_likelihood' is intentionally not here: real ML tree search
    # needs an external engine (RAxML/IQ-TREE/PhyML), none of which are
    # installed in this environment -- refusing
    # loudly is safer than silently approximating it with NJ/UPGMA.
    _SUPPORTED_METHODS = {"neighbor_joining": "nj", "nj": "nj", "upgma": "upgma"}

    def build_tree_from_sequences(self, sequences: Dict[str, str], method: str = "neighbor_joining"):
        """
        Build a REAL phylogenetic tree from actual sequence content.

        Computes a genuine pairwise distance matrix from the sequences
        themselves (p-distance for equal-length/aligned input, otherwise a
        pairwise global-alignment identity distance) and runs actual
        BioPython tree construction (neighbor-joining or UPGMA) on that
        matrix. No fabricated topology, no placeholder branch lengths --
        different input sequences or a different method genuinely produce
        different output.

        Returns:
            (tree, distance_label): a Bio.Phylo BaseTree.Tree, and a short
            human-readable description of the distance measure used (for
            captioning).

        Raises:
            ValueError: fewer than 2 sequences, or a method with no real
                implementation available (e.g. 'maximum_likelihood').
        """
        from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor

        names = list(sequences.keys())
        if len(names) < 2:
            raise ValueError("Need at least 2 sequences to build a phylogenetic tree")

        method_key = (method or "neighbor_joining").strip().lower()
        if method_key not in self._SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported tree construction method '{method}'. Real inference "
                "is implemented for 'neighbor_joining' and 'upgma' only -- "
                "'maximum_likelihood' requires an external ML engine (e.g. RAxML, "
                "IQ-TREE) that is not installed in this environment, so it is "
                "refused rather than approximated."
            )

        seqs = [sequences[n].upper() for n in names]
        equal_length = len(set(len(s) for s in seqs)) == 1

        n = len(names)
        matrix = []
        for i in range(n):
            row = [
                0.0 if i == j else self._pairwise_distance(seqs[i], seqs[j], equal_length)
                for j in range(i + 1)
            ]
            matrix.append(row)

        dm = DistanceMatrix(names=names, matrix=matrix)
        constructor = DistanceTreeConstructor()
        if self._SUPPORTED_METHODS[method_key] == "upgma":
            tree = constructor.upgma(dm)
        else:
            tree = constructor.nj(dm)

        distance_label = (
            f"{method_key}, p-distance" if equal_length
            else f"{method_key}, global-alignment identity distance"
        )
        return tree, distance_label

    @staticmethod
    def _pairwise_distance(seq_a: str, seq_b: str, equal_length: bool) -> float:
        """Real distance computed from actual sequence content."""
        if equal_length:
            if not seq_a:
                return 0.0
            mismatches = sum(1 for a, b in zip(seq_a, seq_b) if a != b)
            return mismatches / len(seq_a)

        # Different lengths -> not pre-aligned. Fall back to a pairwise
        # global alignment and use its identity fraction as the distance.
        from Bio.Align import PairwiseAligner
        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 1.0
        aligner.mismatch_score = 0.0
        aligner.open_gap_score = -1.0
        aligner.extend_gap_score = -0.5
        alignment = next(iter(aligner.align(seq_a, seq_b)))
        aligned_a, aligned_b = str(alignment[0]), str(alignment[1])
        length = len(aligned_a) or 1
        matches = sum(1 for a, b in zip(aligned_a, aligned_b) if a == b and a != '-')
        return 1.0 - (matches / length)

    def real_execute(
        self,
        tree_data: Any,
        output_path: str,
        tree_format: str = "newick",
        show_bootstrap: bool = True,
        show_branch_lengths: bool = True,
        title: Optional[str] = None,
        method_label: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Create phylogenetic tree visualization."""
        try:
            from Bio import Phylo
            from io import StringIO

            # Parse tree. If a Tree object is passed directly (e.g. from
            # build_tree_from_sequences), use it as-is -- avoids a lossy
            # Newick round-trip (name quoting/escaping) for a tree we just
            # built in-process.
            if isinstance(tree_data, str):
                tree = Phylo.read(StringIO(tree_data), tree_format)
            else:
                tree = tree_data

            # Create figure
            fig, ax = plt.subplots(figsize=(12, 8))

            # Draw tree. show_bootstrap/show_branch_lengths are real,
            # independent rendering toggles (previously show_bootstrap only
            # ever changed caption text and never affected the actual
            # drawing; branch lengths had no toggle wired to draw() at all).
            branch_labels = (
                (lambda clade: f"{clade.branch_length:.3f}" if clade.branch_length is not None else None)
                if show_branch_lengths else None
            )
            Phylo.draw(
                tree, axes=ax, do_show=False,
                show_confidence=show_bootstrap,
                branch_labels=branch_labels,
            )

            if title:
                ax.set_title(title)

            # Serialize the actual tree that was drawn back to Newick, so a
            # caller can verify/inspect the real inference rather than just
            # trusting a PNG (this tool's docstring promises Newick output;
            # it previously only ever returned figure/caption paths).
            newick_buf = StringIO()
            Phylo.write(tree, newick_buf, "newick")
            newick_str = newick_buf.getvalue().strip()

            # Generate caption. Only claim bootstrap support if the caller
            # actually asked for it AND didn't hand us a method_label -- a
            # distance-based tree (NJ/UPGMA) has no bootstrap values, and
            # claiming otherwise is exactly the kind of confident-but-false
            # caption this tool was fixed to stop producing.
            terminal_count = len(tree.get_terminals())
            caption = (
                f"Phylogenetic tree showing evolutionary relationships among "
                f"{terminal_count} taxa. "
            )
            if method_label:
                caption += f"Tree constructed using {method_label}. "
            elif show_bootstrap:
                caption += "Bootstrap support values shown at internal nodes. "
            caption += "Branch lengths represent evolutionary distance."

            # Save
            files = save_figure_with_caption(fig, output_path, caption)
            files["newick"] = newick_str

            return ToolResult(
                success=True,
                data=files,
                metadata={"plot_type": "phylogenetic_tree"}
            )

        except ImportError:
            return ToolResult(
                success=False,
                    data=None,
                error="BioPython required for phylogenetic tree visualization"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                    data=None,
                error=f"Phylogenetic tree visualization failed: {type(e).__name__}: {e}"
            )

    def mock_execute(
        self,
        tree_data: Any = None,
        output_path: str = "/tmp/mock_tree.png",
        tree_format: str = "newick",
        show_bootstrap: bool = True,
        title: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Mock execution for testing."""
        return ToolResult(
            success=True,
            data={
                "figure_path": output_path,
                "caption_file": str(Path(output_path).parent / "figure_captions.txt")
            },
            metadata={"plot_type": "phylogenetic_tree", "source": "mock"}
        )


class GenericPlotTool(BioinformaticsTool):
    """Create generic plots (scatter, line, bar, violin, etc.)."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        apply_sequora_style()

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "create_plot",
            "description": "Create generic seaborn plot (scatter, line, bar, violin, box, hist).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "data": {
                        "type": "object",
                        "description": "DataFrame with plotting data"
                    },
                    "plot_type": {
                        "type": "string",
                        "description": "Type ('scatter', 'line', 'bar', 'violin', 'box', 'hist')"
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Output file path for PNG"
                    },
                    "x_col": {
                        "type": "string",
                        "description": "Column name for x-axis"
                    },
                    "y_col": {
                        "type": "string",
                        "description": "Column name for y-axis"
                    },
                    "hue_col": {
                        "type": "string",
                        "description": "Column name for color grouping"
                    },
                    "title": {
                        "type": "string",
                        "description": "Plot title"
                    },
                    "xlabel": {
                        "type": "string",
                        "description": "X-axis label"
                    },
                    "ylabel": {
                        "type": "string",
                        "description": "Y-axis label"
                    }
                },
                "required": ["data", "plot_type", "output_path"]
            }
        }

    def real_execute(
        self,
        data: Any,
        plot_type: str,
        output_path: str,
        x_col: Optional[str] = None,
        y_col: Optional[str] = None,
        hue_col: Optional[str] = None,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Create generic seaborn plot."""
        try:
            # Convert to DataFrame
            if not isinstance(data, pd.DataFrame):
                df = pd.DataFrame(data)
            else:
                df = data

            # Create figure
            fig, ax = plt.subplots(figsize=(8, 6))

            # Create appropriate plot
            if plot_type == 'scatter':
                sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax, s=50, alpha=0.7)
            elif plot_type == 'line':
                sns.lineplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
            elif plot_type == 'bar':
                sns.barplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
            elif plot_type == 'violin':
                sns.violinplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
            elif plot_type == 'box':
                sns.boxplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
            elif plot_type == 'hist':
                sns.histplot(data=df, x=x_col, hue=hue_col, ax=ax, kde=True)
            else:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Unknown plot type: {plot_type}"
                )

            # Set labels
            if xlabel:
                ax.set_xlabel(xlabel)
            if ylabel:
                ax.set_ylabel(ylabel)
            if title:
                ax.set_title(title)

            # Generate caption
            caption = (
                f"{plot_type.capitalize()} plot of {y_col or x_col} "
                f"{'grouped by ' + hue_col if hue_col else ''}. "
                f"Data contains {len(df)} observations."
            )

            # Save
            files = save_figure_with_caption(fig, output_path, caption)

            return ToolResult(
                success=True,
                data=files,
                metadata={"plot_type": plot_type}
            )

        except Exception as e:
            return ToolResult(
                success=False,
                    data=None,
                error=f"Plot generation failed: {type(e).__name__}: {e}"
            )

    def mock_execute(
        self,
        data: Any = None,
        plot_type: str = "scatter",
        output_path: str = "/tmp/mock_plot.png",
        x_col: Optional[str] = None,
        y_col: Optional[str] = None,
        hue_col: Optional[str] = None,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Mock execution for testing."""
        return ToolResult(
            success=True,
            data={
                "figure_path": output_path,
                "caption_file": str(Path(output_path).parent / "figure_captions.txt")
            },
            metadata={"plot_type": plot_type, "source": "mock"}
        )
