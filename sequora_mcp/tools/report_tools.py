"""
Report Generation Tools

Creates structured, publication-ready reports from bioinformatics analysis results.
Supports multiple formats (Markdown, HTML, PDF) and report types.
"""

import io
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import json

from .base import BioinformaticsTool, ToolResult


class ReportWriterTool(BioinformaticsTool):
    """Generate structured analysis reports."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "generate_report",
            "description": "Generate structured analysis reports from bioinformatics results. Supports multiple report types and output formats.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "report_type": {
                        "type": "string",
                        "description": "Type of report ('gene_analysis', 'pathway_enrichment', 'expression_analysis', 'variant_analysis', 'general')"
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Output file path for report"
                    },
                    "title": {
                        "type": "string",
                        "description": "Report title"
                    },
                    "data": {
                        "type": "object",
                        "description": "Analysis data and results"
                    },
                    "format": {
                        "type": "string",
                        "description": "Output format ('markdown', 'html', 'text')",
                        "default": "markdown"
                    },
                    "include_metadata": {
                        "type": "boolean",
                        "description": "Include generation metadata footer",
                        "default": True
                    },
                    "author": {
                        "type": "string",
                        "description": "Report author name"
                    }
                },
                "required": ["report_type", "output_path", "title", "data"]
            }
        }

    def real_execute(
        self,
        report_type: str,
        output_path: str,
        title: str,
        data: Dict[str, Any],
        format: str = "markdown",
        include_metadata: bool = True,
        author: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """
        Generate structured analysis report.

        Args:
            report_type: Type of report ('gene_analysis', 'pathway_enrichment',
                        'expression_analysis', 'variant_analysis', 'general')
            output_path: Output file path
            title: Report title
            data: Analysis data and results
            format: Output format ('markdown', 'html', 'text')
            include_metadata: Include generation metadata (default true)
            author: Report author name

        Returns:
            ToolResult with report file path
        """
        try:
            # Ensure output directory exists
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Generate report based on type
            if report_type == "gene_analysis":
                content = self._generate_gene_analysis_report(title, data)
            elif report_type == "pathway_enrichment":
                content = self._generate_pathway_report(title, data)
            elif report_type == "expression_analysis":
                content = self._generate_expression_report(title, data)
            elif report_type == "variant_analysis":
                content = self._generate_variant_report(title, data)
            elif report_type == "general":
                content = self._generate_general_report(title, data)
            else:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Unknown report type: {report_type}"
                )

            # Add metadata section
            if include_metadata:
                metadata_section = self._generate_metadata_section(
                    report_type, author, data
                )
                content = content + "\n\n---\n\n" + metadata_section

            # Convert format if needed
            pdf_bytes = None
            if format == "html":
                content = self._markdown_to_html(content, title)
                if not str(output_path).endswith('.html'):
                    output_path = output_path.with_suffix('.html')
            elif format == "pdf":
                html_content = self._markdown_to_html(content, title)
                pdf_bytes = self._html_to_pdf(html_content)
                if not str(output_path).endswith('.pdf'):
                    output_path = output_path.with_suffix('.pdf')
            elif format == "text":
                content = self._markdown_to_text(content)
                if not str(output_path).endswith('.txt'):
                    output_path = output_path.with_suffix('.txt')
            else:  # markdown
                if not str(output_path).endswith('.md'):
                    output_path = output_path.with_suffix('.md')

            # Write report (PDF is binary; everything else is text)
            if pdf_bytes is not None:
                with open(output_path, 'wb') as f:
                    f.write(pdf_bytes)
            else:
                with open(output_path, 'w') as f:
                    f.write(content)

            return ToolResult(
                success=True,
                data={
                    "report_path": str(output_path),
                    "format": format,
                    "report_type": report_type,
                    "size_bytes": output_path.stat().st_size
                },
                metadata={
                    "generated_at": datetime.now().isoformat(),
                    "title": title
                }
            )

        except Exception as e:
            return ToolResult(
                success=False,
                    data=None,
                error=f"Report generation failed: {type(e).__name__}: {e}"
            )

    def _generate_gene_analysis_report(self, title: str, data: Dict) -> str:
        """Generate gene analysis report."""
        sections = [
            f"# {title}",
            "",
            "## Summary",
            "",
            self._format_summary(data.get("summary", {})),
            "",
            "## Gene Information",
            "",
            self._format_gene_info(data.get("gene_info", {})),
            "",
            "## Sequence Analysis",
            "",
            self._format_sequence_analysis(data.get("sequence_analysis", {})),
            "",
            "## Homology Results",
            "",
            self._format_homology_results(data.get("blast_results", [])),
            "",
            "## Functional Annotations",
            "",
            self._format_functional_annotations(data.get("annotations", {})),
            "",
            "## Domain Architecture",
            "",
            self._format_domain_info(data.get("domains", [])),
            "",
        ]

        # Add figures if provided
        if data.get("figures"):
            sections.extend([
                "## Figures",
                "",
                self._format_figures(data["figures"]),
                ""
            ])

        # Add references if provided
        if data.get("references"):
            sections.extend([
                "## References",
                "",
                self._format_references(data["references"]),
                ""
            ])

        return "\n".join(sections)

    def _generate_pathway_report(self, title: str, data: Dict) -> str:
        """Generate pathway enrichment report."""
        sections = [
            f"# {title}",
            "",
            "## Summary",
            "",
            self._format_summary(data.get("summary", {})),
            "",
            "## Enriched Pathways",
            "",
            self._format_enriched_pathways(data.get("pathways", [])),
            "",
            "## Gene Ontology Analysis",
            "",
            self._format_go_analysis(data.get("go_terms", [])),
            "",
            "## KEGG Pathways",
            "",
            self._format_kegg_pathways(data.get("kegg_pathways", [])),
            "",
        ]

        if data.get("figures"):
            sections.extend([
                "## Visualizations",
                "",
                self._format_figures(data["figures"]),
                ""
            ])

        return "\n".join(sections)

    def _generate_expression_report(self, title: str, data: Dict) -> str:
        """Generate expression analysis report."""
        sections = [
            f"# {title}",
            "",
            "## Summary",
            "",
            self._format_summary(data.get("summary", {})),
            "",
            "## Differential Expression Results",
            "",
            self._format_de_results(data.get("de_results", [])),
            "",
            "## Quality Control",
            "",
            self._format_qc_metrics(data.get("qc_metrics", {})),
            "",
            "## Top Differentially Expressed Genes",
            "",
            self._format_top_genes(data.get("top_genes", [])),
            "",
        ]

        if data.get("figures"):
            sections.extend([
                "## Visualizations",
                "",
                self._format_figures(data["figures"]),
                ""
            ])

        return "\n".join(sections)

    def _generate_variant_report(self, title: str, data: Dict) -> str:
        """Generate variant analysis report."""
        sections = [
            f"# {title}",
            "",
            "## Summary",
            "",
            self._format_summary(data.get("summary", {})),
            "",
            "## Variant Information",
            "",
            self._format_variant_info(data.get("variants", [])),
            "",
            "## Clinical Significance",
            "",
            self._format_clinical_significance(data.get("clinical_data", {})),
            "",
            "## Predicted Effects",
            "",
            self._format_predicted_effects(data.get("predictions", [])),
            "",
        ]

        if data.get("figures"):
            sections.extend([
                "## Visualizations",
                "",
                self._format_figures(data["figures"]),
                ""
            ])

        return "\n".join(sections)

    def _generate_general_report(self, title: str, data: Dict) -> str:
        """Generate general-purpose report."""
        sections = [
            f"# {title}",
            "",
        ]

        # Add all data sections dynamically
        for section_name, section_data in data.items():
            if section_name in ["metadata", "figures"]:
                continue

            sections.extend([
                f"## {section_name.replace('_', ' ').title()}",
                "",
                self._format_generic_section(section_data),
                ""
            ])

        # Add figures last
        if data.get("figures"):
            sections.extend([
                "## Figures",
                "",
                self._format_figures(data["figures"]),
                ""
            ])

        return "\n".join(sections)

    def _format_summary(self, summary: Dict) -> str:
        """Format summary section."""
        if not summary:
            return "*No summary available.*"

        lines = []
        for key, value in summary.items():
            key_formatted = key.replace('_', ' ').title()
            lines.append(f"- **{key_formatted}:** {value}")

        return "\n".join(lines)

    def _format_gene_info(self, gene_info: Dict) -> str:
        """Format gene information."""
        if not gene_info:
            return "*No gene information available.*"

        lines = []
        fields = [
            ("gene_name", "Gene Name"),
            ("gene_id", "Gene ID"),
            ("organism", "Organism"),
            ("chromosome", "Chromosome"),
            ("location", "Genomic Location"),
            ("description", "Description"),
        ]

        for key, label in fields:
            if key in gene_info:
                lines.append(f"- **{label}:** {gene_info[key]}")

        return "\n".join(lines) if lines else "*No gene information available.*"

    def _format_sequence_analysis(self, seq_analysis: Dict) -> str:
        """Format sequence analysis results."""
        if not seq_analysis:
            return "*No sequence analysis available.*"

        lines = []
        if "length" in seq_analysis:
            lines.append(f"- **Sequence Length:** {seq_analysis['length']} bp/aa")
        if "gc_content" in seq_analysis:
            lines.append(f"- **GC Content:** {seq_analysis['gc_content']:.1f}%")
        if "molecular_weight" in seq_analysis:
            lines.append(f"- **Molecular Weight:** {seq_analysis['molecular_weight']:.1f} kDa")

        return "\n".join(lines) if lines else "*No sequence analysis available.*"

    def _format_homology_results(self, blast_results: List[Dict]) -> str:
        """Format BLAST homology results."""
        if not blast_results:
            return "*No homology results available.*"

        lines = ["| Rank | Accession | Description | E-value | Identity |",
                 "|------|-----------|-------------|---------|----------|"]

        for i, hit in enumerate(blast_results[:10], 1):
            accession = hit.get("accession", "N/A")
            desc = hit.get("description", "N/A")[:50]
            evalue = hit.get("evalue", "N/A")
            identity = hit.get("identity", "N/A")

            if isinstance(evalue, float):
                evalue = f"{evalue:.2e}"
            if isinstance(identity, (int, float)):
                identity = f"{identity:.1f}%"

            lines.append(f"| {i} | {accession} | {desc} | {evalue} | {identity} |")

        return "\n".join(lines)

    def _format_functional_annotations(self, annotations: Dict) -> str:
        """Format functional annotations."""
        if not annotations:
            return "*No functional annotations available.*"

        lines = []

        if "function" in annotations:
            lines.extend(["**Function:**", "", annotations["function"], ""])

        if "go_terms" in annotations:
            lines.extend(["**Gene Ontology Terms:**", ""])
            for term in annotations["go_terms"][:10]:
                go_id = term.get("id", "")
                name = term.get("name", "")
                aspect = term.get("aspect", "")
                lines.append(f"- {go_id} ({aspect}): {name}")
            lines.append("")

        return "\n".join(lines) if lines else "*No annotations available.*"

    def _format_domain_info(self, domains: List[Dict]) -> str:
        """Format protein domain information."""
        if not domains:
            return "*No domain information available.*"

        lines = ["| Domain | Database | Start | End | E-value |",
                 "|--------|----------|-------|-----|---------|"]

        for domain in domains:
            name = domain.get("name", "Unknown")
            db = domain.get("database", "N/A")
            start = domain.get("start", "N/A")
            end = domain.get("end", "N/A")
            evalue = domain.get("evalue", "N/A")

            if isinstance(evalue, float):
                evalue = f"{evalue:.2e}"

            lines.append(f"| {name} | {db} | {start} | {end} | {evalue} |")

        return "\n".join(lines)

    def _format_enriched_pathways(self, pathways: List[Dict]) -> str:
        """Format enriched pathways."""
        if not pathways:
            return "*No enriched pathways found.*"

        lines = ["| Pathway | Database | P-value | FDR | Genes |",
                 "|---------|----------|---------|-----|-------|"]

        for pathway in pathways[:20]:
            name = pathway.get("name", "Unknown")[:40]
            db = pathway.get("database", "N/A")
            pval = pathway.get("p_value", "N/A")
            fdr = pathway.get("fdr", "N/A")
            genes = pathway.get("gene_count", "N/A")

            if isinstance(pval, float):
                pval = f"{pval:.2e}"
            if isinstance(fdr, float):
                fdr = f"{fdr:.2e}"

            lines.append(f"| {name} | {db} | {pval} | {fdr} | {genes} |")

        return "\n".join(lines)

    def _format_go_analysis(self, go_terms: List[Dict]) -> str:
        """Format GO analysis results."""
        if not go_terms:
            return "*No GO analysis results.*"

        lines = ["| GO Term | Aspect | P-value | Genes |",
                 "|---------|--------|---------|-------|"]

        for term in go_terms[:15]:
            go_id = term.get("id", "")
            name = term.get("name", "Unknown")[:40]
            aspect = term.get("aspect", "N/A")[:2].upper()
            pval = term.get("p_value", "N/A")
            genes = term.get("gene_count", "N/A")

            if isinstance(pval, float):
                pval = f"{pval:.2e}"

            term_display = f"{go_id}: {name}"
            lines.append(f"| {term_display} | {aspect} | {pval} | {genes} |")

        return "\n".join(lines)

    def _format_kegg_pathways(self, kegg_pathways: List[Dict]) -> str:
        """Format KEGG pathways."""
        if not kegg_pathways:
            return "*No KEGG pathway analysis.*"

        lines = []
        for pathway in kegg_pathways[:10]:
            pathway_id = pathway.get("pathway_id", "")
            name = pathway.get("name", "Unknown")
            genes = pathway.get("genes", [])

            lines.append(f"### {name} ({pathway_id})")
            lines.append("")
            if genes:
                lines.append(f"**Genes:** {', '.join(g.get('name', g.get('gene_id', '')) for g in genes[:10])}")
                if len(genes) > 10:
                    lines.append(f" ...and {len(genes) - 10} more")
            lines.append("")

        return "\n".join(lines) if lines else "*No KEGG pathways.*"

    def _format_de_results(self, de_results: List[Dict]) -> str:
        """Format differential expression results."""
        if not de_results:
            return "*No differential expression results.*"

        lines = [
            f"- **Total genes analyzed:** {len(de_results)}",
            f"- **Upregulated:** {sum(1 for g in de_results if g.get('log2_fc', 0) > 0)}",
            f"- **Downregulated:** {sum(1 for g in de_results if g.get('log2_fc', 0) < 0)}",
        ]

        return "\n".join(lines)

    def _format_qc_metrics(self, qc_metrics: Dict) -> str:
        """Format QC metrics."""
        if not qc_metrics:
            return "*No QC metrics available.*"

        lines = []
        for key, value in qc_metrics.items():
            key_formatted = key.replace('_', ' ').title()
            if isinstance(value, float):
                lines.append(f"- **{key_formatted}:** {value:.2f}")
            else:
                lines.append(f"- **{key_formatted}:** {value}")

        return "\n".join(lines) if lines else "*No QC metrics.*"

    def _format_top_genes(self, top_genes: List[Dict]) -> str:
        """Format top differentially expressed genes."""
        if not top_genes:
            return "*No top genes available.*"

        lines = ["| Gene | Log2 FC | P-value | FDR |",
                 "|------|---------|---------|-----|"]

        for gene in top_genes[:20]:
            name = gene.get("gene_name", "Unknown")
            fc = gene.get("log2_fc", 0)
            pval = gene.get("p_value", "N/A")
            fdr = gene.get("fdr", "N/A")

            if isinstance(fc, float):
                fc = f"{fc:.2f}"
            if isinstance(pval, float):
                pval = f"{pval:.2e}"
            if isinstance(fdr, float):
                fdr = f"{fdr:.2e}"

            lines.append(f"| {name} | {fc} | {pval} | {fdr} |")

        return "\n".join(lines)

    def _format_variant_info(self, variants: List[Dict]) -> str:
        """Format variant information."""
        if not variants:
            return "*No variants available.*"

        lines = ["| Position | Ref | Alt | Type | Effect |",
                 "|----------|-----|-----|------|--------|"]

        for var in variants[:20]:
            pos = var.get("position", "N/A")
            ref = var.get("ref", "N/A")
            alt = var.get("alt", "N/A")
            var_type = var.get("type", "N/A")
            effect = var.get("effect", "N/A")[:30]

            lines.append(f"| {pos} | {ref} | {alt} | {var_type} | {effect} |")

        return "\n".join(lines)

    def _format_clinical_significance(self, clinical_data: Dict) -> str:
        """Format clinical significance."""
        if not clinical_data:
            return "*No clinical significance data.*"

        lines = []
        for key, value in clinical_data.items():
            key_formatted = key.replace('_', ' ').title()
            lines.append(f"- **{key_formatted}:** {value}")

        return "\n".join(lines) if lines else "*No clinical data.*"

    def _format_predicted_effects(self, predictions: List[Dict]) -> str:
        """Format predicted variant effects."""
        if not predictions:
            return "*No effect predictions available.*"

        lines = ["| Tool | Prediction | Score | Interpretation |",
                 "|------|------------|-------|----------------|"]

        for pred in predictions:
            tool = pred.get("tool", "Unknown")
            prediction = pred.get("prediction", "N/A")
            score = pred.get("score", "N/A")
            interp = pred.get("interpretation", "N/A")

            if isinstance(score, float):
                score = f"{score:.3f}"

            lines.append(f"| {tool} | {prediction} | {score} | {interp} |")

        return "\n".join(lines)

    def _format_figures(self, figures: List) -> str:
        """Format figures section."""
        if not figures:
            return "*No figures available.*"

        lines = []
        for i, fig in enumerate(figures, 1):
            if isinstance(fig, str):
                # Just a file path
                lines.append(f"### Figure {i}")
                lines.append(f"![Figure {i}]({fig})")
                lines.append("")
            elif isinstance(fig, dict):
                # Figure with caption
                path = fig.get("path", "")
                caption = fig.get("caption", f"Figure {i}")
                lines.append(f"### {caption}")
                lines.append(f"![{caption}]({path})")
                lines.append("")

        return "\n".join(lines)

    def _format_references(self, references: List) -> str:
        """Format references section."""
        lines = []
        for i, ref in enumerate(references, 1):
            if isinstance(ref, str):
                lines.append(f"{i}. {ref}")
            elif isinstance(ref, dict):
                authors = ref.get("authors", "")
                title = ref.get("title", "")
                journal = ref.get("journal", "")
                year = ref.get("year", "")
                pmid = ref.get("pmid", "")

                citation = f"{i}. {authors}. {title}. {journal} ({year})."
                if pmid:
                    citation += f" PMID: {pmid}"
                lines.append(citation)

        return "\n".join(lines) if lines else "*No references.*"

    def _format_generic_section(self, data: Any) -> str:
        """Format generic data section."""
        if isinstance(data, str):
            return data
        elif isinstance(data, dict):
            lines = []
            for key, value in data.items():
                key_formatted = key.replace('_', ' ').title()
                if isinstance(value, (list, dict)):
                    value = json.dumps(value, indent=2)
                lines.append(f"- **{key_formatted}:** {value}")
            return "\n".join(lines)
        elif isinstance(data, list):
            return "\n".join(f"- {item}" for item in data)
        else:
            return str(data)

    def _generate_metadata_section(
        self,
        report_type: str,
        author: Optional[str],
        data: Dict
    ) -> str:
        """Generate metadata footer."""
        lines = [
            "## Report Metadata",
            "",
            f"- **Report Type:** {report_type.replace('_', ' ').title()}",
            f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- **Generated by:** Sequora",
        ]

        if author:
            lines.append(f"- **Author:** {author}")

        if "parameters" in data:
            lines.append("- **Parameters:**")
            for key, value in data["parameters"].items():
                lines.append(f"  - {key}: {value}")

        return "\n".join(lines)

    def _markdown_to_html(self, markdown_text: str, title: str) -> str:
        """Convert markdown to HTML using a real markdown parser.

        Previously this just wrapped the raw, unconverted markdown text in
        <body> tags -- literal '# Title', '##', '**bold**' etc. showed up
        verbatim in the HTML output. `tables`/`fenced_code` extensions are
        enabled because the report templates in this file emit markdown
        tables and occasional code blocks.
        """
        try:
            import markdown as markdown_lib
        except ImportError as e:
            raise RuntimeError(
                "HTML report generation requires the 'markdown' package, "
                "which is not installed in this environment."
            ) from e

        body_html = markdown_lib.markdown(markdown_text, extensions=["tables", "fenced_code"])
        html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>{title}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
                max-width: 900px; margin: 40px auto; padding: 0 20px; line-height: 1.6; }}
        h1 {{ border-bottom: 2px solid #eaecef; padding-bottom: 0.3em; }}
        h2 {{ border-bottom: 1px solid #eaecef; padding-bottom: 0.3em; margin-top: 24px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
        th, td {{ border: 1px solid #dfe2e5; padding: 8px 13px; text-align: left; }}
        th {{ background-color: #f6f8fa; font-weight: 600; }}
        code {{ background-color: #f6f8fa; padding: 2px 4px; border-radius: 3px; }}
        pre {{ background-color: #f6f8fa; padding: 16px; border-radius: 3px; overflow-x: auto; }}
    </style>
</head>
<body>
{body_html}
</body>
</html>"""
        return html

    def _html_to_pdf(self, html: str) -> bytes:
        """Render HTML to real PDF bytes.

        Previously format='pdf' silently fell back to writing a plain .md
        file with no error -- a PDF request got a markdown file with no
        indication anything was wrong. This either produces a genuine PDF
        or raises a clear error (caught by real_execute's outer try/except
        and surfaced as a failed ToolResult) -- no silent mislabeling.
        """
        try:
            from xhtml2pdf import pisa
        except ImportError as e:
            raise RuntimeError(
                "PDF report generation requires the 'xhtml2pdf' package, "
                "which is not installed in this environment. Request "
                "format='html' or format='markdown' instead."
            ) from e

        buf = io.BytesIO()
        pisa_status = pisa.CreatePDF(html, dest=buf)
        if pisa_status.err:
            raise RuntimeError(
                f"PDF generation failed: xhtml2pdf reported {pisa_status.err} error(s)"
            )
        return buf.getvalue()

    def _markdown_to_text(self, markdown: str) -> str:
        """Convert markdown to plain text."""
        # Simple markdown stripping
        text = markdown
        text = text.replace('#', '').replace('**', '').replace('*', '')
        text = text.replace('|', ' ').replace('-', '')
        return text

    def mock_execute(
        self,
        report_type: str = "general",
        output_path: str = "/tmp/mock_report.md",
        title: str = "Mock Report",
        data: Optional[Dict[str, Any]] = None,
        format: str = "markdown",
        include_metadata: bool = True,
        author: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Mock execution for testing."""
        mock_data = {
            "report_path": output_path,
            "format": format,
            "report_type": report_type,
            "size_bytes": 2048
        }

        return ToolResult(
            success=True,
            data=mock_data,
            metadata={
                "generated_at": datetime.now().isoformat(),
                "title": title,
                "source": "ReportWriter (mock)"
            }
        )
