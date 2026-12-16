"""
GTEx (Genotype-Tissue Expression) Tool - Tissue-Specific Gene Expression

Provides access to the GTEx Portal API for querying tissue-specific gene expression
data across 54 human tissues.

API Documentation: https://gtexportal.org/api/v2/redoc
"""

import httpx
import asyncio
from typing import Optional, List, Dict, Any
from .base import BioinformaticsTool, ToolResult, run_async


class GTExExpressionTool(BioinformaticsTool):
    """
    GTEx tissue-specific gene expression tool.

    Query gene expression across 54 human tissues from the GTEx project:
    - Median TPM (transcripts per million) expression levels
    - Tissue-specific expression patterns
    - Top expressed tissues
    - Expression variability

    The GTEx project provides a comprehensive resource for understanding
    tissue-specific gene expression in human.
    """

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://gtexportal.org/api/v2"
        self.version = "GTEx v8"

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_gtex_expression",
            "description": "Query GTEx for tissue-specific gene expression across 54 human tissues",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gene_symbol": {
                        "type": "string",
                        "description": "Gene symbol (HGNC name, e.g., 'TP53', 'BRCA1')"
                    },
                    "dataset": {
                        "type": "string",
                        "description": "GTEx dataset version (default: 'gtex_v8')",
                        "default": "gtex_v8"
                    },
                    "top_tissues": {
                        "type": "integer",
                        "description": "Number of top expressed tissues to return (default: 10, max: 54)",
                        "default": 10
                    },
                    "min_expression": {
                        "type": "number",
                        "description": "Minimum TPM threshold to consider tissue as 'expressed' (default: 1.0)",
                        "default": 1.0
                    }
                },
                "required": ["gene_symbol"]
            }
        }

    def real_execute(self, **kwargs) -> ToolResult:
        """Execute real GTEx API query."""
        result = run_async(self._async_query(**kwargs))

        if "error" in result:
            return ToolResult(
                success=False,
                error=result["error"],
                data={}
            )

        return ToolResult(
            success=True,
            data=result,
            metadata={
                "source": "GTEx",
                "version": self.version,
                "url": self.base_url
            }
        )

    async def _async_query(
        self,
        gene_symbol: str = None,
        gene_name: str = None,  # Alias for gene_symbol
        dataset: str = "gtex_v8",
        top_tissues: int = 10,
        min_expression: float = 1.0,
        **kwargs
    ) -> Dict[str, Any]:
        # Handle parameter alias
        if gene_name and not gene_symbol:
            gene_symbol = gene_name
        if not gene_symbol:
            return {"error": "Either gene_symbol or gene_name must be provided"}
        """
        Query GTEx API for gene expression.

        Args:
            gene_symbol: Gene symbol (HGNC name)
            dataset: GTEx dataset version
            top_tissues: Number of top tissues to return
            min_expression: Minimum TPM threshold for expression

        Returns:
            Dict with expression data or error
        """
        try:
            # Validate inputs
            if top_tissues > 54:
                top_tissues = 54
            if top_tissues < 1:
                top_tissues = 1

            async with httpx.AsyncClient(timeout=30.0) as client:
                # GTEx v2 requires versioned GENCODE ID — resolve gene symbol first
                lookup_resp = await client.get(
                    f"{self.base_url}/reference/gene",
                    params={"geneId": gene_symbol.upper(), "pageSize": 1}
                )
                lookup_resp.raise_for_status()
                lookup_data = lookup_resp.json()
                gene_hits = lookup_data.get("data", [])
                if not gene_hits:
                    return {"error": f"Gene '{gene_symbol}' not found in GTEx reference"}
                gencode_id = gene_hits[0]["gencodeId"]

                # Query median gene expression by tissue
                url = f"{self.base_url}/expression/medianGeneExpression"
                params = {
                    "gencodeId": gencode_id,
                    "datasetId": dataset,
                    "format": "json"
                }

                response = await client.get(url, params=params)
                response.raise_for_status()
                data = response.json()

                if not data or "data" not in data:
                    return {
                        "error": f"No expression data found for gene '{gene_symbol}' in GTEx"
                    }

                # Parse expression data
                expression_data = data.get("data", [])
                if not expression_data:
                    return {
                        "error": f"No expression data available for gene '{gene_symbol}'"
                    }

                # Process tissue expression
                tissue_expression = []
                for entry in expression_data:
                    tissue_name = entry.get("tissueSiteDetailId", "Unknown")
                    median_tpm = float(entry.get("median", 0))

                    tissue_expression.append({
                        "tissue": self._format_tissue_name(tissue_name),
                        "tissue_id": tissue_name,
                        "median_tpm": median_tpm,
                        "log2_tpm": self._log2_transform(median_tpm)
                    })

                # Sort by expression level (highest first)
                tissue_expression.sort(key=lambda x: x["median_tpm"], reverse=True)

                # Get top expressed tissues
                top_expressed = tissue_expression[:top_tissues]

                # Count tissues with expression above threshold
                expressed_tissues = [
                    t for t in tissue_expression
                    if t["median_tpm"] >= min_expression
                ]

                # Calculate expression statistics
                tpm_values = [t["median_tpm"] for t in tissue_expression]
                max_tpm = max(tpm_values) if tpm_values else 0
                mean_tpm = sum(tpm_values) / len(tpm_values) if tpm_values else 0

                # Determine expression pattern
                expression_pattern = self._determine_expression_pattern(
                    tissue_expression, max_tpm, mean_tpm
                )

                # Get gene information
                gene_info = await self._get_gene_info(client, gene_symbol, dataset)

                return {
                    "gene_symbol": gene_symbol.upper(),
                    "gene_info": gene_info,
                    "dataset": dataset,
                    "total_tissues": len(tissue_expression),
                    "expressed_tissues_count": len(expressed_tissues),
                    "expression_pattern": expression_pattern,
                    "statistics": {
                        "max_tpm": max_tpm,
                        "mean_tpm": mean_tpm,
                        "median_tpm": self._calculate_median([t["median_tpm"] for t in tissue_expression])
                    },
                    "top_expressed_tissues": top_expressed,
                    "all_tissues": tissue_expression
                }

        except httpx.HTTPStatusError as e:
            return {"error": f"HTTP error from GTEx API: {e.response.status_code} - {e.response.text}"}
        except httpx.RequestError as e:
            return {"error": f"Network error accessing GTEx API: {str(e)}"}
        except Exception as e:
            return {"error": f"Error querying GTEx: {str(e)}"}

    async def _get_gene_info(
        self,
        client: httpx.AsyncClient,
        gene_symbol: str,
        dataset: str
    ) -> Dict[str, Any]:
        """
        Get gene information from GTEx.

        Args:
            client: HTTP client
            gene_symbol: Gene symbol
            dataset: Dataset ID

        Returns:
            Dict with gene information
        """
        try:
            url = f"{self.base_url}/reference/gene"
            params = {
                "geneSymbol": gene_symbol.upper(),
                "datasetId": dataset,
                "format": "json"
            }

            response = await client.get(url, params=params)
            response.raise_for_status()
            data = response.json()

            if data and "data" in data and data["data"]:
                gene = data["data"][0]
                return {
                    "gene_id": gene.get("geneSymbol", ""),
                    "gene_name": gene.get("geneSymbolUpper", ""),
                    "description": gene.get("description", ""),
                    "chromosome": gene.get("chromosome", ""),
                    "start": gene.get("start", 0),
                    "end": gene.get("end", 0),
                    "strand": gene.get("strand", "")
                }
            return {}

        except Exception:
            return {}

    def _format_tissue_name(self, tissue_id: str) -> str:
        """
        Format tissue ID to human-readable name.

        Args:
            tissue_id: GTEx tissue ID

        Returns:
            Formatted tissue name
        """
        # Remove underscores and capitalize
        return tissue_id.replace("_", " ").title()

    def _log2_transform(self, tpm: float) -> float:
        """
        Apply log2 transform to TPM value.

        Args:
            tpm: TPM value

        Returns:
            log2(TPM + 1)
        """
        import math
        return math.log2(tpm + 1) if tpm > 0 else 0

    def _calculate_median(self, values: List[float]) -> float:
        """Calculate median of list of values."""
        if not values:
            return 0
        sorted_values = sorted(values)
        n = len(sorted_values)
        if n % 2 == 0:
            return (sorted_values[n//2 - 1] + sorted_values[n//2]) / 2
        else:
            return sorted_values[n//2]

    def _determine_expression_pattern(
        self,
        tissue_expression: List[Dict],
        max_tpm: float,
        mean_tpm: float
    ) -> str:
        """
        Determine expression pattern based on tissue distribution.

        Args:
            tissue_expression: List of tissue expression data
            max_tpm: Maximum TPM value
            mean_tpm: Mean TPM value

        Returns:
            Expression pattern category
        """
        if max_tpm < 1:
            return "not_expressed"

        # Count tissues with >10% of max expression
        highly_expressed = sum(
            1 for t in tissue_expression
            if t["median_tpm"] > (max_tpm * 0.1)
        )

        if highly_expressed <= 3:
            return "tissue_specific"
        elif highly_expressed <= 10:
            return "tissue_enriched"
        elif mean_tpm > (max_tpm * 0.3):
            return "ubiquitous"
        else:
            return "broad"

    def mock_execute(self, **kwargs) -> ToolResult:
        """Return realistic mock GTEx expression data."""
        gene_symbol = kwargs.get("gene_symbol", "TP53").upper()
        dataset = kwargs.get("dataset", "gtex_v8")
        top_tissues = kwargs.get("top_tissues", 10)
        min_expression = kwargs.get("min_expression", 1.0)

        # Mock data for TP53 - broadly expressed tumor suppressor
        mock_tissues = [
            ("Lung", "Lung", 95.2),
            ("Esophagus Mucosa", "Esophagus_Mucosa", 82.5),
            ("Skin Sun Exposed", "Skin_Sun_Exposed_Lower_leg", 78.3),
            ("Small Intestine", "Small_Intestine_Terminal_Ileum", 74.1),
            ("Stomach", "Stomach", 71.8),
            ("Colon Sigmoid", "Colon_Sigmoid", 68.5),
            ("Testis", "Testis", 65.2),
            ("Ovary", "Ovary", 58.7),
            ("Spleen", "Spleen", 55.3),
            ("Thyroid", "Thyroid", 52.1),
            ("Adipose Subcutaneous", "Adipose_Subcutaneous", 48.6),
            ("Whole Blood", "Whole_Blood", 45.2),
            ("Brain Cortex", "Brain_Cortex", 42.8),
            ("Heart Left Ventricle", "Heart_Left_Ventricle", 39.5),
            ("Liver", "Liver", 36.2),
            ("Kidney Cortex", "Kidney_Cortex", 33.7),
            ("Pancreas", "Pancreas", 31.4),
            ("Adrenal Gland", "Adrenal_Gland", 28.9),
            ("Prostate", "Prostate", 26.5),
            ("Breast", "Breast_Mammary_Tissue", 24.1)
        ]

        tissue_expression = []
        for tissue_name, tissue_id, median_tpm in mock_tissues:
            tissue_expression.append({
                "tissue": tissue_name,
                "tissue_id": tissue_id,
                "median_tpm": median_tpm,
                "log2_tpm": self._log2_transform(median_tpm)
            })

        # Filter by minimum expression
        expressed_tissues = [
            t for t in tissue_expression
            if t["median_tpm"] >= min_expression
        ]

        # Get top tissues
        top_expressed = tissue_expression[:top_tissues]

        # Calculate statistics
        tpm_values = [t["median_tpm"] for t in tissue_expression]
        max_tpm = max(tpm_values)
        mean_tpm = sum(tpm_values) / len(tpm_values)
        median_tpm = self._calculate_median(tpm_values)

        return ToolResult(
            success=True,
            data={
                "gene_symbol": gene_symbol,
                "gene_info": {
                    "gene_id": gene_symbol,
                    "gene_name": gene_symbol,
                    "description": "cellular tumor antigen p53" if gene_symbol == "TP53" else f"{gene_symbol} gene",
                    "chromosome": "17" if gene_symbol == "TP53" else "Unknown",
                    "start": 7661779 if gene_symbol == "TP53" else 0,
                    "end": 7687550 if gene_symbol == "TP53" else 0,
                    "strand": "-" if gene_symbol == "TP53" else "+"
                },
                "dataset": dataset,
                "total_tissues": len(tissue_expression),
                "expressed_tissues_count": len(expressed_tissues),
                "expression_pattern": "ubiquitous",
                "statistics": {
                    "max_tpm": max_tpm,
                    "mean_tpm": mean_tpm,
                    "median_tpm": median_tpm
                },
                "top_expressed_tissues": top_expressed,
                "all_tissues": tissue_expression
            },
            metadata={"mock": True, "source": "GTEx"}
        )
