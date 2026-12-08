"""
BioGRID Tool - Biological General Repository for Interaction Datasets

Provides access to BioGRID database for genetic and protein interactions,
post-translational modifications, and cross-species interaction data.

API Documentation: https://wiki.thebiogrid.org/doku.php/biogridrest
"""

import httpx
import asyncio
from typing import Optional, List, Dict, Any
from .base import BioinformaticsTool, ToolResult, run_async
from ..middleware.auth import load_key


class BioGRIDTool(BioinformaticsTool):
    """
    BioGRID interaction database tool.

    Query interaction data from BioGRID:
    - Protein-protein interactions (physical)
    - Genetic interactions
    - Post-translational modifications
    - Chemical associations
    - Cross-species interactions

    BioGRID is a comprehensive database of protein, genetic, and chemical
    interactions from major model organism species.
    """

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://webservice.thebiogrid.org"
        self.version = "BioGRID v4.4"
        # BioGRID requires an access key for API usage. Loaded the same way as
        # other tools (omim, clinvar, etc.): ~/.keys/biogrid.key first, then
        # BIOGRID_API_KEY env var.
        self.api_key = load_key("biogrid")

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_biogrid_interactions",
            "description": "Query BioGRID for genetic and protein interactions",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gene_name": {
                        "type": "string",
                        "description": "Gene symbol or identifier (e.g., 'TP53', 'BRCA1')"
                    },
                    "organism": {
                        "type": "string",
                        "description": "Organism name (default: 'Homo sapiens')",
                        "default": "Homo sapiens"
                    },
                    "interaction_type": {
                        "type": "string",
                        "description": "Type of interaction: 'all', 'physical', 'genetic' (default: 'all')",
                        "default": "all"
                    },
                    "max_interactions": {
                        "type": "integer",
                        "description": "Maximum number of interactions to return (default 50)",
                        "default": 50
                    },
                    "include_interspecies": {
                        "type": "boolean",
                        "description": "Include interactions with other species (default: false)",
                        "default": False
                    }
                },
                "required": ["gene_name"]
            }
        }

    def real_execute(self, **kwargs) -> ToolResult:
        """Execute real BioGRID API query."""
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
                "source": "BioGRID",
                "version": self.version,
                "url": self.base_url
            }
        )

    async def _async_query(
        self,
        gene_name: str,
        organism: str = "Homo sapiens",
        interaction_type: str = "all",
        max_interactions: int = 50,
        include_interspecies: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """Query BioGRID REST API for interaction data."""
        try:
            # Map organism names to BioGRID taxonomy IDs
            organism_map = {
                "Homo sapiens": "9606",
                "Mus musculus": "10090",
                "Saccharomyces cerevisiae": "4932",
                "Drosophila melanogaster": "7227",
                "Caenorhabditis elegans": "6239"
            }

            tax_id = organism_map.get(organism, "9606")

            async with httpx.AsyncClient(timeout=30.0) as client:
                api_key = self.api_key
                if not api_key:
                    return {
                        "error": "BioGRID API requires an access key. "
                                "Register for free at https://webservice.thebiogrid.org/ "
                                "Use use_mock=True for testing without API key."
                    }

                # Query interactions
                url = f"{self.base_url}/interactions"
                params = {
                    "accessKey": api_key,
                    "format": "json",
                    "geneList": gene_name,
                    "taxId": tax_id,
                    "includeInteractors": "true",
                    "includeInteractorURLs": "false"
                }

                if not include_interspecies:
                    params["searchBiogridIds"] = "false"

                if interaction_type != "all":
                    params["evidenceList"] = interaction_type.upper()

                response = await client.get(url, params=params)
                response.raise_for_status()
                data = response.json()

                # Parse interactions
                interactions = []
                physical_count = 0
                genetic_count = 0

                for interaction_id, interaction in list(data.items())[:max_interactions]:
                    interaction_info = {
                        "interaction_id": interaction_id,
                        "interactor_a": interaction.get("OFFICIAL_SYMBOL_A", ""),
                        "interactor_b": interaction.get("OFFICIAL_SYMBOL_B", ""),
                        "interaction_type": interaction.get("EXPERIMENTAL_SYSTEM_TYPE", ""),
                        "experimental_system": interaction.get("EXPERIMENTAL_SYSTEM", ""),
                        "pubmed_id": interaction.get("PUBMED_ID", ""),
                        "organism_a": interaction.get("ORGANISM_A_NAME", ""),
                        "organism_b": interaction.get("ORGANISM_B_NAME", ""),
                        "throughput": interaction.get("THROUGHPUT", ""),
                        "score": interaction.get("SCORE", "")
                    }

                    # Count by type
                    if "physical" in interaction_info["interaction_type"].lower():
                        physical_count += 1
                    elif "genetic" in interaction_info["interaction_type"].lower():
                        genetic_count += 1

                    interactions.append(interaction_info)

                return {
                    "gene_name": gene_name,
                    "organism": organism,
                    "taxonomy_id": tax_id,
                    "interaction_count": len(interactions),
                    "physical_interactions": physical_count,
                    "genetic_interactions": genetic_count,
                    "interactions": interactions
                }

        except httpx.HTTPStatusError as e:
            if e.response.status_code in (401, 403):
                return {
                    "error": f"Invalid or missing BioGRID API key (HTTP {e.response.status_code}: "
                             f"{e.response.text.strip()})"
                }
            return {"error": f"HTTP error from BioGRID API: {e.response.status_code}"}
        except httpx.RequestError as e:
            return {"error": f"Network error accessing BioGRID API: {str(e)}"}
        except Exception as e:
            return {"error": f"Error querying BioGRID: {str(e)}"}

    def mock_execute(self, **kwargs) -> ToolResult:
        """Return realistic mock BioGRID interaction data."""
        gene_name = kwargs.get("gene_name", "TP53")
        organism = kwargs.get("organism", "Homo sapiens")
        interaction_type = kwargs.get("interaction_type", "all")

        mock_interactions = [
            {
                "interaction_id": "123456",
                "interactor_a": "TP53",
                "interactor_b": "MDM2",
                "interaction_type": "physical",
                "experimental_system": "Affinity Capture-Western",
                "pubmed_id": "9000000",
                "organism_a": "Homo sapiens",
                "organism_b": "Homo sapiens",
                "throughput": "Low Throughput",
                "score": "0.95"
            },
            {
                "interaction_id": "123457",
                "interactor_a": "TP53",
                "interactor_b": "ATM",
                "interaction_type": "physical",
                "experimental_system": "Co-fractionation",
                "pubmed_id": "9000001",
                "organism_a": "Homo sapiens",
                "organism_b": "Homo sapiens",
                "throughput": "Low Throughput",
                "score": "0.90"
            },
            {
                "interaction_id": "123458",
                "interactor_a": "TP53",
                "interactor_b": "CHEK2",
                "interaction_type": "physical",
                "experimental_system": "Reconstituted Complex",
                "pubmed_id": "9000002",
                "organism_a": "Homo sapiens",
                "organism_b": "Homo sapiens",
                "throughput": "Low Throughput",
                "score": "0.88"
            },
            {
                "interaction_id": "123459",
                "interactor_a": "TP53",
                "interactor_b": "CDKN2A",
                "interaction_type": "genetic",
                "experimental_system": "Synthetic Lethality",
                "pubmed_id": "9000003",
                "organism_a": "Homo sapiens",
                "organism_b": "Homo sapiens",
                "throughput": "Low Throughput",
                "score": "0.85"
            },
            {
                "interaction_id": "123460",
                "interactor_a": "TP53",
                "interactor_b": "BCL2",
                "interaction_type": "physical",
                "experimental_system": "Two-hybrid",
                "pubmed_id": "9000004",
                "organism_a": "Homo sapiens",
                "organism_b": "Homo sapiens",
                "throughput": "Low Throughput",
                "score": "0.75"
            },
            {
                "interaction_id": "123461",
                "interactor_a": "TP53",
                "interactor_b": "PTEN",
                "interaction_type": "genetic",
                "experimental_system": "Synthetic Growth Defect",
                "pubmed_id": "9000005",
                "organism_a": "Homo sapiens",
                "organism_b": "Homo sapiens",
                "throughput": "High Throughput",
                "score": "0.70"
            },
            {
                "interaction_id": "123462",
                "interactor_a": "TP53",
                "interactor_b": "BAX",
                "interaction_type": "physical",
                "experimental_system": "Affinity Capture-MS",
                "pubmed_id": "9000006",
                "organism_a": "Homo sapiens",
                "organism_b": "Homo sapiens",
                "throughput": "High Throughput",
                "score": "0.65"
            }
        ]

        # Filter by interaction type if specified
        if interaction_type != "all":
            mock_interactions = [
                i for i in mock_interactions
                if interaction_type.lower() in i["interaction_type"].lower()
            ]

        # Count by type
        physical_count = sum(1 for i in mock_interactions if i["interaction_type"] == "physical")
        genetic_count = sum(1 for i in mock_interactions if i["interaction_type"] == "genetic")

        return ToolResult(
            success=True,
            data={
                "gene_name": gene_name,
                "organism": organism,
                "taxonomy_id": "9606",
                "interaction_count": len(mock_interactions),
                "physical_interactions": physical_count,
                "genetic_interactions": genetic_count,
                "interactions": mock_interactions
            },
            metadata={"mock": True, "source": "BioGRID"}
        )
