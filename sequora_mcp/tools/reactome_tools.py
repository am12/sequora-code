"""
Reactome Tool - Curated Pathway Database

Provides access to Reactome database for curated biological pathways,
pathway diagrams, and enrichment analysis.

API Documentation: https://reactome.org/dev/content-service
"""

import httpx
import asyncio
from typing import Optional, List, Dict, Any
from .base import BioinformaticsTool, ToolResult, run_async


class ReactomePathwayTool(BioinformaticsTool):
    """Reactome curated pathway database tool."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://reactome.org/ContentService"
        self.version = "Reactome Content Service"

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_reactome_pathway",
            "description": "Query Reactome for curated biological pathways",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gene_name": {"type": "string", "description": "Gene name (e.g., 'TP53')"},
                    "pathway_id": {"type": "string", "description": "Reactome pathway ID (alternative to gene_name)"},
                    "species": {"type": "string", "description": "Species (default: 'Homo sapiens')", "default": "Homo sapiens"}
                },
                "required": []
            }
        }

    def real_execute(self, **kwargs) -> ToolResult:
        result = run_async(self._async_query(**kwargs))
        if "error" in result:
            return ToolResult(success=False, data={}, error=result["error"])
        return ToolResult(success=True, data=result, metadata={"source": "Reactome"})

    async def _async_query(self, gene_name: Optional[str] = None, pathway_id: Optional[str] = None,
                          species: str = "Homo sapiens", **kwargs) -> Dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                if pathway_id:
                    # Fetch a specific pathway by Reactome stable ID
                    url = f"{self.base_url}/data/pathway/{pathway_id}"
                    response = await client.get(url)
                    response.raise_for_status()
                    pw = response.json()
                    return {
                        "pathway_id": pw.get("stId", pathway_id),
                        "name": pw.get("displayName", ""),
                        "species": pw.get("speciesName", ""),
                        "diagram_available": pw.get("hasDiagram", False),
                        "type": pw.get("className", ""),
                    }

                if gene_name:
                    # Step 1: search for the gene/protein in Reactome
                    search_url = f"{self.base_url}/search/query"
                    search_resp = await client.get(
                        search_url,
                        params={"query": gene_name, "types": "Protein", "species": species, "rows": 5}
                    )
                    search_resp.raise_for_status()
                    search_data = search_resp.json()

                    # Collect stable IDs for matching entities
                    entity_ids = []
                    for group in search_data.get("results", []):
                        for entry in group.get("entries", []):
                            st_id = entry.get("stId", "")
                            if st_id:
                                entity_ids.append(st_id)
                            if len(entity_ids) >= 3:
                                break
                        if len(entity_ids) >= 3:
                            break

                    # Step 2: fetch pathways for the first matched entity
                    pathways = []
                    for entity_id in entity_ids[:1]:
                        pw_url = f"{self.base_url}/data/pathways/low/entity/{entity_id}/allForms"
                        pw_resp = await client.get(pw_url, params={"species": species})
                        if pw_resp.status_code == 200:
                            for pw in pw_resp.json()[:20]:
                                pathways.append({
                                    "pathway_id": pw.get("stId", ""),
                                    "name": pw.get("displayName", ""),
                                    "species": pw.get("speciesName", ""),
                                    "diagram_available": pw.get("hasDiagram", False),
                                })

                    if not pathways:
                        return {"error": f"No Reactome pathways found for gene '{gene_name}'"}

                    return {"gene_name": gene_name, "pathway_count": len(pathways), "pathways": pathways}

                return {"error": "Gene name or pathway ID required"}
        except Exception as e:
            return {"error": f"Error querying Reactome: {str(e)}"}

    def mock_execute(self, **kwargs) -> ToolResult:
        """Return realistic mock Reactome pathway data."""
        gene_name = kwargs.get("gene_name")
        pathway_id = kwargs.get("pathway_id")
        species = kwargs.get("species", "Homo sapiens")

        # Validation: at least one of gene_name or pathway_id must be provided
        if not gene_name and not pathway_id:
            return ToolResult(
                success=False,
                error="Either gene_name or pathway_id must be provided",
                data={}
            )

        if pathway_id:
            # Mock pathway details query
            mock_pathway_details = {
                "pathway_id": pathway_id,
                "name": "p53-Dependent G1 DNA Damage Response",
                "species": species,
                "diagram_available": True,
                "type": "Pathway",
                "participants": ["TP53", "MDM2", "CDKN1A"],
                "reactions": 15
            }

            return ToolResult(
                success=True,
                data={
                    "query_type": "pathway",
                    "pathway_id": pathway_id,
                    "species": species,
                    "pathway_details": mock_pathway_details
                },
                metadata={"mock": True, "source": "Reactome"}
            )

        # Gene name query
        mock_pathways = [
            {
                "pathway_id": "R-HSA-69563",
                "name": "p53-Dependent G1 DNA Damage Response",
                "species": "Homo sapiens",
                "diagram_available": True,
                "type": "Pathway"
            },
            {
                "pathway_id": "R-HSA-69580",
                "name": "p53-Dependent G1/S DNA Damage Checkpoint",
                "species": "Homo sapiens",
                "diagram_available": True,
                "type": "Pathway"
            },
            {
                "pathway_id": "R-HSA-6804756",
                "name": "Regulation of TP53 Activity",
                "species": "Homo sapiens",
                "diagram_available": True,
                "type": "Pathway"
            },
            {
                "pathway_id": "R-HSA-5633007",
                "name": "Regulation of TP53 Activity through Phosphorylation",
                "species": "Homo sapiens",
                "diagram_available": True,
                "type": "Pathway"
            },
            {
                "pathway_id": "R-HSA-69895",
                "name": "TP53 Regulates Transcription of DNA Repair Genes",
                "species": "Homo sapiens",
                "diagram_available": True,
                "type": "Pathway"
            }
        ]

        return ToolResult(
            success=True,
            data={
                "query_type": "gene",
                "gene_name": gene_name,
                "species": species,
                "pathway_count": len(mock_pathways),
                "pathways": mock_pathways
            },
            metadata={"mock": True, "source": "Reactome"}
        )
