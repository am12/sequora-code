"""
Reactome Tool - Curated Pathway Database

Provides access to Reactome database for curated biological pathways,
pathway diagrams, and enrichment analysis.

API Documentation: https://reactome.org/dev/content-service
"""

import httpx
from typing import Optional, Dict, Any
from .base import BioinformaticsTool, ToolResult, run_async


class ReactomePathwayTool(BioinformaticsTool):
    """Reactome curated pathway database tool."""

    def __init__(self):
        super().__init__()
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
                    search_url = f"{self.base_url}/search/query"
                    search_resp = await client.get(
                        search_url,
                        params={"query": gene_name, "types": "Protein", "species": species, "rows": 5}
                    )
                    search_resp.raise_for_status()
                    search_data = search_resp.json()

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
