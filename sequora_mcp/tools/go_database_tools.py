"""
Gene Ontology database search tools.

Provides comprehensive GO term search by name, keyword, or semantic query.
"""
import httpx
import asyncio
from typing import Dict, List, Optional
from .base import BioinformaticsTool, ToolResult, run_async


QUICKGO_API = "https://www.ebi.ac.uk/QuickGO/services"


class SearchGoTermsTool(BioinformaticsTool):
    """
    Search Gene Ontology database for terms by keyword or name.

    Unlike LookupGoTermTool which requires a GO ID, this tool searches
    for GO terms by keyword, enabling discovery of relevant terms.
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "search_go_terms",
            "description": "Search Gene Ontology database for terms by keyword or name. Returns matching GO terms with IDs, names, definitions, and aspect (BP/MF/CC).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (keyword or term name, e.g., 'apoptosis', 'DNA repair')"
                    },
                    "aspect": {
                        "type": "string",
                        "description": "Optional filter by GO aspect",
                        "enum": ["biological_process", "molecular_function", "cellular_component"],
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results to return (default 20)",
                        "default": 20
                    },
                    "exact_match": {
                        "type": "boolean",
                        "description": "If true, only return exact name matches (default false)",
                        "default": False
                    }
                },
                "required": ["query"]
            }
        }

    def real_execute(
        self,
        query: str,
        aspect: Optional[str] = None,
        max_results: int = 20,
        exact_match: bool = False
    , **kwargs) -> ToolResult:
        """Execute real GO term search."""
        from .go_reference import local_ontology, term_metadata
        try:
            graph = local_ontology()
            if graph is not None:
                needle = query.casefold().strip()
                matches = []
                for term, node in graph.nodes(data=True):
                    name = node.get("name", "")
                    if aspect and node.get("namespace") != aspect:
                        continue
                    if (name.casefold() == needle if exact_match else needle in name.casefold()):
                        matches.append(term_metadata(term, graph))
                matches.sort(key=lambda item: (item["name"].casefold() != needle, len(item["name"]), item["go_id"]))
                return ToolResult(success=True, data={"query": query, "terms": matches[:max_results],
                                  "total_found": len(matches), "returned": min(len(matches), max_results),
                                  "source": "pinned_local_ontology"})
        except (OSError, ValueError, KeyError) as exc:
            return ToolResult(success=False, data=None, error=f"Local GO vocabulary unavailable: {exc}")
        try:
            result = run_async(
                self._async_search(query, aspect, max_results, exact_match)
            )
            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(success=True, data=result)
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"GO term search failed: {type(e).__name__}: {e}"
            )

    async def _async_search(
        self,
        query: str,
        aspect: Optional[str],
        max_results: int,
        exact_match: bool
    ) -> Dict:
        """Async GO term search implementation."""

        async with httpx.AsyncClient(timeout=30.0) as client:
            # Build search URL
            search_url = f"{QUICKGO_API}/ontology/go/search"

            params = {
                "query": query,
                "limit": max_results,
            }

            # Add aspect filter if specified
            if aspect:
                aspect_map = {
                    "biological_process": "biological_process",
                    "molecular_function": "molecular_function",
                    "cellular_component": "cellular_component"
                }
                params["aspect"] = aspect_map.get(aspect, aspect)

            # Exact match uses different parameter
            if exact_match:
                params["exact"] = "true"

            response = await client.get(
                search_url,
                params=params,
                headers={"Accept": "application/json"}
            )
            response.raise_for_status()
            data = response.json()

            # Parse results
            results = data.get("results", [])
            terms = []

            for term in results:
                terms.append({
                    "go_id": term.get("id", ""),
                    "name": term.get("name", ""),
                    "definition": term.get("definition", {}).get("text", ""),
                    "aspect": term.get("aspect", ""),
                    "is_obsolete": term.get("isObsolete", False),
                    "synonyms": [s.get("name") for s in term.get("synonyms", [])],
                    "children_count": term.get("children", {}).get("count", 0),
                })

            return {
                "query": query,
                "total_found": data.get("numberOfHits", 0),
                "returned": len(terms),
                "terms": terms
            }

    def mock_execute(
        self,
        query: str,
        aspect: Optional[str] = None,
        max_results: int = 20,
        exact_match: bool = False
    ) -> ToolResult:
        """Mock GO term search."""
        return ToolResult(
            success=True,
            data={
                "query": query,
                "total_found": 2,
                "returned": 2,
                "terms": [
                    {
                        "go_id": "GO:0006915",
                        "name": "apoptotic process",
                        "definition": "A programmed cell death process which begins when a cell receives an internal or external signal and proceeds through a series of biochemical events.",
                        "aspect": "biological_process",
                        "is_obsolete": False,
                        "synonyms": ["apoptosis", "programmed cell death"],
                        "children_count": 47
                    },
                    {
                        "go_id": "GO:0097194",
                        "name": "execution phase of apoptosis",
                        "definition": "The stage of apoptosis where morphological changes occur including blebbing, cell shrinkage and chromosome condensation.",
                        "aspect": "biological_process",
                        "is_obsolete": False,
                        "synonyms": ["apoptotic execution phase"],
                        "children_count": 5
                    }
                ]
            },
            metadata={"mock": True}
        )
