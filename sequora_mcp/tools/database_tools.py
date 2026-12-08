"""
Database tools for protein/gene annotation.

Extracted from mcp_servers/database_server.py
"""
import time
import httpx
from typing import Dict, Optional
from .base import BioinformaticsTool, ToolResult, run_async


# API endpoints
UNIPROT_API = "https://rest.uniprot.org"
QUICKGO_API = "https://www.ebi.ac.uk/QuickGO/services"


class SearchUniProtTool(BioinformaticsTool):
    """Search UniProtKB for proteins."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "search_uniprot",
            "description": "Search UniProtKB for proteins by name, gene, or keyword. Returns protein entries with function, GO terms, and domains.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (protein name, gene name, or keyword)"
                    },
                    "organism": {
                        "type": "string",
                        "description": "Optional organism filter (e.g., 'human', 'Homo sapiens', '9606')"
                    },
                    "reviewed_only": {
                        "type": "boolean",
                        "description": "Only return Swiss-Prot (reviewed) entries",
                        "default": False
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results (default 10)",
                        "default": 10
                    }
                },
                "required": ["query"]
            }
        }

    def real_execute(self, query: str, organism: Optional[str] = None,
                    reviewed_only: bool = False, max_results: int = 10) -> ToolResult:
        """Execute real UniProt search.

        Retries once on failure: UniProt's compound queries (organism +
        reviewed_only both set) were found to transiently time out on the
        first attempt (empty httpx.ReadTimeout, str(e) == '') with an
        immediate retry succeeding in ~2s every time observed (2026-08-20).
        Also guards against exceptions whose str() is empty (ReadTimeout and
        some others) -- falls back to the exception's class name so the
        caller always gets a real, non-empty error message.
        """
        last_error = None
        for attempt in range(2):
            try:
                result = run_async(self._async_search(query, organism, reviewed_only, max_results))
                if "error" in result:
                    last_error = result["error"]
                else:
                    return ToolResult(success=True, data=result)
            except Exception as e:
                last_error = str(e) or type(e).__name__
            if attempt == 0:
                time.sleep(1.0)
        return ToolResult(success=False, data=None, error=f"UniProt search failed: {last_error}")

    async def _async_search(self, query: str, organism: Optional[str],
                           reviewed_only: bool, max_results: int) -> Dict:
        """Async UniProt search implementation."""
        search_parts = [query]
        if organism:
            # A numeric organism is an NCBI taxon ID and must use organism_id;
            # organism_name:9606 matches nothing and UniProt returns 0 results with
            # no error, so the caller gets a silent empty answer. The parameter doc
            # advertises '9606' alongside 'human'/'Homo sapiens', and the agent does
            # pass taxon IDs (observed on Q14764, 2026-11-14). Measured against the
            # live API for "major vault protein ... reviewed:true":
            # organism_name:9606 -> 0, organism_id:9606 -> 3, organism_name:human -> 3.
            org = str(organism).strip()
            field = "organism_id" if org.isdigit() else "organism_name"
            value = f'"{org}"' if (" " in org and not org.startswith('"')) else org
            search_parts.append(f"{field}:{value}")
        if reviewed_only:
            search_parts.append("reviewed:true")

        search_query = " AND ".join(search_parts)

        async with httpx.AsyncClient(timeout=30.0) as client:
            search_url = f"{UNIPROT_API}/uniprotkb/search"
            params = {
                "query": search_query,
                "size": max_results,
                "format": "json",
                "fields": "accession,id,protein_name,gene_names,organism_name,length,cc_function,go_p,go_f,go_c,ft_domain"
            }

            response = await client.get(search_url, params=params)
            response.raise_for_status()
            data = response.json()
            results = data.get("results", [])

            proteins = []
            for entry in results:
                protein = {
                    "accession": entry.get("primaryAccession", ""),
                    "entry_name": entry.get("uniProtkbId", ""),
                    "protein_name": self._extract_protein_name(entry),
                    "gene_names": self._extract_gene_names(entry),
                    "organism": entry.get("organism", {}).get("scientificName", ""),
                    "length": entry.get("sequence", {}).get("length", 0),
                    "function": self._extract_function(entry),
                }
                proteins.append(protein)

            # UniProt's REST API does not put the total hit count in the JSON
            # body (there is no "totalResults" key there) -- it is returned
            # as the `X-Total-Results` HTTP response header instead. Guard
            # the parse so an unexpected header format degrades to a known
            # lower bound instead of turning into a whole-search failure.
            total_header = response.headers.get("x-total-results")
            total_found = int(total_header) if total_header and total_header.isdigit() else len(proteins)

            return {
                "query": query,
                "total_found": total_found,
                "returned": len(proteins),
                "proteins": proteins
            }

    def _extract_protein_name(self, entry: dict) -> str:
        protein_desc = entry.get("proteinDescription", {})
        rec_name = protein_desc.get("recommendedName", {})
        full_name = rec_name.get("fullName", {})
        return full_name.get("value", "")

    def _extract_gene_names(self, entry: dict) -> list:
        genes = entry.get("genes", [])
        names = []
        for gene in genes:
            if "geneName" in gene:
                names.append(gene["geneName"].get("value", ""))
        return names

    def _extract_function(self, entry: dict) -> str:
        comments = entry.get("comments", [])
        for comment in comments:
            if comment.get("commentType") == "FUNCTION":
                texts = comment.get("texts", [])
                if texts:
                    return texts[0].get("value", "")
        return ""

    def mock_execute(self, **kwargs) -> ToolResult:
        """Mock UniProt search."""
        return ToolResult(
            success=True,
            data={
                "query": kwargs.get("query", ""),
                "total_found": 1,
                "returned": 1,
                "proteins": [{
                    "accession": "P04637",
                    "entry_name": "P53_HUMAN",
                    "protein_name": "Cellular tumor antigen p53",
                    "gene_names": ["TP53", "P53"],
                    "organism": "Homo sapiens",
                    "length": 393,
                    "function": "Acts as a tumor suppressor in many tumor types"
                }]
            },
            metadata={"mock": True}
        )


class LookupGoTermTool(BioinformaticsTool):
    """Look up Gene Ontology term information."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "lookup_go_term",
            "description": "Look up information about a Gene Ontology term by GO ID. Returns name, definition, and aspect.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "go_id": {
                        "type": "string",
                        "description": "GO term ID (e.g., 'GO:0008150' or just '0008150')"
                    }
                },
                "required": ["go_id"]
            }
        }

    def real_execute(self, go_id: str) -> ToolResult:
        """Execute real GO term lookup."""
        from .go_reference import local_ontology, term_metadata
        try:
            graph = local_ontology()
            if graph is not None:
                term = go_id if go_id.startswith("GO:") else f"GO:{go_id}"
                return ToolResult(success=True, data=term_metadata(term, graph))
        except (OSError, ValueError, KeyError) as exc:
            return ToolResult(success=False, data=None, error=f"Local GO vocabulary unavailable: {exc}")
        try:
            result = run_async(self._async_lookup(go_id))
            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(success=True, data=result)
        except Exception as e:
            return ToolResult(success=False, data=None, error=f"GO lookup failed: {type(e).__name__}: {e}")

    async def _async_lookup(self, go_id: str) -> Dict:
        """Async GO lookup implementation."""
        if not go_id.startswith("GO:"):
            go_id = f"GO:{go_id}"

        async with httpx.AsyncClient(timeout=30.0) as client:
            url = f"{QUICKGO_API}/ontology/go/terms/{go_id}"
            response = await client.get(url, headers={"Accept": "application/json"})

            if response.status_code == 404:
                return {"error": f"GO term not found: {go_id}"}

            response.raise_for_status()
            data = response.json()

            results = data.get("results", [])
            if not results:
                return {"error": f"No data for GO term: {go_id}"}

            term = results[0]
            return {
                "id": term.get("id", ""),
                "name": term.get("name", ""),
                "definition": term.get("definition", {}).get("text", ""),
                "aspect": term.get("aspect", ""),
                "is_obsolete": term.get("isObsolete", False),
                "synonyms": [s.get("name") for s in term.get("synonyms", [])]
            }

    def mock_execute(self, go_id: str) -> ToolResult:
        """Mock GO lookup."""
        return ToolResult(
            success=True,
            data={
                "id": "GO:0006915",
                "name": "apoptotic process",
                "definition": "A programmed cell death process...",
                "aspect": "biological_process",
                "is_obsolete": False,
                "synonyms": ["apoptosis", "programmed cell death"]
            },
            metadata={"mock": True}
        )
