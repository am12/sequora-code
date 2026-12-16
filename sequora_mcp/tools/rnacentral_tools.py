"""
RNAcentral Database Tools

Provides access to RNAcentral, the comprehensive RNA sequence database.
"""

import requests
from typing import Optional, List, Dict
from .base import BioinformaticsTool, ToolResult


class RNACentralTool(BioinformaticsTool):
    """Query RNAcentral database for RNA sequences and annotations."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://rnacentral.org/api/v1"

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "query_rnacentral",
            "description": "Query RNAcentral database for RNA sequences. Search by keywords or retrieve specific RNA entries by ID.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (keywords, sequence, gene name)"
                    },
                    "rnacentral_id": {
                        "type": "string",
                        "description": "Specific RNAcentral identifier (e.g., 'URS0000000001')"
                    },
                    "rna_type": {
                        "type": "string",
                        "description": "RNA type filter (rRNA, tRNA, lncRNA, miRNA, snoRNA, etc.)"
                    },
                    "organism": {
                        "type": "string",
                        "description": "Organism filter (e.g., 'Homo sapiens', taxonomy ID)"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results",
                        "default": 10
                    }
                },
                "required": []
            }
        }

    def real_execute(
        self,
        query: Optional[str] = None,
        rnacentral_id: Optional[str] = None,
        rna_type: Optional[str] = None,
        organism: Optional[str] = None,
        max_results: int = 10,
        **kwargs
    ) -> ToolResult:
        """
        Execute real RNAcentral query via API.

        Args:
            query: Search query (keywords, sequence, gene name)
            rnacentral_id: Specific RNAcentral identifier (e.g., 'URS0000000001')
            rna_type: RNA type filter (rRNA, tRNA, lncRNA, miRNA, snoRNA, etc.)
            organism: Organism filter (e.g., 'Homo sapiens', taxonomy ID)
            max_results: Maximum number of results

        Returns:
            ToolResult with RNA entries
        """
        try:
            if rnacentral_id:
                # Get specific RNA entry
                result = self._get_rna_entry(rnacentral_id, organism)
            elif query:
                # Search for RNAs
                result = self._search_rnacentral(query, rna_type, organism, max_results)
            else:
                return ToolResult(
                    success=False,
                    data=None,
                    error="Must provide either query or rnacentral_id"
                )

            return ToolResult(
                success=True,
                data=result,
                metadata={"source": "RNAcentral"}
            )

        except Exception as e:
            return ToolResult(
                success=False,
                    data=None,
                error=f"RNAcentral query failed: {type(e).__name__}: {e}"
            )

    def mock_execute(
        self,
        query: Optional[str] = None,
        rnacentral_id: Optional[str] = None,
        rna_type: Optional[str] = None,
        organism: Optional[str] = None,
        max_results: int = 10,
        **kwargs
    ) -> ToolResult:
        """Mock execution for testing."""
        if rnacentral_id:
            mock_data = {
                "rnacentral_id": rnacentral_id,
                "description": "Homo sapiens microRNA hsa-mir-21",
                "rna_type": "miRNA",
                "sequence": "UAGCUUAUCAGACUGAUGUUGA",
                "sequence_length": 22,
                "url": f"https://rnacentral.org/rna/{rnacentral_id}",
                "cross_references": [
                    {
                        "database": "miRBase",
                        "accession": "MI0000077",
                        "description": "hsa-mir-21",
                        "organism": "9606"
                    }
                ],
                "publications": [
                    {
                        "pubmed_id": "12345678",
                        "title": "Role of miR-21 in cancer",
                        "authors": "Smith J, et al."
                    }
                ]
            }
        else:
            mock_data = {
                "query": query or "",
                "entries": [
                    {
                        "rnacentral_id": "URS0000000001",
                        "description": "Homo sapiens microRNA",
                        "rna_type": rna_type or "miRNA",
                        "sequence_length": 22,
                        "num_organisms": 1,
                        "databases": 3
                    },
                    {
                        "rnacentral_id": "URS0000000002",
                        "description": "Homo sapiens long non-coding RNA",
                        "rna_type": rna_type or "lncRNA",
                        "sequence_length": 1547,
                        "num_organisms": 1,
                        "databases": 2
                    }
                ],
                "count": 2,
                "total_available": 42
            }

        return ToolResult(
            success=True,
            data=mock_data,
            metadata={"source": "RNAcentral (mock)"}
        )

    def _search_rnacentral(
        self,
        query: str,
        rna_type: Optional[str],
        organism: Optional[str],
        max_results: int
    ) -> Dict:
        """
        Search RNAcentral database.

        NOTE: RNAcentral's own `/api/v1/rna/` list endpoint has no working
        free-text filter at all -- confirmed empirically (identical results
        for different `query` values) and via its published OpenAPI schema
        (https://rnacentral.org/api/schema/), which documents exactly one
        query parameter for that endpoint (`format`). The RNAcentral website's
        own search box (rnacentral.org/search) is backed by EBI Search's
        `rnacentral` domain, not that endpoint -- so real text search has to
        go through EBI Search too.
        """
        ebi_search_url = "https://www.ebi.ac.uk/ebisearch/ws/rest/rnacentral"

        # Build a Lucene-style query EBI Search understands. Verified live:
        # rna_type:"X" and TAXONOMY:X both genuinely narrow results (not just
        # accepted-but-ignored).
        search_query = query
        if rna_type:
            search_query += f' AND rna_type:"{rna_type}"'
        if organism:
            if organism.isdigit():
                search_query += f' AND TAXONOMY:{organism}'
            else:
                search_query += f' AND {organism}'

        params = {
            "query": search_query,
            "format": "json",
            "size": min(max_results, 100),
            "fields": "description,rna_type,length",
        }

        response = requests.get(ebi_search_url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        def _first_field(fields: Dict, key: str) -> str:
            values = fields.get(key) or []
            return values[0] if values else ""

        entries = []
        for result in data.get("entries", [])[:max_results]:
            fields = result.get("fields", {}) or {}
            raw_id = result.get("id", "")  # e.g. "URS0000DBADA3_9606"
            if "_" in raw_id:
                rnacentral_id, taxid = raw_id.split("_", 1)
            else:
                rnacentral_id, taxid = raw_id, ""

            length_str = _first_field(fields, "length")
            try:
                sequence_length = int(length_str) if length_str else 0
            except ValueError:
                sequence_length = 0

            entries.append({
                "rnacentral_id": rnacentral_id,
                "taxid": taxid,
                "description": _first_field(fields, "description"),
                "rna_type": _first_field(fields, "rna_type"),
                "sequence_length": sequence_length,
                # Not populated by EBI Search's index for this domain (checked
                # live) -- None means "not available here", not "confirmed 0".
                "num_organisms": None,
                "databases": None,
            })

        return {
            "query": query,
            "entries": entries,
            "count": len(entries),
            "total_available": data.get("hitCount", 0)
        }

    def _get_rna_entry(self, rnacentral_id: str, organism: Optional[str]) -> Dict:
        """Get specific RNAcentral entry details."""
        # Build URL - if organism-specific, use taxid
        if organism and organism.isdigit():
            entry_url = f"{self.base_url}/rna/{rnacentral_id}/{organism}"
        else:
            entry_url = f"{self.base_url}/rna/{rnacentral_id}"

        response = requests.get(entry_url, timeout=30)
        response.raise_for_status()
        data = response.json()

        # Parse entry information
        entry = {
            "rnacentral_id": data.get("rnacentral_id", rnacentral_id),
            "description": data.get("description", ""),
            "rna_type": data.get("rna_type", ""),
            "sequence": data.get("sequence", ""),
            "sequence_length": data.get("length", 0),
            "md5": data.get("md5", ""),
            "url": data.get("url", "")
        }

        # Add cross-references if available
        xrefs = []
        for xref in data.get("xrefs", [])[:10]:  # Limit to 10 xrefs
            xrefs.append({
                "database": xref.get("database", ""),
                "accession": xref.get("accession", {}).get("id", ""),
                "description": xref.get("accession", {}).get("description", ""),
                "organism": xref.get("taxid", "")
            })
        entry["cross_references"] = xrefs

        # Add publications if available
        publications = []
        for pub in data.get("publications", [])[:5]:  # Limit to 5 pubs
            publications.append({
                "pubmed_id": pub.get("pubmed_id", ""),
                "title": pub.get("title", ""),
                "authors": pub.get("authors", "")
            })
        entry["publications"] = publications

        return entry
