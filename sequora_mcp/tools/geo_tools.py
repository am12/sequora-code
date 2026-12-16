"""
Gene Expression Omnibus (GEO) Database Tools

Provides access to NCBI's Gene Expression Omnibus for gene expression data.
"""

import requests
from typing import Optional, List, Dict
from xml.etree import ElementTree as ET
from .base import BioinformaticsTool, ToolResult
from ..middleware.auth import load_key


class GEOQueryTool(BioinformaticsTool):
    """Query GEO database for gene expression datasets."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        self.geo_base = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "query_geo",
            "description": "Query NCBI Gene Expression Omnibus (GEO) for gene expression datasets. Search by keywords or retrieve specific datasets by accession.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (keywords, disease, conditions)"
                    },
                    "geo_id": {
                        "type": "string",
                        "description": "Specific GEO accession (GSE, GDS, GPL, GSM)"
                    },
                    "organism": {
                        "type": "string",
                        "description": "Organism filter (e.g., 'Homo sapiens')"
                    },
                    "study_type": {
                        "type": "string",
                        "description": "Type of study ('Expression profiling', 'Non-coding RNA profiling', etc.)"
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
        geo_id: Optional[str] = None,
        organism: Optional[str] = None,
        study_type: Optional[str] = None,
        max_results: int = 10,
        **kwargs
    ) -> ToolResult:
        """
        Execute real GEO query via NCBI API.

        Args:
            query: Search query (keywords, disease, conditions)
            geo_id: Specific GEO accession (GSE, GDS, GPL, GSM)
            organism: Organism filter (e.g., 'Homo sapiens')
            study_type: Type of study
            max_results: Maximum number of results

        Returns:
            ToolResult with GEO datasets
        """
        try:
            if geo_id:
                # Get specific dataset
                result = self._get_geo_entry(geo_id)
            elif query:
                # Search for datasets
                result = self._search_geo(query, organism, study_type, max_results)
            else:
                return ToolResult(
                    success=False,
                    data=None,
                    error="Must provide either query or geo_id"
                )

            return ToolResult(
                success=True,
                data=result,
                metadata={"source": "GEO", "organism": organism}
            )

        except Exception as e:
            return ToolResult(
                success=False,
                    data=None,
                error=f"GEO query failed: {type(e).__name__}: {e}"
            )

    def mock_execute(
        self,
        query: Optional[str] = None,
        geo_id: Optional[str] = None,
        organism: Optional[str] = None,
        study_type: Optional[str] = None,
        max_results: int = 10,
        **kwargs
    ) -> ToolResult:
        """Mock execution for testing."""
        if geo_id:
            mock_data = {
                "geo_id": geo_id,
                "title": "Example gene expression dataset",
                "summary": "Expression profiling of human cell lines",
                "organism": "Homo sapiens",
                "platform": "GPL570",
                "samples": 24,
                "study_type": "Expression profiling by array",
                "url": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={geo_id}"
            }
        else:
            mock_data = {
                "query": query or "",
                "datasets": [
                    {
                        "geo_id": "GSE12345",
                        "title": "Gene expression in cancer cells",
                        "summary": "Comparison of cancer vs normal cells",
                        "organism": "Homo sapiens",
                        "platform": "GPL570",
                        "samples": 48,
                        "study_type": "Expression profiling by array"
                    },
                    {
                        "geo_id": "GSE67890",
                        "title": "Time course expression study",
                        "summary": "Expression changes over time",
                        "organism": "Homo sapiens",
                        "platform": "GPL96",
                        "samples": 12,
                        "study_type": "Expression profiling by array"
                    }
                ],
                "count": 2,
                "total_available": 156
            }

        return ToolResult(
            success=True,
            data=mock_data,
            metadata={"source": "GEO (mock)"}
        )

    def _search_geo(
        self,
        query: str,
        organism: Optional[str],
        study_type: Optional[str],
        max_results: int
    ) -> Dict:
        """Search GEO database."""
        # Build search query
        search_query = query
        if organism:
            search_query += f" AND {organism}[Organism]"
        if study_type:
            search_query += f" AND {study_type}[DataSet Type]"

        # NCBI_API_KEY is optional (E-utilities work anonymously) but raises
        # the rate limit from 3 req/s to 10 req/s when present.
        ncbi_key = load_key("ncbi")

        # Search using E-utilities
        search_url = f"{self.base_url}/esearch.fcgi"
        params = {
            "db": "gds",
            "term": search_query,
            "retmax": max_results,
            "retmode": "json"
        }
        if ncbi_key:
            params["api_key"] = ncbi_key

        response = requests.get(search_url, params=params, timeout=30)
        response.raise_for_status()
        search_data = response.json()

        id_list = search_data.get("esearchresult", {}).get("idlist", [])

        if not id_list:
            return {
                "query": query,
                "datasets": [],
                "count": 0
            }

        # Get summaries for datasets
        summary_url = f"{self.base_url}/esummary.fcgi"
        params = {
            "db": "gds",
            "id": ",".join(id_list),
            "retmode": "json"
        }
        if ncbi_key:
            params["api_key"] = ncbi_key

        response = requests.get(summary_url, params=params, timeout=30)
        response.raise_for_status()
        summary_data = response.json()

        # Parse dataset information
        datasets = []
        result_data = summary_data.get("result", {})
        for dataset_id in id_list:
            if dataset_id in result_data:
                entry = result_data[dataset_id]
                datasets.append({
                    "geo_id": entry.get("accession", ""),
                    "title": entry.get("title", ""),
                    "summary": entry.get("summary", ""),
                    "organism": entry.get("taxon", ""),
                    "platform": entry.get("gpl", ""),
                    "samples": entry.get("n_samples", 0),
                    "study_type": entry.get("gdstype", ""),
                    "pubmed_id": entry.get("pubmedids", [])
                })

        return {
            "query": query,
            "datasets": datasets,
            "count": len(datasets),
            "total_available": int(search_data.get("esearchresult", {}).get("count", 0))
        }

    def _get_geo_entry(self, geo_id: str) -> Dict:
        """Get specific GEO entry details."""
        # Query GEO directly for detailed information
        params = {
            "acc": geo_id,
            "targ": "self",
            "form": "xml",
            "view": "quick"
        }

        response = requests.get(self.geo_base, params=params, timeout=30)
        response.raise_for_status()

        # Parse XML response
        try:
            root = ET.fromstring(response.content)

            entry_data = {
                "geo_id": geo_id,
                "title": "",
                "summary": "",
                "organism": "",
                "platform": "",
                "samples": 0,
                "contact": {},
                "submission_date": "",
                "last_update_date": ""
            }

            # Extract basic info (simplified parsing)
            entry_data["title"] = response.text[:200] if response.text else ""
            entry_data["summary"] = f"GEO entry {geo_id}"

            return entry_data

        except ET.ParseError:
            # Fallback to basic info
            return {
                "geo_id": geo_id,
                "title": f"GEO Dataset {geo_id}",
                "summary": "Full details available at NCBI GEO",
                "url": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={geo_id}"
            }
