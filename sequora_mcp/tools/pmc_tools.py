"""
PubMed Central (PMC) Full-Text Search Tools

Provides access to PubMed Central's full-text article database.
"""

import requests
from typing import Optional, List, Dict
from xml.etree import ElementTree as ET
from .base import BioinformaticsTool, ToolResult
from ..middleware.auth import load_key


class PMCSearchTool(BioinformaticsTool):
    """Search PubMed Central for full-text articles."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "search_pmc",
            "description": "Search PubMed Central for full-text biomedical articles. Returns articles with title, authors, journal, and publication date.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (keywords, concepts, methods)"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of articles",
                        "default": 10
                    },
                    "open_access_only": {
                        "type": "boolean",
                        "description": "Only return open access articles",
                        "default": False
                    },
                    "include_fulltext": {
                        "type": "boolean",
                        "description": "Include full article text in results",
                        "default": False
                    },
                    "min_date": {
                        "type": "string",
                        "description": "Earliest publication date (YYYY/MM/DD format)"
                    },
                    "max_date": {
                        "type": "string",
                        "description": "Latest publication date (YYYY/MM/DD format)"
                    }
                },
                "required": ["query"]
            }
        }

    def real_execute(
        self,
        query: str,
        max_results: int = 10,
        open_access_only: bool = False,
        include_fulltext: bool = False,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute real PMC search via NCBI API.

        Args:
            query: Search query (keywords, concepts, methods)
            max_results: Maximum number of articles (default 10)
            open_access_only: Only return open access articles (default false)
            include_fulltext: Include full article text in results (default false)
            min_date: Earliest publication date (YYYY/MM/DD format)
            max_date: Latest publication date (YYYY/MM/DD format)

        Returns:
            ToolResult with PMC articles
        """
        try:
            # Build search query
            search_query = query
            if open_access_only:
                search_query += " AND open access[filter]"
            if min_date or max_date:
                date_filter = self._build_date_filter(min_date, max_date)
                if date_filter:
                    search_query += f" AND {date_filter}"

            # Search PMC
            search_url = f"{self.base_url}/esearch.fcgi"
            params = {
                "db": "pmc",
                "term": search_query,
                "retmax": max_results,
                "retmode": "json"
            }
            # NCBI_API_KEY is optional (E-utilities work anonymously) but raises
            # the rate limit from 3 req/s to 10 req/s when present.
            ncbi_key = load_key("ncbi")
            if ncbi_key:
                params["api_key"] = ncbi_key

            response = requests.get(search_url, params=params, timeout=30)
            response.raise_for_status()
            search_data = response.json()

            id_list = search_data.get("esearchresult", {}).get("idlist", [])

            if not id_list:
                return ToolResult(
                    success=True,
                    data={
                        "query": query,
                        "articles": [],
                        "count": 0
                    },
                    metadata={"source": "PMC"}
                )

            # Get article summaries
            articles = self._fetch_summaries(id_list, include_fulltext)

            return ToolResult(
                success=True,
                data={
                    "query": query,
                    "articles": articles,
                    "count": len(articles),
                    "total_available": int(search_data.get("esearchresult", {}).get("count", 0))
                },
                metadata={"source": "PMC"}
            )

        except Exception as e:
            return ToolResult(
                success=False,
                    data=None,
                error=f"PMC search failed: {type(e).__name__}: {e}"
            )

    def mock_execute(
        self,
        query: str = "",
        max_results: int = 10,
        open_access_only: bool = False,
        include_fulltext: bool = False,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Mock execution for testing."""
        mock_data = {
            "query": query,
            "articles": [
                {
                    "pmcid": "PMC12345678",
                    "pmid": "12345678",
                    "title": "CRISPR-Cas9 genome editing in human cells",
                    "authors": ["Smith J", "Doe J", "Johnson A"],
                    "journal": "Nature Biotechnology",
                    "publication_date": "2024-03-15",
                    "doi": "10.1038/nbt.1234",
                    "url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12345678/"
                },
                {
                    "pmcid": "PMC87654321",
                    "pmid": "87654321",
                    "title": "Applications of gene editing in disease models",
                    "authors": ["Williams R", "Brown K"],
                    "journal": "Cell",
                    "publication_date": "2024-02-10",
                    "doi": "10.1016/j.cell.2024.02.001",
                    "url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC87654321/"
                }
            ],
            "count": 2,
            "total_available": 1247
        }

        return ToolResult(
            success=True,
            data=mock_data,
            metadata={"source": "PMC (mock)"}
        )

    def _build_date_filter(self, min_date: Optional[str], max_date: Optional[str]) -> str:
        """Build date range filter."""
        if min_date and max_date:
            return f"({min_date}[PDAT]:{max_date}[PDAT])"
        elif min_date:
            return f"{min_date}[PDAT]:3000[PDAT]"
        elif max_date:
            return f"1800[PDAT]:{max_date}[PDAT]"
        return ""

    def _fetch_summaries(self, id_list: List[str], include_fulltext: bool) -> List[Dict]:
        """Fetch article summaries."""
        summary_url = f"{self.base_url}/esummary.fcgi"
        params = {
            "db": "pmc",
            "id": ",".join(id_list),
            "retmode": "json"
        }
        ncbi_key = load_key("ncbi")
        if ncbi_key:
            params["api_key"] = ncbi_key

        response = requests.get(summary_url, params=params, timeout=30)
        response.raise_for_status()
        summary_data = response.json()

        articles = []
        result_data = summary_data.get("result", {})

        for pmc_id in id_list:
            if pmc_id in result_data:
                entry = result_data[pmc_id]

                article = {
                    "pmcid": f"PMC{pmc_id}",
                    "pmid": entry.get("pmid", ""),
                    "title": entry.get("title", ""),
                    "authors": self._parse_authors(entry.get("authors", [])),
                    "journal": entry.get("fulljournalname", ""),
                    "publication_date": entry.get("pubdate", ""),
                    "doi": entry.get("elocationid", ""),
                    "url": f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmc_id}/"
                }

                # Optionally fetch full text (not implemented in summary)
                if include_fulltext:
                    article["fulltext_available"] = True
                    article["fulltext_url"] = f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmc_id}/?report=classic"

                articles.append(article)

        return articles

    def _parse_authors(self, authors: List) -> List[str]:
        """Parse author list."""
        author_names = []
        for author in authors[:10]:  # Limit to 10 authors
            if isinstance(author, dict):
                name = author.get("name", "")
                if name:
                    author_names.append(name)
        return author_names
