"""
Literature search tools for scientific publications.

Extracted from mcp_servers/literature_server.py
"""
import httpx
import asyncio
import xml.etree.ElementTree as ET
from typing import Dict, Optional
from .base import BioinformaticsTool, ToolResult, run_async
from ..middleware.auth import load_key


EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


class SearchPubMedTool(BioinformaticsTool):
    """Search PubMed for scientific articles."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "search_pubmed",
            "description": "Search PubMed for scientific articles. Returns article metadata including PMIDs, titles, abstracts, and authors.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (supports PubMed query syntax)"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results to return (default 10, max 100)",
                        "default": 10
                    },
                    "sort": {
                        "type": "string",
                        "description": "Sort order",
                        "enum": ["relevance", "date", "first_author"],
                        "default": "relevance"
                    }
                },
                "required": ["query"]
            }
        }

    def real_execute(
        self,
        query: str,
        max_results: int = 10,
        sort: str = "relevance",
        max_date: Optional[str] = None,
    ) -> ToolResult:
        """Execute real PubMed search.

        max_date: optional publication-date ceiling, 'YYYY/MM/DD'. Enforced server-side
            by NCBI (mindate/maxdate/datetype), not by post-filtering, so results that
            post-date it are never returned at all. Used by the CAFA knowledge-cutoff
            benchmark, where a single post-cutoff abstract can leak the answer.
        """
        try:
            result = run_async(self._async_search(query, max_results, sort, max_date))
            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(success=True, data=result)
        except Exception as e:
            return ToolResult(success=False, data=None, error=f"PubMed search failed: {type(e).__name__}: {e}")

    async def _async_search(
        self, query: str, max_results: int, sort: str, max_date: Optional[str] = None
    ) -> Dict:
        """Async PubMed search implementation."""
        max_results = min(max_results, 100)

        search_url = f"{EUTILS_BASE}/esearch.fcgi"
        sort_map = {"relevance": "relevance", "date": "pub_date", "first_author": "first_author"}

        # NCBI_API_KEY is optional (E-utilities work anonymously) but raises
        # the rate limit from 3 req/s to 10 req/s when present.
        ncbi_key = load_key("ncbi")

        params = {
            "db": "pubmed",
            "term": query,
            "retmax": max_results,
            "retmode": "json",
            "sort": sort_map.get(sort, "relevance"),
            "usehistory": "y"
        }
        if max_date:
            # E-utilities requires mindate whenever maxdate is given; 1800 is safely
            # before any indexed literature. datetype=pdat filters on publication date
            # rather than Entrez record date, which is the semantically correct axis
            # for "what could a researcher have read by this date".
            params["datetype"] = "pdat"
            params["mindate"] = "1800/01/01"
            params["maxdate"] = max_date
        if ncbi_key:
            params["api_key"] = ncbi_key

        async with httpx.AsyncClient(timeout=30.0) as client:
            # Search for PMIDs
            response = await client.get(search_url, params=params)
            response.raise_for_status()
            search_data = response.json()

            result = search_data.get("esearchresult", {})
            pmids = result.get("idlist", [])

            if not pmids:
                return {
                    "query": query,
                    "total_found": result.get("count", 0),
                    "articles": [],
                    "message": "No articles found"
                }

            # Fetch article details
            fetch_url = f"{EUTILS_BASE}/efetch.fcgi"
            fetch_params = {
                "db": "pubmed",
                "id": ",".join(pmids),
                "retmode": "xml"
            }
            if ncbi_key:
                fetch_params["api_key"] = ncbi_key

            fetch_response = await client.get(fetch_url, params=fetch_params)
            fetch_response.raise_for_status()

            # Parse XML
            articles = self._parse_pubmed_xml(fetch_response.text)

            return {
                "query": query,
                "total_found": int(result.get("count", 0)),
                "returned": len(articles),
                "articles": articles
            }

    def _parse_pubmed_xml(self, xml_text: str) -> list:
        """Parse PubMed XML response."""
        articles = []
        try:
            root = ET.fromstring(xml_text)
            for article_elem in root.findall(".//PubmedArticle"):
                article = {}

                # PMID
                pmid_elem = article_elem.find(".//PMID")
                article["pmid"] = pmid_elem.text if pmid_elem is not None else ""

                # Article info
                medline = article_elem.find(".//MedlineCitation/Article")
                if medline is not None:
                    # Title
                    title_elem = medline.find("ArticleTitle")
                    article["title"] = self._get_text(title_elem)

                    # Abstract
                    abstract_elem = medline.find("Abstract/AbstractText")
                    if abstract_elem is not None:
                        article["abstract"] = self._get_text(abstract_elem)
                    else:
                        article["abstract"] = ""

                    # Authors
                    authors = []
                    for author_elem in medline.findall("AuthorList/Author"):
                        last_name = author_elem.find("LastName")
                        fore_name = author_elem.find("ForeName")
                        if last_name is not None:
                            author = last_name.text
                            if fore_name is not None:
                                author = f"{fore_name.text} {author}"
                            authors.append(author)
                    article["authors"] = authors

                    # Journal
                    journal_elem = medline.find("Journal/Title")
                    article["journal"] = self._get_text(journal_elem)

                    # Year
                    year_elem = medline.find("Journal/JournalIssue/PubDate/Year")
                    article["year"] = self._get_text(year_elem)

                articles.append(article)
        except Exception as e:
            pass

        return articles

    def _get_text(self, elem) -> str:
        """Get text from XML element."""
        if elem is not None and elem.text:
            return elem.text.strip()
        return ""

    def mock_execute(self, **kwargs) -> ToolResult:
        """Mock PubMed search."""
        return ToolResult(
            success=True,
            data={
                "query": kwargs.get("query", ""),
                "total_found": 1,
                "returned": 1,
                "articles": [{
                    "pmid": "35236847",
                    "title": "TP53 mutations in human cancers: origins, consequences, and therapeutic strategies",
                    "abstract": "The TP53 gene is a tumor suppressor gene...",
                    "authors": ["Kastenhuber ER", "Lowe SW"],
                    "journal": "Cold Spring Harbor Perspectives in Biology",
                    "year": "2017"
                }]
            },
            metadata={"mock": True}
        )
