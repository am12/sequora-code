"""
bioRxiv Preprint Search Tools

Provides access to bioRxiv preprint server for early-stage research.
"""

import requests
from typing import Optional, List, Dict
from datetime import datetime, timedelta
from .base import BioinformaticsTool, ToolResult


class BioRxivSearchTool(BioinformaticsTool):
    """Search bioRxiv for preprint articles."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://api.biorxiv.org/details"  # + /{server}/{start}/{end}/{cursor}

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "search_biorxiv",
            "description": "Search bioRxiv for preprint articles. Access early-stage biomedical research before peer review.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (keywords, authors, topics)"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of preprints",
                        "default": 10
                    },
                    "category": {
                        "type": "string",
                        "description": "Subject category filter ('bioinformatics', 'genomics', 'genetics', etc.)"
                    },
                    "min_date": {
                        "type": "string",
                        "description": "Earliest posting date (YYYY-MM-DD)"
                    },
                    "max_date": {
                        "type": "string",
                        "description": "Latest posting date (YYYY-MM-DD)"
                    }
                },
                "required": ["query"]
            }
        }

    def real_execute(
        self,
        query: str,
        max_results: int = 10,
        category: Optional[str] = None,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
        server: str = "biorxiv",
        date_range: Optional[str] = None,
        max_pages: int = 20,
        **kwargs
    ) -> ToolResult:
        """
        Execute real bioRxiv search via API.

        Args:
            query: Search query (keywords, authors, topics)
            max_results: Maximum number of preprints (default 10)
            category: Subject category filter ('bioinformatics', 'genomics', 'genetics', etc.)
            min_date: Earliest posting date (YYYY-MM-DD)
            max_date: Latest posting date (YYYY-MM-DD)
            server: 'biorxiv' or 'medrxiv'
            date_range: Alternative to min_date/max_date, e.g. '2024-01-01 to 2024-12-31'
            max_pages: Safety cap on how many 30-record API pages to scan
                (the API has no keyword search -- we page through the date
                range and filter client-side, so a narrow query over a wide
                range could otherwise page forever; see _fetch_and_filter)

        Returns:
            ToolResult with bioRxiv preprints and honest search-coverage metadata
        """
        try:
            # date_range is an alternative way to specify the window; only
            # use it if min_date/max_date weren't given explicitly.
            if date_range and not (min_date or max_date):
                parsed = self._parse_date_range(date_range)
                if parsed:
                    min_date, max_date = parsed

            # bioRxiv API is date-based, so we need to fetch recent papers
            # and then filter by query
            if not min_date:
                # Default to last 90 days
                min_date = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")
            if not max_date:
                max_date = datetime.now().strftime("%Y-%m-%d")

            server_key = (server or "biorxiv").strip().lower()
            if server_key not in ("biorxiv", "medrxiv"):
                server_key = "biorxiv"

            filtered_papers, coverage = self._fetch_and_filter(
                min_date, max_date, query, category, max_results, server_key, max_pages
            )

            return ToolResult(
                success=True,
                data={
                    "query": query,
                    "preprints": filtered_papers,
                    "count": len(filtered_papers),
                    "date_range": {"min": min_date, "max": max_date},
                    # Honest accounting of what was actually searched --
                    # previously a single un-cursored call silently claimed
                    # the full date_range was searched when it had really
                    # only ever seen the first ~30-record page (often a
                    # single day) of a range that can hold tens of
                    # thousands of records.
                    "search_coverage": coverage
                },
                metadata={"source": server_key}
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"bioRxiv search failed: {type(e).__name__}: {e}"
            )

    @staticmethod
    def _parse_date_range(date_range: str):
        """Parse a loosely-formatted date range string into (min, max) dates."""
        for sep in (" to ", "..", ":", ","):
            if sep in date_range:
                parts = [p.strip() for p in date_range.split(sep, 1)]
                if len(parts) == 2 and parts[0] and parts[1]:
                    return parts[0], parts[1]
        return None

    def mock_execute(
        self,
        query: str = "",
        max_results: int = 10,
        category: Optional[str] = None,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """Mock execution for testing."""
        mock_data = {
            "query": query,
            "preprints": [
                {
                    "doi": "10.1101/2024.01.15.575432",
                    "title": "Novel CRISPR-based approach for gene therapy",
                    "authors": "Zhang Y, Liu X, Chen H",
                    "category": "Genetics" if not category else category,
                    "date": "2024-01-15",
                    "abstract": "We present a novel CRISPR-based gene editing approach...",
                    "version": "1",
                    "url": "https://www.biorxiv.org/content/10.1101/2024.01.15.575432v1"
                },
                {
                    "doi": "10.1101/2024.01.10.548931",
                    "title": "Single-cell transcriptomics reveals cellular heterogeneity",
                    "authors": "Kumar S, Patel A, Rodriguez M",
                    "category": "Genomics" if not category else category,
                    "date": "2024-01-10",
                    "abstract": "Using single-cell RNA sequencing, we identified...",
                    "version": "2",
                    "url": "https://www.biorxiv.org/content/10.1101/2024.01.10.548931v2"
                }
            ],
            "count": 2,
            "date_range": {
                "min": min_date or (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d"),
                "max": max_date or datetime.now().strftime("%Y-%m-%d")
            }
        }

        return ToolResult(
            success=True,
            data=mock_data,
            metadata={"source": "bioRxiv (mock)"}
        )

    def _fetch_and_filter(
        self,
        min_date: str,
        max_date: str,
        query: str,
        category: Optional[str],
        max_results: int,
        server: str,
        max_pages: int,
    ):
        """Paginate through the real bioRxiv API and filter as we go.

        The bioRxiv API returns a fixed-size page (observed: 30 records)
        per call, addressed by an incrementing `cursor`, plus a
        `messages[0]` block with the true `total` record count for the
        date range (confirmed empirically: a 90-day window can have
        total ~20,000 records). A single un-cursored call -- the previous
        behavior -- only ever sees page 0, i.e. often just the first day
        of a wide range.

        This loops pages until we have enough post-filter matches, run
        out of pages, or hit `max_pages`. The API has no server-side
        keyword search, so filtering is still client-side; `max_pages` is
        a hard cap because unbounded pagination over a range with tens of
        thousands of records is not practical for an interactive tool
        call. What's returned is always an honest account of how much was
        actually scanned, instead of a silent claim that the whole
        date_range was searched.
        """
        filtered: List[Dict] = []
        cursor = 0
        pages_fetched = 0
        records_scanned = 0
        total_available: Optional[int] = None

        while pages_fetched < max_pages:
            papers, message = self._fetch_papers_page(min_date, max_date, cursor, server)
            pages_fetched += 1
            page_count = len(papers)
            records_scanned += page_count

            raw_total = message.get("total")
            try:
                if raw_total is not None:
                    total_available = int(raw_total)
            except (TypeError, ValueError):
                pass

            filtered.extend(self._filter_papers(papers, query, category))

            if page_count == 0:
                break  # no more pages
            cursor += page_count
            if total_available is not None and cursor >= total_available:
                break  # covered the full range
            if len(filtered) >= max_results:
                break  # enough matches, no need to keep scanning

        full_range_scanned = bool(
            total_available is not None and records_scanned >= total_available
        )
        coverage = {
            "records_scanned": records_scanned,
            "pages_fetched": pages_fetched,
            "total_available_in_range": total_available,
            "full_range_scanned": full_range_scanned,
        }
        return filtered[:max_results], coverage

    def _fetch_papers_page(self, min_date: str, max_date: str, cursor: int, server: str):
        """Fetch a single cursor-addressed page of papers from the real API."""
        # bioRxiv API endpoint format: /details/{server}/{start}/{end}/{cursor}
        fetch_url = f"{self.base_url}/{server}/{min_date}/{max_date}/{cursor}"

        response = requests.get(fetch_url, timeout=60)
        response.raise_for_status()
        data = response.json()

        papers = []
        for paper in data.get("collection", []):
            papers.append({
                "doi": paper.get("doi", ""),
                "title": paper.get("title", ""),
                "authors": paper.get("authors", ""),
                "category": paper.get("category", ""),
                "date": paper.get("date", ""),
                "abstract": paper.get("abstract", ""),
                "version": paper.get("version", ""),
                "url": f"https://www.biorxiv.org/content/{paper.get('doi', '')}v{paper.get('version', '1')}"
            })

        message = (data.get("messages") or [{}])[0]
        return papers, message

    def _filter_papers(
        self,
        papers: List[Dict],
        query: str,
        category: Optional[str]
    ) -> List[Dict]:
        """Filter papers by query keywords and category."""
        query_lower = query.lower()
        filtered = []

        for paper in papers:
            # Check category filter
            if category and category.lower() not in paper.get("category", "").lower():
                continue

            # Check if query appears in title or abstract
            title_lower = paper.get("title", "").lower()
            abstract_lower = paper.get("abstract", "").lower()

            if query_lower in title_lower or query_lower in abstract_lower:
                filtered.append(paper)

        return filtered
