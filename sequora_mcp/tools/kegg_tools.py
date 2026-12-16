"""
KEGG (Kyoto Encyclopedia of Genes and Genomes) Database Tools

Provides access to KEGG pathway and metabolism databases.
"""

import requests
from typing import Optional, List, Dict
from .base import BioinformaticsTool, ToolResult


class KEGGPathwayTool(BioinformaticsTool):
    """Query KEGG database for pathway information."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://rest.kegg.jp"

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "query_kegg_pathway",
            "description": "Query KEGG database for pathway information. Find pathways by gene name or get details for a specific pathway ID.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "pathway_id": {
                        "type": "string",
                        "description": "KEGG pathway ID (e.g., 'hsa04110' for cell cycle)"
                    },
                    "gene_name": {
                        "type": "string",
                        "description": "Gene symbol to find associated pathways"
                    },
                    "organism": {
                        "type": "string",
                        "description": "Organism code (hsa=human, mmu=mouse, etc.)",
                        "default": "hsa"
                    },
                    "include_genes": {
                        "type": "boolean",
                        "description": "Include list of genes in pathway",
                        "default": True
                    }
                },
                "required": []
            }
        }

    def real_execute(
        self,
        pathway_id: Optional[str] = None,
        gene_name: Optional[str] = None,
        organism: str = "hsa",
        include_genes: bool = True,
        **kwargs
    ) -> ToolResult:
        """
        Execute real KEGG query via API.

        Args:
            pathway_id: KEGG pathway ID (e.g., 'hsa04110' for cell cycle)
            gene_name: Gene symbol to find associated pathways
            organism: Organism code (hsa=human, mmu=mouse, etc.)
            include_genes: Include list of genes in pathway

        Returns:
            ToolResult with pathway information
        """
        try:
            if gene_name:
                # Find pathways containing this gene
                result = self._find_pathways_by_gene(gene_name, organism)
            elif pathway_id:
                # Get specific pathway details
                result = self._get_pathway_details(pathway_id, include_genes)
            else:
                return ToolResult(
                    success=False,
                    data=None,
                    error="Must provide either pathway_id or gene_name"
                )

            return ToolResult(
                success=True,
                data=result,
                metadata={"source": "KEGG", "organism": organism}
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"KEGG query failed: {type(e).__name__}: {e}"
            )

    def mock_execute(
        self,
        pathway_id: Optional[str] = None,
        gene_name: Optional[str] = None,
        organism: str = "hsa",
        include_genes: bool = True,
        **kwargs
    ) -> ToolResult:
        """Mock execution for testing."""
        if gene_name:
            mock_data = {
                "gene": gene_name,
                "gene_id": f"hsa:1234",
                "pathways": [
                    {
                        "pathway_id": "hsa04110",
                        "name": "Cell cycle - Homo sapiens (human)"
                    },
                    {
                        "pathway_id": "hsa04115",
                        "name": "p53 signaling pathway - Homo sapiens (human)"
                    }
                ],
                "count": 2
            }
        else:
            mock_data = {
                "pathway_id": pathway_id or "hsa04110",
                "name": "Cell cycle - Homo sapiens (human)",
                "description": "Cell cycle pathway",
                "class": "Cellular Processes; Cell growth and death",
                "genes": [
                    {"gene_id": "1019", "name": "CDK4; cyclin dependent kinase 4"},
                    {"gene_id": "1021", "name": "CDK6; cyclin dependent kinase 6"}
                ]
            }

        return ToolResult(
            success=True,
            data=mock_data,
            metadata={"source": "KEGG (mock)", "organism": organism}
        )

    @staticmethod
    def _parse_kegg_find_line(entry_line: str):
        """Parse one line of KEGG /find output into (gene_id, [symbols]).

        A line looks like:
            hsa:7157\tTP53, BCC7, BMFS5, LFS1, P53, TRP53; cellular tumor antigen p53 isoform a
        The SYMBOL segment (before the first ';') lists the primary symbol
        first, followed by aliases, comma-separated.
        """
        parts = entry_line.split('\t')
        gene_id = parts[0].strip() if parts else ""
        rest = parts[1] if len(parts) > 1 else ""
        symbol_part = rest.split(';', 1)[0]
        symbols = [s.strip() for s in symbol_part.split(',') if s.strip()]
        return gene_id, symbols

    def _resolve_exact_gene(self, gene_name: str, gene_entries: List[str]):
        """Resolve the KEGG gene entry whose SYMBOL field exactly matches gene_name.

        KEGG's /find endpoint is a loose text search over gene names/symbols/
        descriptions, not an exact-symbol lookup -- e.g. /find/hsa/TP53 returns
        TP53BP2 (hsa:7159) as the FIRST hit, ahead of the real TP53 (hsa:7157),
        because both entries mention "TP53" in their symbol/description text.
        Blindly taking the first hit silently resolves to the wrong gene.

        Returns (gene_id, matched_symbol, candidate_summaries). gene_id is
        None if no entry's symbol list contains an exact (case-insensitive)
        match for gene_name -- callers must not fall back to a guess in that
        case.
        """
        target = gene_name.strip().upper()
        exact_matches = []  # (gene_id, matched_symbol, is_primary)
        candidates = []
        for line in gene_entries:
            if not line:
                continue
            gene_id, symbols = self._parse_kegg_find_line(line)
            if len(candidates) < 10:
                candidates.append(f"{gene_id} ({', '.join(symbols[:4])})")
            for idx, sym in enumerate(symbols):
                if sym.upper() == target:
                    exact_matches.append((gene_id, sym, idx == 0))
                    break

        if not exact_matches:
            return None, None, candidates

        # Prefer a match on the primary (first-listed) symbol if more than
        # one entry happens to carry the exact symbol as an alias.
        for gene_id, sym, is_primary in exact_matches:
            if is_primary:
                return gene_id, sym, candidates
        gene_id, sym, _ = exact_matches[0]
        return gene_id, sym, candidates

    def _find_pathways_by_gene(self, gene_name: str, organism: str) -> Dict:
        """Find pathways containing a gene."""
        # First, find the KEGG gene ID via a loose text search, then verify
        # the resolved entry's symbol actually matches (see _resolve_exact_gene).
        gene_query_url = f"{self.base_url}/find/{organism}/{gene_name}"
        response = requests.get(gene_query_url, timeout=30)
        response.raise_for_status()

        gene_entries = [line for line in response.text.strip().split('\n') if line]
        if not gene_entries:
            return {
                "gene": gene_name,
                "pathways": [],
                "message": "No KEGG entry found for this gene"
            }

        gene_id, matched_symbol, candidates = self._resolve_exact_gene(gene_name, gene_entries)

        if gene_id is None:
            return {
                "gene": gene_name,
                "gene_id": None,
                "pathways": [],
                "message": (
                    f"KEGG text search for '{gene_name}' in organism '{organism}' returned "
                    f"{len(gene_entries)} hit(s), but none has '{gene_name}' as an exact gene "
                    f"symbol -- refusing to guess which one is correct. Top candidates: "
                    f"{candidates}"
                ),
            }

        # Get pathways for this gene
        pathway_url = f"{self.base_url}/link/pathway/{gene_id}"
        response = requests.get(pathway_url, timeout=30)

        if response.status_code == 404:
            return {
                "gene": gene_name,
                "gene_id": gene_id,
                "matched_symbol": matched_symbol,
                "pathways": []
            }

        response.raise_for_status()

        # Parse pathway IDs first
        pathway_ids = []
        for line in response.text.strip().split('\n'):
            if line:
                parts = line.split('\t')
                if len(parts) >= 2:
                    pathway_ids.append(parts[1].replace('path:', ''))

        # Resolve pathway names in a single bulk call rather than one
        # request per pathway: KEGG's /list/{single_pathway_id} now 404s
        # (it used to work), silently making every "name" fall back to just
        # the bare id. /list/pathway/{organism} still works and returns
        # every pathway for that organism in one response; build a lookup
        # from that instead of N sequential (and now-broken) requests.
        name_lookup: Dict[str, str] = {}
        if pathway_ids:
            list_url = f"{self.base_url}/list/pathway/{organism}"
            list_response = requests.get(list_url, timeout=30)
            if list_response.status_code == 200:
                for line in list_response.text.strip().split('\n'):
                    if not line:
                        continue
                    parts = line.split('\t')
                    if len(parts) >= 2:
                        name_lookup[parts[0].replace('path:', '')] = parts[1]

        pathways = [
            {"pathway_id": pid, "name": name_lookup.get(pid, pid)}
            for pid in pathway_ids
        ]

        return {
            "gene": gene_name,
            "gene_id": gene_id,
            "matched_symbol": matched_symbol,
            "pathways": pathways,
            "count": len(pathways)
        }

    def _get_pathway_details(self, pathway_id: str, include_genes: bool) -> Dict:
        """Get detailed information about a pathway."""
        # Get pathway entry
        entry_url = f"{self.base_url}/get/{pathway_id}"
        response = requests.get(entry_url, timeout=30)
        response.raise_for_status()

        entry_text = response.text

        # Parse pathway information
        pathway_info = {
            "pathway_id": pathway_id,
            "name": "",
            "description": "",
            "class": "",
            "genes": []
        }

        # Simple parser for KEGG format
        current_section = None
        for line in entry_text.split('\n'):
            if line.startswith('NAME'):
                pathway_info['name'] = line.replace('NAME', '').strip()
            elif line.startswith('DESCRIPTION'):
                pathway_info['description'] = line.replace('DESCRIPTION', '').strip()
            elif line.startswith('CLASS'):
                pathway_info['class'] = line.replace('CLASS', '').strip()
            elif line.startswith('GENE') and include_genes:
                current_section = 'GENE'
            elif current_section == 'GENE' and line.startswith('   '):
                # Gene entry
                gene_line = line.strip()
                if gene_line:
                    parts = gene_line.split(';')
                    if parts:
                        gene_id_name = parts[0].strip().split(None, 1)
                        if len(gene_id_name) >= 2:
                            pathway_info['genes'].append({
                                'gene_id': gene_id_name[0],
                                'name': gene_id_name[1]
                            })

        return pathway_info
