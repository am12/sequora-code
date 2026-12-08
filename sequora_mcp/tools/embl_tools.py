"""
EMBL/ENA (European Nucleotide Archive) database tools.

Provides access to EMBL nucleotide sequence database and metadata.
"""
import httpx
import asyncio
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional
from .base import BioinformaticsTool, ToolResult, run_async


ENA_API = "https://www.ebi.ac.uk/ena/browser/api"
ENA_SEARCH = "https://www.ebi.ac.uk/ena/portal/api/search"


class QueryEmblTool(BioinformaticsTool):
    """
    Query EMBL/ENA database for nucleotide sequences and annotations.

    Searches the European Nucleotide Archive for sequences by accession,
    keyword, organism, or gene name.
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_embl",
            "description": "Query EMBL/ENA (European Nucleotide Archive) for nucleotide sequences and annotations. Search by accession, gene name, organism, or keyword.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "accession": {
                        "type": "string",
                        "description": "EMBL/GenBank accession number (e.g., 'M10051', 'AF293820')"
                    },
                    "query": {
                        "type": "string",
                        "description": "Free text search query (gene name, organism, or keyword)"
                    },
                    "organism": {
                        "type": "string",
                        "description": "Organism name filter (e.g., 'Homo sapiens', 'human')"
                    },
                    "gene": {
                        "type": "string",
                        "description": "Gene name filter (e.g., 'TP53', 'BRCA1')"
                    },
                    "data_class": {
                        "type": "string",
                        "description": "EMBL data class filter",
                        "enum": ["STD", "CON", "PAT", "EST", "GSS", "HTC", "HTG", "MGA", "WGS", "TSA", "STS", "SYN"],
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results to return (default 10)",
                        "default": 10
                    },
                    "include_sequence": {
                        "type": "boolean",
                        "description": "Include full sequence in results (default false for faster queries)",
                        "default": False
                    }
                },
                "required": []
            }
        }

    def real_execute(
        self,
        accession: Optional[str] = None,
        query: Optional[str] = None,
        organism: Optional[str] = None,
        gene: Optional[str] = None,
        data_class: Optional[str] = None,
        max_results: int = 10,
        include_sequence: bool = False
    ) -> ToolResult:
        """Execute real EMBL query."""
        try:
            # If accession provided, fetch directly
            if accession:
                result = run_async(self._async_fetch_entry(accession, include_sequence))
            else:
                result = run_async(
                    self._async_search(
                        query, organism, gene, data_class, max_results, include_sequence
                    )
                )

            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(success=True, data=result)
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"EMBL query failed: {type(e).__name__}: {e}"
            )

    async def _async_fetch_entry(self, accession: str, include_sequence: bool) -> Dict:
        """Fetch a specific EMBL entry by accession."""
        async with httpx.AsyncClient(timeout=30.0) as client:
            # Fetch entry in EMBL flat file format
            url = f"{ENA_API}/embl/{accession}"
            params = {"download": "false"}

            response = await client.get(url, params=params)
            if response.status_code == 404:
                return {"error": f"Accession not found: {accession}"}

            response.raise_for_status()

            # Parse EMBL flat file format
            entry = self._parse_embl_flatfile(response.text, accession, include_sequence)

            return {
                "query_type": "accession",
                "accession": accession,
                "entry": entry
            }

    async def _async_search(
        self,
        query: Optional[str],
        organism: Optional[str],
        gene: Optional[str],
        data_class: Optional[str],
        max_results: int,
        include_sequence: bool
    ) -> Dict:
        """Search EMBL database."""
        async with httpx.AsyncClient(timeout=30.0) as client:
            # Build search query using correct ENA syntax
            search_parts = []

            # Use gene/query for description search
            if gene:
                search_parts.append(f'description={gene}')
            elif query:
                search_parts.append(f'description={query}')

            # Convert organism to taxonomy ID or use tax_eq
            if organism:
                # Map common organism names to tax IDs
                organism_lower = organism.lower()
                if organism_lower in ['homo sapiens', 'human']:
                    search_parts.append('tax_eq(9606)')
                elif organism_lower in ['mus musculus', 'mouse']:
                    search_parts.append('tax_eq(10090)')
                elif organism_lower in ['rattus norvegicus', 'rat']:
                    search_parts.append('tax_eq(10116)')
                elif organism_lower in ['drosophila melanogaster', 'fly']:
                    search_parts.append('tax_eq(7227)')
                elif organism_lower in ['caenorhabditis elegans', 'worm']:
                    search_parts.append('tax_eq(6239)')
                elif organism_lower in ['saccharomyces cerevisiae', 'yeast']:
                    search_parts.append('tax_eq(4932)')
                elif organism_lower in ['escherichia coli', 'e. coli', 'e coli']:
                    search_parts.append('tax_eq(562)')
                else:
                    # For other organisms, try keyword search
                    search_parts.append(f'keywords={organism}')

            # Data class filter
            if data_class:
                search_parts.append(f'dataclass={data_class}')

            if not search_parts:
                return {"error": "Must provide at least one search parameter (gene, query, or organism)"}

            search_query = " AND ".join(search_parts)

            # Execute search with correct field names
            params = {
                "result": "sequence",
                "query": search_query,
                "limit": max_results,
                "format": "json",
                "fields": "accession,description,scientific_name,mol_type,base_count,first_public,last_updated"
            }

            response = await client.get(ENA_SEARCH, params=params)
            response.raise_for_status()

            try:
                data = response.json()
            except:
                return {"error": "Failed to parse ENA response"}

            # Parse results
            entries = []
            for item in data:
                entry = {
                    "accession": item.get("accession", ""),
                    "description": item.get("description", ""),
                    "organism": item.get("scientific_name", ""),
                    "mol_type": item.get("mol_type", ""),
                    "length": int(item.get("base_count", 0)) if item.get("base_count") else 0,
                    "first_public": item.get("first_public", ""),
                    "last_updated": item.get("last_updated", "")
                }

                # Fetch sequence if requested
                if include_sequence and entry["accession"]:
                    seq_url = f"{ENA_API}/fasta/{entry['accession']}"
                    seq_response = await client.get(seq_url)
                    if seq_response.status_code == 200:
                        # Parse FASTA
                        fasta_lines = seq_response.text.strip().split('\n')
                        if len(fasta_lines) > 1:
                            entry["sequence"] = ''.join(fasta_lines[1:])

                entries.append(entry)

            return {
                "query_type": "search",
                "query": search_query,
                "total_found": len(entries),
                "returned": len(entries),
                "entries": entries
            }

    def _parse_embl_flatfile(self, text: str, accession: str, include_sequence: bool) -> Dict:
        """Parse EMBL flat file format."""
        entry = {
            "accession": accession,
            "description": "",
            "organism": "",
            "length": 0,
            "mol_type": "",
            "keywords": []
        }

        lines = text.strip().split('\n')

        for line in lines:
            if not line or len(line) < 2:
                continue

            prefix = line[:2]
            content = line[5:].strip() if len(line) > 5 else ""

            if prefix == 'ID':
                # ID line: ID   M10051; SV 1; linear; mRNA; STD; HUM; 4723 BP.
                parts = content.split(';')
                if len(parts) >= 7:
                    try:
                        bp_info = parts[6].strip().split()
                        if bp_info and bp_info[0].isdigit():
                            entry["length"] = int(bp_info[0])
                    except:
                        pass
            elif prefix == 'DE':
                # Description
                entry["description"] += content + " "
            elif prefix == 'OS':
                # Organism
                entry["organism"] += content + " "
            elif prefix == 'KW':
                # Keywords
                kw = content.replace('.', '').strip()
                if kw:
                    entry["keywords"].append(kw)
            elif prefix == 'FT':
                # Features - could parse but skipping for now
                pass

        # Clean up fields
        entry["description"] = entry["description"].strip()
        entry["organism"] = entry["organism"].strip()

        # Fetch sequence if requested
        if include_sequence:
            # Extract sequence from SQ section
            in_sequence = False
            sequence_lines = []
            for line in lines:
                if line.startswith('SQ'):
                    in_sequence = True
                    continue
                if line.startswith('//'):
                    break
                if in_sequence:
                    # Remove line numbers and spaces
                    seq = ''.join(line.split()[:-1])  # Remove count at end
                    sequence_lines.append(seq)

            if sequence_lines:
                entry["sequence"] = ''.join(sequence_lines).upper()

        return entry

    def _parse_embl_xml(self, xml_text: str, include_sequence: bool) -> Dict:
        """Parse EMBL XML entry."""
        try:
            root = ET.fromstring(xml_text)

            entry = {}

            # Extract basic info
            entry["accession"] = self._get_xml_text(root, ".//primaryAccession")
            entry["description"] = self._get_xml_text(root, ".//description")
            entry["organism"] = self._get_xml_text(root, ".//organism/scientificName")
            entry["length"] = self._get_xml_text(root, ".//sequence[@length]")

            # Extract features
            features = []
            for feature_elem in root.findall(".//feature"):
                feature = {
                    "type": feature_elem.get("name", ""),
                    "location": self._get_xml_text(feature_elem, ".//location"),
                }
                # Get qualifiers
                qualifiers = {}
                for qual in feature_elem.findall(".//qualifier"):
                    name = qual.get("name", "")
                    value = self._get_xml_text(qual, ".//value")
                    qualifiers[name] = value

                if qualifiers:
                    feature["qualifiers"] = qualifiers

                features.append(feature)

            if features:
                entry["features"] = features

            # Get sequence if requested
            if include_sequence:
                seq_elem = root.find(".//sequence")
                if seq_elem is not None and seq_elem.text:
                    entry["sequence"] = seq_elem.text.replace('\n', '').replace(' ', '').upper()

            return entry

        except Exception as e:
            return {"error": f"Failed to parse XML: {str(e)}"}

    def _get_xml_text(self, root, xpath: str) -> str:
        """Get text from XML element."""
        elem = root.find(xpath)
        if elem is not None:
            return elem.text.strip() if elem.text else ""
        return ""

    def mock_execute(self, **kwargs) -> ToolResult:
        """Mock EMBL query."""
        accession = kwargs.get("accession")
        include_sequence = kwargs.get("include_sequence", False)

        if accession:
            # Mock single entry fetch
            entry = {
                "accession": accession,
                "description": "Homo sapiens TP53 gene, complete cds",
                "organism": "Homo sapiens",
                "gene": "TP53",
                "mol_type": "genomic DNA",
                "length": 20000,
                "first_public": "1985-01-01",
                "last_updated": "2024-01-15"
            }

            if include_sequence:
                entry["sequence"] = "ATGCGATCGATCGATCG" * 100  # Mock sequence

            return ToolResult(
                success=True,
                data={
                    "query_type": "accession",
                    "accession": accession,
                    "entry": entry
                },
                metadata={"mock": True}
            )
        else:
            # Mock search
            return ToolResult(
                success=True,
                data={
                    "query_type": "search",
                    "query": kwargs.get("query", ""),
                    "total_found": 1,
                    "returned": 1,
                    "entries": [
                        {
                            "accession": "M10051",
                            "description": "Human gene for tumor protein p53",
                            "organism": "Homo sapiens",
                            "gene": "TP53",
                            "mol_type": "genomic DNA",
                            "length": 19149,
                            "first_public": "1985-03-22",
                            "last_updated": "2023-11-30"
                        }
                    ]
                },
                metadata={"mock": True}
            )
