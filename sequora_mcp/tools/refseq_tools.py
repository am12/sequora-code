"""
NCBI RefSeq database query tools.

Provides access to RefSeq for curated gene and transcript annotations.
"""
import httpx
import xml.etree.ElementTree as ET
from typing import Dict, Optional
from .base import BioinformaticsTool, ToolResult, run_async
from ..middleware.auth import load_key


EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NCBI_DATASETS_API = "https://api.ncbi.nlm.nih.gov/datasets/v2alpha"


class QueryRefSeqTool(BioinformaticsTool):
    """
    Query NCBI RefSeq database for gene annotations.

    RefSeq provides curated, non-redundant sequence data for genomes,
    transcripts, and proteins.
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_refseq",
            "description": "Query NCBI RefSeq for curated gene and transcript annotations. Search by gene name, RefSeq accession, or sequence. Returns gene info, transcripts, and GO terms.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gene_name": {
                        "type": "string",
                        "description": "Gene symbol (e.g., 'TP53', 'BRCA1')"
                    },
                    "accession": {
                        "type": "string",
                        "description": "RefSeq accession number (e.g., 'NM_000546', 'NP_000537')"
                    },
                    "organism": {
                        "type": "string",
                        "description": "Organism name (e.g., 'Homo sapiens', 'human')",
                        "default": "Homo sapiens"
                    },
                    "include_sequence": {
                        "type": "boolean",
                        "description": "Include nucleotide/protein sequence in results (default false)",
                        "default": False
                    }
                },
                "required": []
            }
        }

    def real_execute(
        self,
        gene_name: Optional[str] = None,
        accession: Optional[str] = None,
        organism: str = "Homo sapiens",
        include_sequence: bool = False,
        **kwargs
    ) -> ToolResult:
        """Execute real RefSeq query."""
        # Ignore extra parameters like max_results (agent sometimes passes these)
        try:
            if not gene_name and not accession:
                return ToolResult(
                    success=False,
                    data=None,
                    error="Must provide either gene_name or accession"
                )

            result = run_async(
                self._async_query(gene_name, accession, organism, include_sequence)
            )

            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(success=True, data=result)
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"RefSeq query failed: {type(e).__name__}: {e}"
            )

    async def _async_query(
        self,
        gene_name: Optional[str],
        accession: Optional[str],
        organism: str,
        include_sequence: bool
    ) -> Dict:
        """Async RefSeq query implementation."""
        async with httpx.AsyncClient(timeout=60.0) as client:
            if accession:
                return await self._fetch_by_accession(
                    client, accession, include_sequence
                )
            else:
                return await self._search_by_gene(
                    client, gene_name, organism, include_sequence
                )

    async def _search_by_gene(
        self,
        client: httpx.AsyncClient,
        gene_name: str,
        organism: str,
        include_sequence: bool
    ) -> Dict:
        """Search RefSeq by gene name."""
        search_url = f"{EUTILS_BASE}/esearch.fcgi"

        query = f"{gene_name}[Gene Name] AND {organism}[Organism] AND refseq[Filter]"

        params = {
            "db": "nuccore",
            "term": query,
            "retmode": "json",
            "retmax": 5,
            "sort": "relevance"
        }
        # NCBI_API_KEY is optional (E-utilities work anonymously) but raises
        # the rate limit from 3 req/s to 10 req/s when present.
        ncbi_key = load_key("ncbi")
        if ncbi_key:
            params["api_key"] = ncbi_key

        response = await client.get(search_url, params=params)
        response.raise_for_status()
        search_data = response.json()

        result = search_data.get("esearchresult", {})
        ids = result.get("idlist", [])

        if not ids:
            return {
                "error": f"No RefSeq entries found for gene: {gene_name} in {organism}"
            }

        return await self._fetch_by_id(client, ids[0], include_sequence, gene_name)

    async def _fetch_by_accession(
        self,
        client: httpx.AsyncClient,
        accession: str,
        include_sequence: bool
    ) -> Dict:
        """Fetch RefSeq entry by accession."""
        search_url = f"{EUTILS_BASE}/esearch.fcgi"
        params = {
            "db": "nuccore",
            "term": f"{accession}[Accession]",
            "retmode": "json"
        }
        ncbi_key = load_key("ncbi")
        if ncbi_key:
            params["api_key"] = ncbi_key

        response = await client.get(search_url, params=params)
        response.raise_for_status()
        search_data = response.json()

        ids = search_data.get("esearchresult", {}).get("idlist", [])
        if not ids:
            return {"error": f"Accession not found: {accession}"}

        return await self._fetch_by_id(client, ids[0], include_sequence, None)

    async def _fetch_by_id(
        self,
        client: httpx.AsyncClient,
        ncbi_id: str,
        include_sequence: bool,
        gene_name: Optional[str]
    ) -> Dict:
        """Fetch full RefSeq entry by NCBI ID."""
        # Fetch GenBank format (includes all annotations)
        fetch_url = f"{EUTILS_BASE}/efetch.fcgi"
        params = {
            "db": "nuccore",
            "id": ncbi_id,
            "rettype": "gb",
            "retmode": "xml"
        }
        ncbi_key = load_key("ncbi")
        if ncbi_key:
            params["api_key"] = ncbi_key

        response = await client.get(fetch_url, params=params)
        response.raise_for_status()

        return self._parse_genbank_xml(response.text, include_sequence, gene_name)

    def _parse_genbank_xml(
        self, xml_text: str, include_sequence: bool, gene_name: Optional[str]
    ) -> Dict:
        """Parse GenBank XML format."""
        try:
            root = ET.fromstring(xml_text)

            result = {}

            seq_elem = root.find(".//GBSeq")
            if seq_elem is None:
                return {"error": "Failed to parse GenBank XML"}

            result["accession"] = self._get_xml_text(seq_elem, "GBSeq_primary-accession")
            result["version"] = self._get_xml_text(seq_elem, "GBSeq_accession-version")
            result["description"] = self._get_xml_text(seq_elem, "GBSeq_definition")
            result["organism"] = self._get_xml_text(seq_elem, "GBSeq_organism")
            result["length"] = int(self._get_xml_text(seq_elem, "GBSeq_length") or 0)

            features = []
            gene_info = {}

            for feature in seq_elem.findall(".//GBFeature"):
                feature_key = self._get_xml_text(feature, "GBFeature_key")

                feature_data = {
                    "type": feature_key,
                    "location": self._get_xml_text(feature, "GBFeature_location"),
                    "qualifiers": {}
                }

                for qual in feature.findall(".//GBQualifier"):
                    qual_name = self._get_xml_text(qual, "GBQualifier_name")
                    qual_value = self._get_xml_text(qual, "GBQualifier_value")
                    feature_data["qualifiers"][qual_name] = qual_value

                features.append(feature_data)

                if feature_key == "gene":
                    gene_info["gene_name"] = feature_data["qualifiers"].get("gene", "")
                    gene_info["locus_tag"] = feature_data["qualifiers"].get("locus_tag", "")
                    gene_info["gene_synonym"] = feature_data["qualifiers"].get("gene_synonym", "")

                if feature_key == "CDS":
                    result["protein_id"] = feature_data["qualifiers"].get("protein_id", "")
                    result["product"] = feature_data["qualifiers"].get("product", "")

            result["gene_info"] = gene_info
            result["features"] = features

            if include_sequence:
                result["sequence"] = self._get_xml_text(seq_elem, "GBSeq_sequence").upper()

            return result

        except Exception as e:
            return {"error": f"Failed to parse GenBank data: {str(e)}"}

    def _get_xml_text(self, root, xpath: str) -> str:
        """Get text from XML element."""
        elem = root.find(xpath) if not xpath.startswith(".//") else root.find(xpath)
        if elem is not None and elem.text:
            return elem.text.strip()
        return ""
