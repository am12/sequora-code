"""
Ensembl Gene Tool - Comprehensive Gene Metadata

Provides access to Ensembl REST API for comprehensive gene information including
transcripts, orthologs, paralogs, variants, and regulatory features.

API Documentation: https://rest.ensembl.org/documentation
"""

import httpx
import asyncio
from typing import Optional, List, Dict, Any
from .base import BioinformaticsTool, ToolResult, run_async


class EnsemblGeneTool(BioinformaticsTool):
    """
    Ensembl comprehensive gene metadata tool.

    Query detailed gene information from Ensembl:
    - Gene summaries and descriptions
    - All transcript isoforms
    - Ortholog and paralog relationships
    - Variant information
    - Gene tree and phylogeny
    - Cross-references to other databases
    """

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://rest.ensembl.org"
        self.version = "Ensembl REST API"

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_ensembl_gene",
            "description": "Query Ensembl for comprehensive gene metadata including transcripts, orthologs, and variants",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gene_id": {
                        "type": "string",
                        "description": "Gene identifier: symbol (e.g., 'TP53') or Ensembl ID (e.g., 'ENSG00000141510')"
                    },
                    "species": {
                        "type": "string",
                        "description": "Species name (default: 'human')",
                        "default": "human"
                    },
                    "include_transcripts": {
                        "type": "boolean",
                        "description": "Include transcript isoforms (default: true)",
                        "default": True
                    },
                    "include_orthologs": {
                        "type": "boolean",
                        "description": "Include ortholog information (default: true)",
                        "default": True
                    },
                    "include_xrefs": {
                        "type": "boolean",
                        "description": "Include cross-references to other databases (default: true)",
                        "default": True
                    }
                },
                "required": ["gene_id"]
            }
        }

    def real_execute(self, **kwargs) -> ToolResult:
        """Execute real Ensembl API query."""
        result = run_async(self._async_query(**kwargs))

        if "error" in result:
            return ToolResult(
                success=False,
                error=result["error"],
                data={}
            )

        return ToolResult(
            success=True,
            data=result,
            metadata={
                "source": "Ensembl",
                "version": self.version,
                "url": self.base_url
            }
        )

    async def _async_query(
        self,
        gene_id: Optional[str] = None,
        gene_name: Optional[str] = None,
        species: str = "human",
        include_transcripts: bool = True,
        include_orthologs: bool = True,
        include_xrefs: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """Query Ensembl API for gene information."""
        # Resolve which identifier to use
        identifier = gene_id or gene_name
        if not identifier:
            return {"error": "Either gene_id or gene_name must be provided"}

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                headers = {"Content-Type": "application/json"}

                # Ensembl IDs (ENSG...) require the /lookup/id/ endpoint.
                # Gene symbols use /lookup/symbol/{species}/{name}.
                # Strip version suffix (e.g., ENSG00000141510.5 → ENSG00000141510)
                params = {"expand": "1"} if include_transcripts else {}
                if identifier.upper().startswith("ENSG") or identifier.upper().startswith("ENS"):
                    identifier = identifier.split(".")[0]
                    lookup_url = f"{self.base_url}/lookup/id/{identifier}"
                else:
                    lookup_url = f"{self.base_url}/lookup/symbol/{species}/{identifier}"

                response = await client.get(lookup_url, headers=headers, params=params)
                response.raise_for_status()
                gene_data = response.json()

                if not gene_data:
                    return {"error": f"Gene '{identifier}' not found in Ensembl for species '{species}'"}

                # Extract basic gene information
                ensembl_id = gene_data.get("id", "")
                display_name = gene_data.get("display_name", identifier)
                description = gene_data.get("description", "")
                chromosome = gene_data.get("seq_region_name", "")
                start = gene_data.get("start", 0)
                end = gene_data.get("end", 0)
                strand = gene_data.get("strand", 0)
                biotype = gene_data.get("biotype", "")

                # Parse transcripts
                transcripts = []
                if include_transcripts and "Transcript" in gene_data:
                    for transcript in gene_data["Transcript"]:
                        transcripts.append({
                            "transcript_id": transcript.get("id", ""),
                            "display_name": transcript.get("display_name", ""),
                            "biotype": transcript.get("biotype", ""),
                            "is_canonical": transcript.get("is_canonical", 0) == 1,
                            "length": transcript.get("length", 0),
                            "translation_id": transcript.get("Translation", {}).get("id", "") if "Translation" in transcript else None
                        })

                # Get orthologs
                orthologs = []
                if include_orthologs:
                    orthologs = await self._get_orthologs(client, ensembl_id, headers)

                # Get cross-references
                xrefs = []
                if include_xrefs:
                    xrefs = await self._get_xrefs(client, ensembl_id, headers)

                return {
                    "gene_id": identifier,
                    "ensembl_id": ensembl_id,
                    "display_name": display_name,
                    "description": description,
                    "species": species,
                    "chromosome": chromosome,
                    "start": start,
                    "end": end,
                    "strand": "+" if strand == 1 else "-" if strand == -1 else ".",
                    "biotype": biotype,
                    "length": end - start + 1,
                    "transcript_count": len(transcripts),
                    "transcripts": transcripts,
                    "ortholog_count": len(orthologs),
                    "orthologs": orthologs,
                    "xrefs": xrefs
                }

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return {"error": f"Gene '{identifier}' not found in Ensembl"}
            return {"error": f"HTTP error from Ensembl API: {e.response.status_code}"}
        except httpx.RequestError as e:
            return {"error": f"Network error accessing Ensembl API: {str(e)}"}
        except Exception as e:
            return {"error": f"Error querying Ensembl: {str(e)}"}

    async def _get_orthologs(
        self,
        client: httpx.AsyncClient,
        ensembl_id: str,
        headers: Dict
    ) -> List[Dict]:
        """Get ortholog information."""
        try:
            url = f"{self.base_url}/homology/id/{ensembl_id}"
            params = {"type": "orthologues", "format": "condensed"}

            response = await client.get(url, headers=headers, params=params)
            response.raise_for_status()
            data = response.json()

            orthologs = []
            if "data" in data and data["data"]:
                for homology in data["data"][0].get("homologies", []):
                    target = homology.get("target", {})
                    orthologs.append({
                        "species": target.get("species", ""),
                        "gene_id": target.get("id", ""),
                        "protein_id": target.get("protein_id", ""),
                        "perc_identity": homology.get("target", {}).get("perc_id", 0),
                        "orthology_type": homology.get("type", "")
                    })

            return orthologs[:10]  # Limit to top 10

        except Exception:
            return []

    async def _get_xrefs(
        self,
        client: httpx.AsyncClient,
        ensembl_id: str,
        headers: Dict
    ) -> List[Dict]:
        """Get cross-references to other databases."""
        try:
            url = f"{self.base_url}/xrefs/id/{ensembl_id}"

            response = await client.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()

            xrefs = []
            for xref in data[:20]:  # Limit to 20
                xrefs.append({
                    "database": xref.get("dbname", ""),
                    "primary_id": xref.get("primary_id", ""),
                    "display_id": xref.get("display_id", ""),
                    "description": xref.get("description", "")
                })

            return xrefs

        except Exception:
            return []

    def mock_execute(self, **kwargs) -> ToolResult:
        """Return realistic mock Ensembl gene data."""
        gene_id = kwargs.get("gene_id", "TP53")
        species = kwargs.get("species", "human")
        include_transcripts = kwargs.get("include_transcripts", True)
        include_orthologs = kwargs.get("include_orthologs", True)
        include_xrefs = kwargs.get("include_xrefs", True)

        mock_transcripts = [
            {
                "transcript_id": "ENST00000269305",
                "display_name": "TP53-201",
                "biotype": "protein_coding",
                "is_canonical": True,
                "length": 2591,
                "translation_id": "ENSP00000269305"
            },
            {
                "transcript_id": "ENST00000420246",
                "display_name": "TP53-202",
                "biotype": "protein_coding",
                "is_canonical": False,
                "length": 1344,
                "translation_id": "ENSP00000391127"
            }
        ]

        mock_orthologs = [
            {
                "species": "mus_musculus",
                "gene_id": "ENSMUSG00000059552",
                "protein_id": "ENSMUSP00000061889",
                "perc_identity": 79.5,
                "orthology_type": "ortholog_one2one"
            },
            {
                "species": "rattus_norvegicus",
                "gene_id": "ENSRNOG00000010756",
                "protein_id": "ENSRNOP00000014384",
                "perc_identity": 78.2,
                "orthology_type": "ortholog_one2one"
            }
        ]

        mock_xrefs = [
            {"database": "UniProtKB/Swiss-Prot", "primary_id": "P04637", "display_id": "P53_HUMAN", "description": "Cellular tumor antigen p53"},
            {"database": "HGNC", "primary_id": "HGNC:11998", "display_id": "TP53", "description": "tumor protein p53"},
            {"database": "OMIM", "primary_id": "191170", "display_id": "TP53", "description": "Tumor protein p53"}
        ]

        return ToolResult(
            success=True,
            data={
                "gene_id": gene_id,
                "ensembl_id": "ENSG00000141510",
                "display_name": "TP53",
                "description": "tumor protein p53",
                "species": species,
                "chromosome": "17",
                "start": 7661779,
                "end": 7687550,
                "strand": "-",
                "biotype": "protein_coding",
                "length": 25772,
                "transcript_count": len(mock_transcripts) if include_transcripts else 0,
                "transcripts": mock_transcripts if include_transcripts else [],
                "ortholog_count": len(mock_orthologs) if include_orthologs else 0,
                "orthologs": mock_orthologs if include_orthologs else [],
                "xrefs": mock_xrefs if include_xrefs else []
            },
            metadata={"mock": True, "source": "Ensembl"}
        )
