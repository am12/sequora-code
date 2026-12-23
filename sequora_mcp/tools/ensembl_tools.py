"""
Ensembl Gene Tool - Comprehensive Gene Metadata

Provides access to Ensembl REST API for comprehensive gene information including
transcripts, orthologs, paralogs, variants, and regulatory features.

API Documentation: https://rest.ensembl.org/documentation
"""

import httpx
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

    def __init__(self):
        super().__init__()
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

                ensembl_id = gene_data.get("id", "")
                display_name = gene_data.get("display_name", identifier)
                description = gene_data.get("description", "")
                chromosome = gene_data.get("seq_region_name", "")
                start = gene_data.get("start", 0)
                end = gene_data.get("end", 0)
                strand = gene_data.get("strand", 0)
                biotype = gene_data.get("biotype", "")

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

                orthologs = []
                if include_orthologs:
                    orthologs = await self._get_orthologs(client, ensembl_id, headers)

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
