"""
PDB Tool - Protein Data Bank

Provides access to the Protein Data Bank for experimentally determined
protein structures, structure quality metrics, ligand binding, and structural homologs.

API Documentation: https://www.rcsb.org/docs/programmatic-access/web-services-overview
"""

import httpx
from typing import Optional, Dict, Any
from .base import BioinformaticsTool, ToolResult, run_async


class PDBTool(BioinformaticsTool):
    """
    Protein Data Bank (PDB) experimental structure tool.

    Query experimental protein structures from PDB:
    - Search structures by gene/protein name
    - Structure quality metrics (resolution, R-factor)
    - Ligand binding information
    - Experimental methods (X-ray, NMR, Cryo-EM)
    - Structural annotations and modifications

    PDB is the primary repository for experimentally determined 3D structures
    of biological macromolecules.
    """

    def __init__(self):
        super().__init__()
        self.base_url = "https://data.rcsb.org/rest/v1/core"
        self.search_url = "https://search.rcsb.org/rcsbsearch/v2/query"
        self.version = "PDB REST API v1"

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_pdb_structures",
            "description": "Query PDB for experimentally determined protein structures",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gene_name": {
                        "type": "string",
                        "description": "Gene symbol or protein name (e.g., 'TP53', 'hemoglobin')"
                    },
                    "pdb_id": {
                        "type": "string",
                        "description": "PDB ID (e.g., '1TSR') - alternative to gene_name"
                    },
                    "experimental_method": {
                        "type": "string",
                        "description": "Filter by method: 'all', 'X-ray', 'NMR', 'Cryo-EM' (default: 'all')",
                        "default": "all"
                    },
                    "max_resolution": {
                        "type": "number",
                        "description": "Maximum resolution in Angstroms (e.g., 2.5) - only for X-ray/Cryo-EM",
                        "default": None
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of structures to return (default 20)",
                        "default": 20
                    }
                },
                "required": []
            }
        }

    def real_execute(self, **kwargs) -> ToolResult:
        """Execute real PDB API query."""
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
                "source": "Protein Data Bank",
                "version": self.version,
                "url": self.base_url
            }
        )

    async def _async_query(
        self,
        gene_name: Optional[str] = None,
        pdb_id: Optional[str] = None,
        experimental_method: str = "all",
        max_resolution: Optional[float] = None,
        max_results: int = 20,
        **kwargs
    ) -> Dict[str, Any]:
        """Query PDB REST API for structure information."""
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                if pdb_id:
                    entry_url = f"{self.base_url}/entry/{pdb_id.upper()}"
                    response = await client.get(entry_url)
                    response.raise_for_status()
                    entry_data = response.json()

                    structure = {
                        "pdb_id": entry_data.get("rcsb_id", pdb_id.upper()),
                        "title": entry_data.get("struct", {}).get("title", ""),
                        "experimental_method": entry_data.get("exptl", [{}])[0].get("method", ""),
                        "resolution": entry_data.get("rcsb_entry_info", {}).get("resolution_combined", [None])[0],
                        "deposition_date": entry_data.get("rcsb_accession_info", {}).get("deposit_date", ""),
                        "release_date": entry_data.get("rcsb_accession_info", {}).get("initial_release_date", ""),
                        "organism": entry_data.get("rcsb_entry_info", {}).get("selected_polymer_entity_types", [])
                    }

                    return {
                        "query_type": "pdb_id",
                        "pdb_id": pdb_id.upper(),
                        "structure": structure
                    }

                elif gene_name:
                    search_query = {
                        "query": {
                            "type": "terminal",
                            "service": "text",
                            "parameters": {
                                "attribute": "rcsb_entity_source_organism.rcsb_gene_name.value",
                                "operator": "exact_match",
                                "value": gene_name
                            }
                        },
                        "request_options": {
                            "return_all_hits": False
                        },
                        "return_type": "entry"
                    }

                    response = await client.post(
                        self.search_url,
                        json=search_query,
                        headers={"Content-Type": "application/json"}
                    )
                    response.raise_for_status()
                    # RCSB answers a search with no hits with 204 and an empty body
                    search_data = response.json() if response.status_code != 204 else {}

                    pdb_ids = [hit["identifier"] for hit in search_data.get("result_set", [])]

                    if not pdb_ids:
                        # RCSB full-text search ranks free-text names badly (HIV
                        # capsid first for "major vault protein"), so ask for a
                        # symbol rather than guess.
                        return {"error": f"No PDB structures found for gene symbol '{gene_name}'. "
                                         "The search is an exact gene-symbol match (e.g. 'MVP', "
                                         "not 'major vault protein'); retry with the symbol or a pdb_id."}

                    structures = []
                    for pdb_entry_id in pdb_ids[:max_results]:
                        try:
                            entry_url = f"{self.base_url}/entry/{pdb_entry_id}"
                            response = await client.get(entry_url)
                            response.raise_for_status()
                            entry_data = response.json()

                            exp_method = entry_data.get("exptl", [{}])[0].get("method", "")
                            resolution = entry_data.get("rcsb_entry_info", {}).get("resolution_combined", [None])[0]

                            if experimental_method != "all" and experimental_method.lower() not in exp_method.lower():
                                continue

                            if max_resolution is not None and resolution is not None:
                                if resolution > max_resolution:
                                    continue

                            structure = {
                                "pdb_id": pdb_entry_id,
                                "title": entry_data.get("struct", {}).get("title", ""),
                                "experimental_method": exp_method,
                                "resolution": resolution,
                                "deposition_date": entry_data.get("rcsb_accession_info", {}).get("deposit_date", ""),
                                "release_date": entry_data.get("rcsb_accession_info", {}).get("initial_release_date", ""),
                                "polymer_count": entry_data.get("rcsb_entry_info", {}).get("polymer_entity_count", 0),
                                "ligand_count": entry_data.get("rcsb_entry_info", {}).get("nonpolymer_entity_count", 0)
                            }

                            structures.append(structure)

                        except Exception as e:
                            continue

                    return {
                        "query_type": "gene_name",
                        "gene_name": gene_name,
                        "structure_count": len(structures),
                        "structures": structures
                    }

                else:
                    return {"error": "Either gene_name or pdb_id must be provided"}

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                query_term = pdb_id or gene_name
                return {"error": f"'{query_term}' not found in PDB"}
            return {"error": f"HTTP error from PDB API: {e.response.status_code}"}
        except httpx.RequestError as e:
            return {"error": f"Network error accessing PDB API: {str(e)}"}
        except Exception as e:
            return {"error": f"Error querying PDB: {str(e)}"}
