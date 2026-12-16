"""
PDB Tool - Protein Data Bank

Provides access to the Protein Data Bank for experimentally determined
protein structures, structure quality metrics, ligand binding, and structural homologs.

API Documentation: https://www.rcsb.org/docs/programmatic-access/web-services-overview
"""

import httpx
import asyncio
from typing import Optional, List, Dict, Any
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

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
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
                    # Query specific PDB entry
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
                    # Search for structures by gene name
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

                    # Get details for each structure
                    structures = []
                    for pdb_entry_id in pdb_ids[:max_results]:
                        try:
                            entry_url = f"{self.base_url}/entry/{pdb_entry_id}"
                            response = await client.get(entry_url)
                            response.raise_for_status()
                            entry_data = response.json()

                            exp_method = entry_data.get("exptl", [{}])[0].get("method", "")
                            resolution = entry_data.get("rcsb_entry_info", {}).get("resolution_combined", [None])[0]

                            # Filter by experimental method
                            if experimental_method != "all" and experimental_method.lower() not in exp_method.lower():
                                continue

                            # Filter by resolution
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
                            # Skip entries that fail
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

    def mock_execute(self, **kwargs) -> ToolResult:
        """Return realistic mock PDB structure data."""
        gene_name = kwargs.get("gene_name")
        pdb_id = kwargs.get("pdb_id")
        experimental_method = kwargs.get("experimental_method", "all")
        max_resolution = kwargs.get("max_resolution")

        if pdb_id:
            # Mock single structure query
            mock_structure = {
                "pdb_id": pdb_id.upper() if pdb_id else "1TSR",
                "title": "Crystal structure of human p53 core domain in complex with DNA",
                "experimental_method": "X-RAY DIFFRACTION",
                "resolution": 2.2,
                "deposition_date": "1994-06-13",
                "release_date": "1994-11-30",
                "organism": ["Homo sapiens"]
            }

            return ToolResult(
                success=True,
                data={
                    "query_type": "pdb_id",
                    "pdb_id": pdb_id.upper() if pdb_id else "1TSR",
                    "structure": mock_structure
                },
                metadata={"mock": True, "source": "Protein Data Bank"}
            )

        else:
            # Mock gene search
            mock_structures = [
                {
                    "pdb_id": "1TSR",
                    "title": "Crystal structure of human p53 core domain in complex with DNA",
                    "experimental_method": "X-RAY DIFFRACTION",
                    "resolution": 2.2,
                    "deposition_date": "1994-06-13",
                    "release_date": "1994-11-30",
                    "polymer_count": 1,
                    "ligand_count": 2
                },
                {
                    "pdb_id": "2OCJ",
                    "title": "Structure of the p53 DNA-binding domain bound to DNA",
                    "experimental_method": "X-RAY DIFFRACTION",
                    "resolution": 1.8,
                    "deposition_date": "2006-12-19",
                    "release_date": "2007-02-13",
                    "polymer_count": 2,
                    "ligand_count": 1
                },
                {
                    "pdb_id": "3KMD",
                    "title": "Crystal structure of p53 tetramerization domain",
                    "experimental_method": "X-RAY DIFFRACTION",
                    "resolution": 1.7,
                    "deposition_date": "2009-11-10",
                    "release_date": "2010-03-30",
                    "polymer_count": 4,
                    "ligand_count": 0
                },
                {
                    "pdb_id": "2FEJ",
                    "title": "Solution structure of p53 DNA-binding domain",
                    "experimental_method": "SOLUTION NMR",
                    "resolution": None,
                    "deposition_date": "2005-12-09",
                    "release_date": "2006-05-09",
                    "polymer_count": 1,
                    "ligand_count": 0
                },
                {
                    "pdb_id": "6GGA",
                    "title": "Cryo-EM structure of p53-DNA complex",
                    "experimental_method": "ELECTRON MICROSCOPY",
                    "resolution": 3.5,
                    "deposition_date": "2018-05-01",
                    "release_date": "2018-09-12",
                    "polymer_count": 4,
                    "ligand_count": 1
                },
                {
                    "pdb_id": "4HJE",
                    "title": "Crystal structure of p53 Y220C mutant",
                    "experimental_method": "X-RAY DIFFRACTION",
                    "resolution": 2.1,
                    "deposition_date": "2012-10-10",
                    "release_date": "2013-01-16",
                    "polymer_count": 1,
                    "ligand_count": 3
                }
            ]

            # Filter by experimental method
            if experimental_method != "all":
                mock_structures = [
                    s for s in mock_structures
                    if experimental_method.upper() in s["experimental_method"]
                ]

            # Filter by resolution
            if max_resolution is not None:
                mock_structures = [
                    s for s in mock_structures
                    if s["resolution"] is None or s["resolution"] <= max_resolution
                ]

            return ToolResult(
                success=True,
                data={
                    "query_type": "gene_name",
                    "gene_name": gene_name or "TP53",
                    "structure_count": len(mock_structures),
                    "structures": mock_structures
                },
                metadata={"mock": True, "source": "Protein Data Bank"}
            )
