"""
OMIM (Online Mendelian Inheritance in Man) Tool - Disease-Gene Associations

Provides access to OMIM database for Mendelian disorders, gene-disease associations,
and phenotype information.

API Documentation: https://omim.org/api
NOTE: Requires OMIM API key (free for academic/research use)
"""

import httpx
import re
import asyncio
import os
from typing import Optional, List, Dict, Any
from .base import BioinformaticsTool, ToolResult, run_async


class OMIMDiseaseTool(BioinformaticsTool):
    """
    OMIM disease-gene association tool.

    Query disease information from OMIM:
    - Mendelian disorders associated with genes
    - Phenotype descriptions
    - Gene-phenotype relationships
    - Clinical summaries
    - Inheritance patterns

    NOTE: Requires OMIM API key stored in ~/.keys/omim.key or OMIM_API_KEY env var
    """

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://api.omim.org/api"
        self.version = "OMIM API"
        self.api_key = self._get_api_key()

    def _get_api_key(self) -> Optional[str]:
        """Get OMIM API key from file or environment."""
        # Try environment variable first
        api_key = os.environ.get("OMIM_API_KEY")
        if api_key:
            return api_key

        # Try key file
        key_file = os.path.expanduser("~/.keys/omim.key")
        if os.path.exists(key_file):
            with open(key_file, 'r') as f:
                return f.read().strip()

        return None

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_omim_diseases",
            "description": "Query OMIM for disease-gene associations and phenotype information",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gene_symbol": {
                        "type": "string",
                        "description": "Gene symbol (e.g., 'TP53', 'BRCA1')"
                    },
                    "omim_id": {
                        "type": "string",
                        "description": "OMIM ID (e.g., '191170' for TP53) - alternative to gene_symbol"
                    },
                    "include_clinical_synopsis": {
                        "type": "boolean",
                        "description": "Include clinical synopsis (default: true)",
                        "default": True
                    }
                },
                "required": []
            }
        }

    def real_execute(self, **kwargs) -> ToolResult:
        """Execute real OMIM API query."""
        if not self.api_key:
            return ToolResult(
                success=False,
                error="OMIM API key not found. Please set OMIM_API_KEY environment variable or create ~/.keys/omim.key file. Get free API key at: https://omim.org/api",
                data={}
            )

        gene_symbol = kwargs.get("gene_symbol") or kwargs.get("gene_name")
        omim_id = kwargs.get("omim_id")
        disease_name = kwargs.get("disease_name")
        if gene_symbol and not kwargs.get("gene_symbol"):
            kwargs["gene_symbol"] = gene_symbol

        if not gene_symbol and not omim_id and not disease_name:
            return ToolResult(
                success=False,
                error="Either gene_symbol, omim_id, or disease_name must be provided",
                data={}
            )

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
                "source": "OMIM",
                "version": self.version,
                "url": self.base_url
            }
        )

    async def _async_query(
        self,
        gene_symbol: Optional[str] = None,
        omim_id: Optional[str] = None,
        disease_name: Optional[str] = None,
        include_clinical_synopsis: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """Query OMIM API for disease information."""
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                params = {
                    "apiKey": self.api_key,
                    "format": "json"
                }

                if gene_symbol:
                    # Search by gene symbol. `include=geneMap` is required here --
                    # without it the search endpoint omits geneMap entirely (verified
                    # live: default response has no geneMap key at all), so phenotype
                    # data would be missing regardless of how the response is parsed.
                    params["search"] = f"approved_gene_symbol:{gene_symbol}"
                    params["include"] = "geneMap"
                    url = f"{self.base_url}/entry/search"
                elif omim_id:
                    # Get specific entry
                    params["include"] = "all" if include_clinical_synopsis else "text"
                    url = f"{self.base_url}/entry"
                    params["mimNumber"] = omim_id
                elif disease_name:
                    # Search by disease/phenotype name -- same geneMap requirement as
                    # the gene_symbol branch above.
                    params["search"] = disease_name
                    params["include"] = "geneMap"
                    url = f"{self.base_url}/entry/search"

                response = await self._get(client, url, params)
                response.raise_for_status()
                data = response.json()

                query_str = gene_symbol or omim_id or disease_name

                # Handle direct entry lookup (for omim_id)
                if omim_id and "omim" in data and "entryList" in data["omim"]:
                    entry_list = data["omim"]["entryList"]
                    diseases = []

                    for entry_data in entry_list:
                        entry = entry_data.get("entry", {})
                        mim_number = entry.get("mimNumber", "")
                        prefix = entry.get("prefix", "")
                        title = entry.get("titles", {}).get("preferredTitle", "")

                        # Get phenotype info if available. The real OMIM API nests
                        # this under entry.geneMap.phenotypeMapList, not at the top
                        # level of entry (verified live against MIM 191170/TP53).
                        phenotype_map = entry.get("geneMap", {}).get("phenotypeMapList", [])
                        phenotypes = []
                        for pheno in phenotype_map:
                            pheno_map = pheno.get("phenotypeMap", {})
                            phenotypes.append({
                                "phenotype": pheno_map.get("phenotype", ""),
                                "phenotype_mim": pheno_map.get("phenotypeMimNumber", ""),
                                "inheritance": pheno_map.get("phenotypeInheritance", ""),
                                "mapping_key": pheno_map.get("phenotypeMappingKey", "")
                            })

                        # Extract external references which may contain gene info
                        external_links = entry.get("externalLinks", {})
                        genetype = entry.get("geneSymbol", "")

                        diseases.append({
                            "mim_number": mim_number,
                            "title": title,
                            "entry_type": self._get_entry_type(prefix),
                            "phenotypes": phenotypes,
                            "gene_symbol": genetype,
                            "external_links": external_links
                        })

                    if not diseases:
                        return {"error": f"No OMIM entries found for '{query_str}'"}

                    return {
                        "query": query_str,
                        "total_results": len(diseases),
                        "disease_count": len(diseases),
                        "diseases": diseases
                    }

                # Handle search results (for gene_symbol or disease_name)
                if "omim" not in data or "searchResponse" not in data["omim"]:
                    return {"error": f"No OMIM data found for '{query_str}'"}

                # Parse search results
                search_response = data["omim"]["searchResponse"]
                total_results = search_response.get("totalResults", 0)

                if total_results == 0:
                    if disease_name and not gene_symbol and not omim_id:
                        genemap = await self._genemap_search(client, disease_name)
                        if genemap.get("genes"):
                            return {"query": query_str, "total_results": 0, "disease_count": 0,
                                    "diseases": [], **genemap}
                    return {"error": f"No OMIM entries found for '{query_str}'"}

                # Get entry list
                entry_list = search_response.get("entryList", [])
                diseases = []
                entry_gene_links: List[Dict[str, Any]] = []

                for entry_data in entry_list[:10]:  # Limit to 10
                    entry = entry_data.get("entry", {})
                    mim_number = entry.get("mimNumber", "")
                    prefix = entry.get("prefix", "")
                    title = entry.get("titles", {}).get("preferredTitle", "")

                    # Determine entry type
                    entry_type = self._get_entry_type(prefix)

                    # Get phenotype info if available (see geneMap nesting note above)
                    phenotype_map = entry.get("geneMap", {}).get("phenotypeMapList", [])
                    phenotypes = []
                    for pheno in phenotype_map:
                        pheno_map = pheno.get("phenotypeMap", {})
                        phenotypes.append({
                            "phenotype": pheno_map.get("phenotype", ""),
                            "phenotype_mim": pheno_map.get("phenotypeMimNumber", ""),
                            "inheritance": pheno_map.get("phenotypeInheritance", ""),
                            "mapping_key": pheno_map.get("phenotypeMappingKey", "")
                        })

                    diseases.append({
                        "mim_number": mim_number,
                        "title": title,
                        "entry_type": entry_type,
                        "phenotypes": phenotypes
                    })
                    # Phenotype entries (#, %) carry their gene links at entry level, and
                    # former names in alternativeTitles -- used to resolve renamed phenotypes.
                    entry_gene_links.append({
                        "mim_number": mim_number,
                        "titles": [title] + [t.strip() for t in
                                             entry.get("titles", {}).get("alternativeTitles", "")
                                             .replace(";;", "\n").split("\n") if t.strip()],
                        "genes": [pm.get("phenotypeMap", {}) for pm in entry.get("phenotypeMapList", [])],
                    })

                out = {
                    "query": query_str,
                    "total_results": total_results,
                    "disease_count": len(diseases),
                    "diseases": diseases
                }
                if disease_name and not gene_symbol and not omim_id:
                    out.update(await self._genemap_search(client, disease_name, entry_gene_links))
                return out

        except httpx.HTTPStatusError as e:
            return {"error": f"HTTP error from OMIM API: {e.response.status_code}"}
        except httpx.RequestError as e:
            return {"error": f"Network error accessing OMIM API: {str(e)}"}
        except Exception as e:
            return {"error": f"Error querying OMIM: {str(e)}"}

    async def _get(self, client: httpx.AsyncClient, url: str, params: Dict[str, Any]) -> httpx.Response:
        """GET with backoff on 429/5xx. OMIM throttles bursts (seen 2026-10-06 with 8
        parallel GeneTuring streams); a short wait usually clears a per-second limit,
        not a key-level block."""
        r = None
        for wait in (0, 5, 15):
            if wait:
                await asyncio.sleep(wait)
            r = await client.get(url, params=params)
            if r.status_code not in (429, 500, 502, 503, 504):
                return r
        return r

    async def _genemap_query(self, client: httpx.AsyncClient, search: str, needle: str) -> List[Dict[str, Any]]:
        """One Morbid Map (/geneMap/search) query -> gene records."""
        params = {"apiKey": self.api_key, "format": "json", "search": search, "limit": 50}
        r = await self._get(client, f"{self.base_url}/geneMap/search", params)
        if r.status_code != 200:
            return []
        found = []
        for g in r.json().get("omim", {}).get("searchResponse", {}).get("geneMapList", []):
            gm = g.get("geneMap", {})
            phenos = [p.get("phenotypeMap", {}) for p in gm.get("phenotypeMapList", [])]
            found.append({
                "approved_gene_symbol": gm.get("approvedGeneSymbols") or None,
                "gene_symbols": gm.get("geneSymbols"),
                "gene_mim": gm.get("mimNumber"),
                "cyto_location": gm.get("computedCytoLocation") or gm.get("cytoLocation"),
                "matching_phenotypes": [
                    {"phenotype": ph.get("phenotype"), "phenotype_mim": ph.get("phenotypeMimNumber"),
                     "mapping_key": ph.get("phenotypeMappingKey"),
                     "inheritance": ph.get("phenotypeInheritance")}
                    for ph in phenos if needle in (ph.get("phenotype") or "").lower()
                ] or [{"phenotype": ph.get("phenotype")} for ph in phenos[:3]],
                "_phenotype_names": [ph.get("phenotype") or "" for ph in phenos],
            })
        return found

    async def _genemap_search(self, client: httpx.AsyncClient, disease_name: str,
                              entry_gene_links: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Genes associated with a disease name, from OMIM's Morbid Map.

        The entry search above ranks free-text matches across all of OMIM, so for
        "Hemolytic anemia due to phosphofructokinase deficiency" it surfaced the
        muscle isoform PFKM (Tarui disease) while OMIM maps that exact phenotype to
        PFKL. Resolution order:
          1. the exact phrase in the Morbid Map (phenotype -> gene table, genemap2);
          2. a phenotype entry whose current or former title contains the phrase --
             OMIM renames phenotypes ("Neurodevelopmental disorder with gait
             disturbance, ..." is now "Hijazi-Reis syndrome", TCEAL1) and keeps the
             old name as an alternative title;
          3. an unquoted Morbid Map search, flagged as loose and not reported as an
             association list when it returns more than 10 genes.
        """
        needle = disease_name.lower().strip()
        found = await self._genemap_query(client, f'"{disease_name}"', needle)
        for f in found:
            f.pop("_phenotype_names", None)
        match_quality = "phenotype name"
        if not found:
            for e in entry_gene_links or []:
                titles = [t for t in e["titles"] if needle in t.lower()]
                if not titles:
                    continue
                for pm in e["genes"]:
                    found.append({
                        "approved_gene_symbol": pm.get("approvedGeneSymbols") or None,
                        "gene_symbols": pm.get("geneSymbols"),
                        "gene_mim": pm.get("mimNumber"),
                        "cyto_location": pm.get("computedCytoLocation") or pm.get("cytoLocation"),
                        "matching_phenotypes": [{"phenotype": pm.get("phenotype"),
                                                 "phenotype_mim": pm.get("phenotypeMimNumber"),
                                                 "matched_title": titles[0]}],
                    })
            match_quality = "former/alternative OMIM title of a phenotype entry"
        if not found:
            # Unquoted search: keep genes with a phenotype containing every content
            # word of the query ("Monocarboxylate transporter deficiency" ->
            # "Monocarboxylate transporter 1 deficiency"); otherwise it is loose.
            loose = await self._genemap_query(client, disease_name, needle)
            words = {w for w in re.findall(r"[a-z0-9]+", needle)
                     if w not in ("and", "with", "of", "the", "to", "due", "in", "a", "an", "or")}
            strong = [f for f in loose
                      if any(words <= set(re.findall(r"[a-z0-9]+", n.lower())) for n in f["_phenotype_names"])]
            if strong:
                found, match_quality = strong, "all query words in a phenotype name"
            else:
                found, match_quality = loose, "loose (unquoted search)"
        for f in found:
            f.pop("_phenotype_names", None)
        approved: List[str] = []
        for f in found:
            if f["approved_gene_symbol"] and f["approved_gene_symbol"] not in approved:
                approved.append(f["approved_gene_symbol"])
        if match_quality.startswith("loose") and len(approved) > 10:
            approved = []  # a broad keyword hit list, not an association list
        return {
            "gene_map_search": disease_name,
            "match_quality": match_quality if found else "no match",
            "genes": found[:40],
            "associated_gene_symbols": approved,
            "gene_map_note": ("Genes whose OMIM Morbid Map phenotypes match the disease name. "
                              "Loci without an approved gene symbol (e.g. QTL placeholders) "
                              "are listed with approved_gene_symbol=null."),
        }

    def _get_entry_type(self, prefix: str) -> str:
        """Convert OMIM prefix to entry type."""
        prefix_map = {
            "*": "gene",
            "+": "gene_phenotype",
            "#": "phenotype",
            "%": "phenotype_suspected",
            "^": "obsolete"
        }
        return prefix_map.get(prefix, "unknown")

    def mock_execute(self, **kwargs) -> ToolResult:
        """Return realistic mock OMIM disease data."""
        gene_symbol = kwargs.get("gene_symbol")
        omim_id = kwargs.get("omim_id")

        # Use provided value or default to TP53
        query_value = gene_symbol if gene_symbol is not None else (omim_id if omim_id is not None else "TP53")

        mock_diseases = [
            {
                "mim_number": "191170",
                "title": "TUMOR PROTEIN p53; TP53",
                "entry_type": "gene",
                "phenotypes": [
                    {
                        "phenotype": "Li-Fraumeni syndrome",
                        "phenotype_mim": "151623",
                        "inheritance": "Autosomal dominant",
                        "mapping_key": "3"
                    },
                    {
                        "phenotype": "Colorectal cancer, somatic",
                        "phenotype_mim": "114500",
                        "inheritance": "Somatic mutation",
                        "mapping_key": "3"
                    },
                    {
                        "phenotype": "Basal cell carcinoma, somatic",
                        "phenotype_mim": "605462",
                        "inheritance": "Somatic mutation",
                        "mapping_key": "3"
                    }
                ]
            },
            {
                "mim_number": "151623",
                "title": "LI-FRAUMENI SYNDROME 1; LFS1",
                "entry_type": "phenotype",
                "phenotypes": []
            }
        ]

        return ToolResult(
            success=True,
            data={
                "query": query_value,
                "total_results": len(mock_diseases),
                "disease_count": len(mock_diseases),
                "diseases": mock_diseases
            },
            metadata={"mock": True, "source": "OMIM"}
        )
