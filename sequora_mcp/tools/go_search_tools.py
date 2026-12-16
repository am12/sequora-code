"""
GO term search tools for finding GO annotations from gene/protein names.

Provides comprehensive GO annotation retrieval from UniProt.
"""
import httpx
import asyncio
import os
from pathlib import Path
from typing import Dict, List, Optional
from .base import BioinformaticsTool, ToolResult, run_async
from .go_propagation import propagate_go_terms


UNIPROT_API = "https://rest.uniprot.org"
QUICKGO_API = "https://www.ebi.ac.uk/QuickGO/services"


class SearchGoAnnotationsTool(BioinformaticsTool):
    """
    Search for GO annotations associated with a protein/gene.

    Retrieves all GO terms (BP, MF, CC) associated with a protein from UniProt.
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "search_go_annotations",
            "description": "Search for Gene Ontology (GO) annotations for a protein. Returns biological process, molecular function, and cellular component GO terms with evidence codes.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "protein_name": {
                        "type": "string",
                        "description": "Protein name or gene symbol (e.g., 'TP53', 'P53_HUMAN')"
                    },
                    "organism": {
                        "type": "string",
                        "description": "Optional organism filter (e.g., 'human', 'Homo sapiens', '9606')"
                    },
                    "uniprot_id": {
                        "type": "string",
                        "description": "Optional specific UniProt accession (e.g., 'P04637')"
                    }
                },
                "required": []
            }
        }

    def real_execute(
        self,
        protein_name: Optional[str] = None,
        organism: Optional[str] = None,
        uniprot_id: Optional[str] = None
    , **kwargs) -> ToolResult:
        """Execute real GO annotation search."""
        try:
            result = run_async(self._async_search(protein_name, organism, uniprot_id))
            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(success=True, data=result)
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"GO annotation search failed: {type(e).__name__}: {e}"
            )

    async def _async_search(
        self,
        protein_name: Optional[str],
        organism: Optional[str],
        uniprot_id: Optional[str]
    ) -> Dict:
        """Async GO annotation search implementation."""

        async with httpx.AsyncClient(timeout=30.0) as client:
            # Build query
            if uniprot_id:
                query = f"accession:{uniprot_id}"
            elif protein_name:
                query = protein_name
                if organism:
                    query = f"{query} AND organism_name:{organism}"
            else:
                return {"error": "Must provide protein_name or uniprot_id"}

            # Search UniProt for the protein with GO annotations
            search_url = f"{UNIPROT_API}/uniprotkb/search"
            params = {
                "query": query,
                "size": 1,  # Get top result
                "format": "json",
                "fields": "accession,id,protein_name,gene_names,organism_name,go_p,go_f,go_c,go"
            }

            response = await client.get(search_url, params=params)
            response.raise_for_status()
            data = response.json()

            results = data.get("results", [])
            if not results:
                return {
                    "error": f"No protein found for query: {protein_name or uniprot_id}",
                    "query": query
                }

            entry = results[0]

            # Extract GO terms by aspect
            go_terms = {
                "biological_process": [],
                "molecular_function": [],
                "cellular_component": []
            }

            # Parse GO annotations from the response
            if "uniProtKBCrossReferences" in entry:
                for xref in entry["uniProtKBCrossReferences"]:
                    if xref.get("database") == "GO":
                        go_id = xref.get("id", "")
                        properties = xref.get("properties", [])

                        # Extract term name and aspect
                        term_name = ""
                        aspect = ""
                        evidence = ""

                        for prop in properties:
                            prop_key = prop.get("key", "")
                            prop_value = prop.get("value", "")

                            if prop_key == "GoTerm":
                                # Format: "P:biological process name" or "F:function name"
                                if ":" in prop_value:
                                    aspect_code, term_name = prop_value.split(":", 1)
                                    if aspect_code == "P":
                                        aspect = "biological_process"
                                    elif aspect_code == "F":
                                        aspect = "molecular_function"
                                    elif aspect_code == "C":
                                        aspect = "cellular_component"
                            elif prop_key == "GoEvidenceType":
                                evidence = prop_value

                        if aspect and go_id:
                            go_terms[aspect].append({
                                "go_id": go_id,
                                "name": term_name.strip(),
                                "evidence": evidence
                            })

            # Propagate GO terms to include all ancestors (skip gracefully if ontology file missing)
            direct_count = sum(len(terms) for terms in go_terms.values())
            try:
                go_terms = propagate_go_terms(go_terms)
            except Exception:
                pass
            propagated_count = sum(len(terms) for terms in go_terms.values())

            return {
                "protein": {
                    "accession": entry.get("primaryAccession", ""),
                    "entry_name": entry.get("uniProtkbId", ""),
                    "protein_name": self._extract_protein_name(entry),
                    "gene_names": self._extract_gene_names(entry),
                    "organism": entry.get("organism", {}).get("scientificName", ""),
                },
                "go_annotations": go_terms,
                "total_go_terms": propagated_count,
                "direct_annotations": direct_count,
                "propagated_annotations": propagated_count - direct_count,
                "query": query
            }

    def _extract_protein_name(self, entry: dict) -> str:
        """Extract protein name from entry."""
        protein_desc = entry.get("proteinDescription", {})
        rec_name = protein_desc.get("recommendedName", {})
        full_name = rec_name.get("fullName", {})
        return full_name.get("value", "")

    def _extract_gene_names(self, entry: dict) -> list:
        """Extract gene names from entry."""
        genes = entry.get("genes", [])
        names = []
        for gene in genes:
            if "geneName" in gene:
                names.append(gene["geneName"].get("value", ""))
        return names

    def mock_execute(self, **kwargs) -> ToolResult:
        """Mock GO annotation search."""
        return ToolResult(
            success=True,
            data={
                "protein": {
                    "accession": "P04637",
                    "entry_name": "P53_HUMAN",
                    "protein_name": "Cellular tumor antigen p53",
                    "gene_names": ["TP53", "P53"],
                    "organism": "Homo sapiens"
                },
                "go_annotations": {
                    "biological_process": [
                        {
                            "go_id": "GO:0006915",
                            "name": "apoptotic process",
                            "evidence": "IDA"
                        },
                        {
                            "go_id": "GO:0008630",
                            "name": "intrinsic apoptotic signaling pathway in response to DNA damage",
                            "evidence": "IDA"
                        },
                        {
                            "go_id": "GO:0000082",
                            "name": "G1/S transition of mitotic cell cycle",
                            "evidence": "TAS"
                        }
                    ],
                    "molecular_function": [
                        {
                            "go_id": "GO:0003677",
                            "name": "DNA binding",
                            "evidence": "IDA"
                        },
                        {
                            "go_id": "GO:0003700",
                            "name": "DNA-binding transcription factor activity",
                            "evidence": "IDA"
                        }
                    ],
                    "cellular_component": [
                        {
                            "go_id": "GO:0005634",
                            "name": "nucleus",
                            "evidence": "IDA"
                        },
                        {
                            "go_id": "GO:0005654",
                            "name": "nucleoplasm",
                            "evidence": "TAS"
                        }
                    ]
                },
                "total_go_terms": 7,
                "query": kwargs.get("protein_name", "TP53")
            },
            metadata={"mock": True}
        )


class RetrieveUniprotGoTermsTool(BioinformaticsTool):
    """
    Retrieve GO annotations for a UniProt accession as a flat list of GO IDs.

    Fetches direct annotations from UniProt and optionally expands them to
    include all ancestor terms via the GO ontology (is_a and part_of edges).
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "retrieve_uniprot_go_terms",
            "description": (
                "Retrieve all Gene Ontology (GO) annotations for a UniProt accession. "
                "Returns a flat list of GO IDs. When propagate=False (default), only the "
                "directly-annotated terms are returned — use this for benchmark evaluation "
                "where the evaluator handles propagation. Set propagate=True to also include "
                "all ancestor terms via is_a and part_of edges."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "uniprot_id": {
                        "type": "string",
                        "description": "UniProt accession (e.g., 'P04637', 'Q99798')"
                    },
                    "propagate": {
                        "type": "boolean",
                        "description": (
                            "If false (default), return only the directly annotated terms. "
                            "If true, expand to all ancestor terms via is_a and part_of edges."
                        ),
                        "default": False
                    }
                },
                "required": ["uniprot_id"]
            }
        }

    def _fetch_from_gaf_snapshot(
        self, uniprot_id: str, cutoff_str: str, propagate: bool = False
    ) -> ToolResult:
        """Use validated historical resources; unavailable provenance is an error."""
        from .go_snapshot import snapshot_terms
        try:
            return ToolResult(success=True, data=snapshot_terms(uniprot_id, cutoff_str, propagate))
        except (OSError, ValueError) as exc:
            return ToolResult(success=False, data=None, error=f"Historical GO lookup refused: {exc}")

    def real_execute(self, uniprot_id: str, propagate: bool = False, **kwargs) -> ToolResult:
        cutoff_str = os.environ.get("SEQUORA_KNOWLEDGE_CUTOFF")
        if cutoff_str:
            return self._fetch_from_gaf_snapshot(uniprot_id, cutoff_str, propagate=propagate)

        from .go_reference import resource_directory, reference_terms
        if resource_directory():
            try:
                return ToolResult(success=True, data=reference_terms(uniprot_id, propagate))
            except (OSError, ValueError, KeyError) as exc:
                return ToolResult(success=False, data=None, error=f"Frozen reference lookup refused: {exc}")

        try:
            result = run_async(self._fetch(uniprot_id, propagate))
            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(success=True, data=result)
        except Exception as e:
            return ToolResult(success=False, data=None, error=f"GO retrieval failed: {type(e).__name__}: {e}")

    async def _fetch(self, uniprot_id: str, propagate: bool) -> Dict:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(
                f"{UNIPROT_API}/uniprotkb/search",
                params={
                    "query": f"accession:{uniprot_id}",
                    "size": 1,
                    "format": "json",
                    "fields": "accession,go_p,go_f,go_c",
                }
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            if not results:
                return {"error": f"UniProt accession not found: {uniprot_id}"}

            entry = results[0]
            aspect_map = {"P": "biological_process", "F": "molecular_function", "C": "cellular_component"}
            go_terms: Dict[str, List[Dict]] = {
                "biological_process": [], "molecular_function": [], "cellular_component": []
            }

            for xref in entry.get("uniProtKBCrossReferences", []):
                if xref.get("database") != "GO":
                    continue
                go_id = xref.get("id", "")
                aspect = ""
                for prop in xref.get("properties", []):
                    if prop.get("key") == "GoTerm":
                        val = prop.get("value", "")
                        if ":" in val:
                            aspect = aspect_map.get(val.split(":")[0], "")
                if aspect and go_id:
                    go_terms[aspect].append({"go_id": go_id, "name": "", "evidence": ""})

            n_direct = sum(len(v) for v in go_terms.values())
            direct_ids = sorted({item["go_id"] for v in go_terms.values() for item in v})

            if propagate:
                try:
                    propagated = propagate_go_terms(go_terms)
                    all_ids = sorted({item["go_id"] for v in propagated.values() for item in v})
                except Exception:
                    all_ids = direct_ids
            else:
                all_ids = direct_ids

            return {
                "uniprot_id": entry.get("primaryAccession", uniprot_id),
                "go_terms": all_ids,
                "n_direct": n_direct,
                "n_total": len(all_ids),
            }

    def mock_execute(self, **kwargs) -> ToolResult:
        return ToolResult(
            success=True,
            data={
                "uniprot_id": kwargs.get("uniprot_id", "P04637"),
                "go_terms": ["GO:0003674", "GO:0003677", "GO:0005634", "GO:0006915", "GO:0008150"],
                "n_direct": 3,
                "n_total": 5,
            },
            metadata={"mock": True}
        )
