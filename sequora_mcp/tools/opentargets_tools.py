"""
OpenTargets Tool - Drug Target Associations and Tractability

Provides access to OpenTargets platform for drug-target associations,
target tractability, disease-target associations, and clinical trial information.

API Documentation: https://platform-docs.opentargets.org/data-access/graphql-api
"""

import httpx
import asyncio
from typing import Optional, List, Dict, Any
from .base import BioinformaticsTool, ToolResult, run_async


class OpenTargetsTool(BioinformaticsTool):
    """
    OpenTargets drug target and disease association tool.

    Query target information from OpenTargets:
    - Drug-target associations
    - Target tractability (small molecule, antibody)
    - Disease-target associations
    - Clinical trial information
    - Target safety data

    OpenTargets integrates public domain data to enable target identification
    and prioritization for drug discovery.
    """

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://api.platform.opentargets.org/api/v4/graphql"
        self.version = "OpenTargets Platform v24.03"

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_opentargets",
            "description": "Query OpenTargets for drug-target associations and tractability",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gene_symbol": {
                        "type": "string",
                        "description": "Gene symbol (e.g., 'TP53', 'BRCA1')"
                    },
                    "query_type": {
                        "type": "string",
                        "description": "Type of query: 'drugs', 'diseases', 'tractability', 'all' (default: 'all')",
                        "default": "all"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default 20)",
                        "default": 20
                    }
                },
                "required": ["gene_symbol"]
            }
        }

    def real_execute(self, **kwargs) -> ToolResult:
        """Execute real OpenTargets GraphQL API query."""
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
                "source": "OpenTargets Platform",
                "version": self.version,
                "url": self.base_url
            }
        )

    async def _async_query(
        self,
        gene_symbol: str = None,
        gene_name: str = None,  # Alias for gene_symbol
        query_type: str = "all",
        max_results: int = 20,
        **kwargs
    ) -> Dict[str, Any]:
        # Handle parameter alias
        if gene_name and not gene_symbol:
            gene_symbol = gene_name
        data_type = kwargs.get("data_type")
        if data_type and query_type == "all":
            query_type = data_type
        if not gene_symbol:
            return {"error": "Either gene_symbol or gene_name must be provided"}
        """Query OpenTargets GraphQL API for target information."""
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                # OpenTargets target() requires an Ensembl ID, not a gene symbol.
                # Resolve gene symbol → Ensembl ID via the search endpoint first.
                query_search = """
                query searchTarget($q: String!) {
                  search(queryString: $q, entityNames: ["target"]) {
                    hits { id name entity }
                  }
                }
                """
                search_resp = await client.post(
                    self.base_url,
                    json={"query": query_search, "variables": {"q": gene_symbol}},
                    headers={"Content-Type": "application/json"}
                )
                search_resp.raise_for_status()
                search_data = search_resp.json()
                hits = search_data.get("data", {}).get("search", {}).get("hits", [])
                # Pick the hit whose name exactly matches the gene symbol (case-insensitive)
                ensembl_id = None
                for hit in hits:
                    if hit.get("entity") == "target" and hit.get("name", "").upper() == gene_symbol.upper():
                        ensembl_id = hit["id"]
                        break
                if not ensembl_id and hits:
                    ensembl_id = hits[0]["id"]
                if not ensembl_id:
                    return {"error": f"Gene '{gene_symbol}' not found in OpenTargets"}

                # Query full target info using the resolved Ensembl ID.
                # tractability schema changed in OT platform v23+: now modality/label/value
                query_target = """
                query targetInfo($ensemblId: String!) {
                  target(ensemblId: $ensemblId) {
                    id
                    approvedSymbol
                    approvedName
                    biotype
                    tractability {
                      modality
                      label
                      value
                    }
                  }
                }
                """

                response = await client.post(
                    self.base_url,
                    json={"query": query_target, "variables": {"ensemblId": ensembl_id}},
                    headers={"Content-Type": "application/json"}
                )
                response.raise_for_status()
                data = response.json()

                if not data.get("data", {}).get("target"):
                    return {"error": f"Gene '{gene_symbol}' not found in OpenTargets"}

                target = data["data"]["target"]
                ensembl_id = target["id"]
                result = {
                    "gene_symbol": gene_symbol,
                    "ensembl_id": ensembl_id,
                    "gene_name": target.get("approvedName", ""),
                    "biotype": target.get("biotype", "")
                }

                # Parse tractability (new OT schema: list of {modality, label, value})
                if query_type in ["all", "tractability"]:
                    tractability_raw = target.get("tractability") or []
                    by_modality: dict = {}
                    for entry in tractability_raw:
                        mod = entry.get("modality", "other")
                        by_modality.setdefault(mod, []).append(
                            {"label": entry.get("label", ""), "value": entry.get("value", False)}
                        )
                    result["tractability"] = by_modality

                # Query known drugs (renamed from knownDrugs → drugAndClinicalCandidates in OT v23+)
                if query_type in ["all", "drugs"]:
                    query_drugs = """
                    query targetDrugs($ensemblId: String!) {
                      target(ensemblId: $ensemblId) {
                        drugAndClinicalCandidates {
                          rows {
                            drug {
                              name
                              drugType
                              maximumClinicalStage
                            }
                          }
                        }
                      }
                    }
                    """
                    response = await client.post(
                        self.base_url,
                        json={"query": query_drugs, "variables": {"ensemblId": ensembl_id}},
                        headers={"Content-Type": "application/json"}
                    )
                    response.raise_for_status()
                    drugs_data = response.json()

                    known_drugs = []
                    candidates = (drugs_data.get("data", {}).get("target", {})
                                  .get("drugAndClinicalCandidates", {}).get("rows", []))
                    for row in candidates[:max_results]:
                        known_drugs.append({
                            "drug_name": row.get("drug", {}).get("name", ""),
                            "drug_type": row.get("drug", {}).get("drugType", ""),
                            "max_phase": row.get("drug", {}).get("maximumClinicalStage", 0),
                        })

                    result["known_drugs"] = known_drugs
                    result["drug_count"] = len(known_drugs)

                # Query disease associations if requested
                if query_type in ["all", "diseases"]:
                    # associatedDiseases requires index+size pagination in OT v23+
                    query_diseases = """
                    query targetDiseases($ensemblId: String!, $size: Int!) {
                      target(ensemblId: $ensemblId) {
                        associatedDiseases(page: {index: 0, size: $size}) {
                          rows {
                            disease {
                              name
                            }
                            score
                            datatypeScores {
                              id
                              score
                            }
                          }
                        }
                      }
                    }
                    """
                    response = await client.post(
                        self.base_url,
                        json={
                            "query": query_diseases,
                            "variables": {"ensemblId": ensembl_id, "size": max_results}
                        },
                        headers={"Content-Type": "application/json"}
                    )
                    response.raise_for_status()
                    diseases_data = response.json()

                    disease_associations = []
                    if diseases_data.get("data", {}).get("target", {}).get("associatedDiseases"):
                        for row in diseases_data["data"]["target"]["associatedDiseases"]["rows"]:
                            disease_associations.append({
                                "disease_name": row.get("disease", {}).get("name", ""),
                                "overall_score": row.get("score", 0.0),
                                "evidence_scores": {
                                    score.get("id", "unknown"): score.get("score", 0.0)
                                    for score in row.get("datatypeScores", [])
                                }
                            })

                    result["disease_associations"] = disease_associations
                    result["disease_count"] = len(disease_associations)

                return result

        except httpx.HTTPStatusError as e:
            return {"error": f"HTTP error from OpenTargets API: {e.response.status_code}"}
        except httpx.RequestError as e:
            return {"error": f"Network error accessing OpenTargets API: {str(e)}"}
        except Exception as e:
            return {"error": f"Error querying OpenTargets: {str(e)}"}

    def mock_execute(self, **kwargs) -> ToolResult:
        """Return realistic mock OpenTargets data."""
        gene_symbol = kwargs.get("gene_symbol", "TP53")
        query_type = kwargs.get("query_type", "all")

        result = {
            "gene_symbol": gene_symbol,
            "ensembl_id": "ENSG00000141510",
            "gene_name": "Cellular tumor antigen p53",
            "biotype": "protein_coding"
        }

        # Add tractability data
        if query_type in ["all", "tractability"]:
            result["tractability"] = {
                "small_molecule": {
                    "category": "Discovery_Precedence",
                    "buckets": [1, 3, 7, 10]
                },
                "antibody": {
                    "category": "Predicted_Tractable_High_Confidence",
                    "buckets": [1, 2, 3]
                }
            }

        # Add known drugs data
        if query_type in ["all", "drugs"]:
            result["known_drugs"] = [
                {
                    "drug_name": "Rucaparib",
                    "drug_type": "Small molecule",
                    "disease": "Ovarian cancer",
                    "clinical_phase": 4,
                    "max_phase": 4,
                    "mechanism": "PARP inhibitor"
                },
                {
                    "drug_name": "APR-246",
                    "drug_type": "Small molecule",
                    "disease": "Acute myeloid leukemia",
                    "clinical_phase": 2,
                    "max_phase": 3,
                    "mechanism": "p53 reactivator"
                },
                {
                    "drug_name": "Kevetrin",
                    "drug_type": "Small molecule",
                    "disease": "Solid tumors",
                    "clinical_phase": 1,
                    "max_phase": 2,
                    "mechanism": "p53 activator"
                }
            ]
            result["drug_count"] = 3

        # Add disease associations
        if query_type in ["all", "diseases"]:
            result["disease_associations"] = [
                {
                    "disease_name": "Li-Fraumeni syndrome",
                    "overall_score": 0.98,
                    "evidence_scores": {
                        "genetic_association": 0.95,
                        "somatic_mutation": 0.92,
                        "literature": 0.88
                    }
                },
                {
                    "disease_name": "Colorectal cancer",
                    "overall_score": 0.85,
                    "evidence_scores": {
                        "somatic_mutation": 0.90,
                        "literature": 0.82,
                        "pathways": 0.75
                    }
                },
                {
                    "disease_name": "Lung cancer",
                    "overall_score": 0.82,
                    "evidence_scores": {
                        "somatic_mutation": 0.88,
                        "literature": 0.80,
                        "animal_models": 0.70
                    }
                },
                {
                    "disease_name": "Breast cancer",
                    "overall_score": 0.79,
                    "evidence_scores": {
                        "somatic_mutation": 0.85,
                        "literature": 0.78,
                        "genetic_association": 0.65
                    }
                }
            ]
            result["disease_count"] = 4

        return ToolResult(
            success=True,
            data=result,
            metadata={"mock": True, "source": "OpenTargets Platform"}
        )
