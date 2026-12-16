"""
ClinVar database query tools.

Provides access to ClinVar for clinical variant significance information.
"""
import httpx
import asyncio
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional
from .base import BioinformaticsTool, ToolResult, run_async
from ..middleware.auth import load_key


EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


class QueryClinVarTool(BioinformaticsTool):
    """
    Query ClinVar database for variant clinical significance.

    ClinVar aggregates information about genomic variation and its
    relationship to human health.
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_clinvar",
            "description": "Query ClinVar database for variant information and clinical significance. Search by gene name or specific variant notation. Returns pathogenicity, conditions, and review status.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gene_name": {
                        "type": "string",
                        "description": "Gene symbol (e.g., 'TP53', 'BRCA1')"
                    },
                    "variant": {
                        "type": "string",
                        "description": "Specific variant notation (e.g., 'c.215C>G', 'p.Arg175His')"
                    },
                    "significance_filter": {
                        "type": "string",
                        "description": "Filter by clinical significance",
                        "enum": ["pathogenic", "likely_pathogenic", "uncertain", "likely_benign", "benign", "all"],
                        "default": "all"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum variants to return (default 20)",
                        "default": 20
                    }
                },
                "required": ["gene_name"]
            }
        }

    def real_execute(
        self,
        gene_name: str,
        variant: Optional[str] = None,
        significance_filter: str = "all",
        max_results: int = 20
    ) -> ToolResult:
        """Execute real ClinVar query."""
        try:
            result = run_async(
                self._async_query(gene_name, variant, significance_filter, max_results)
            )

            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(success=True, data=result)
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"ClinVar query failed: {type(e).__name__}: {e}"
            )

    async def _async_query(
        self,
        gene_name: str,
        variant: Optional[str],
        significance_filter: str,
        max_results: int
    ) -> Dict:
        """Async ClinVar query implementation."""
        async with httpx.AsyncClient(timeout=60.0) as client:
            # Build search query
            query_parts = [f"{gene_name}[gene]"]

            if variant:
                query_parts.append(f'"{variant}"')

            # Add significance filter if not "all"
            if significance_filter != "all":
                sig_map = {
                    "pathogenic": "pathogenic[Clinical significance]",
                    "likely_pathogenic": "likely pathogenic[Clinical significance]",
                    "uncertain": "uncertain significance[Clinical significance]",
                    "likely_benign": "likely benign[Clinical significance]",
                    "benign": "benign[Clinical significance]"
                }
                if significance_filter in sig_map:
                    query_parts.append(sig_map[significance_filter])

            query = " AND ".join(query_parts)

            # NCBI_API_KEY is optional (E-utilities work anonymously) but raises
            # the rate limit from 3 req/s to 10 req/s when present.
            ncbi_key = load_key("ncbi")

            # Search ClinVar
            search_url = f"{EUTILS_BASE}/esearch.fcgi"
            params = {
                "db": "clinvar",
                "term": query,
                "retmode": "json",
                "retmax": max_results,
                "sort": "clinical significance"
            }
            if ncbi_key:
                params["api_key"] = ncbi_key

            response = await client.get(search_url, params=params)
            response.raise_for_status()
            search_data = response.json()

            result = search_data.get("esearchresult", {})
            ids = result.get("idlist", [])

            if not ids:
                return {
                    "gene": gene_name,
                    "query": query,
                    "total_found": 0,
                    "variants": [],
                    "message": "No variants found in ClinVar"
                }

            # Fetch variant details using esummary (NOT efetch)
            summary_url = f"{EUTILS_BASE}/esummary.fcgi"
            summary_params = {
                "db": "clinvar",
                "id": ",".join(ids),
                "retmode": "json"
            }
            if ncbi_key:
                summary_params["api_key"] = ncbi_key

            summary_response = await client.get(summary_url, params=summary_params)
            summary_response.raise_for_status()

            # Parse JSON response
            variants = self._parse_clinvar_summary(summary_response.json(), ids)

            return {
                "gene": gene_name,
                "query": query,
                "total_found": int(result.get("count", 0)),
                "returned": len(variants),
                "variants": variants
            }

    def _parse_clinvar_summary(self, summary_data: Dict, ids: List[str]) -> List[Dict]:
        """Parse ClinVar esummary JSON response."""
        variants = []

        try:
            result = summary_data.get("result", {})

            for vid in ids:
                if vid not in result:
                    continue

                variant_data = result[vid]

                # Extract basic info
                variant = {
                    "clinvar_id": str(vid),
                    "name": variant_data.get("title", ""),
                    "type": "Unknown",
                    "clinical_significance": "Unknown",
                    "review_status": "Unknown",
                    "conditions": [],
                    "genes": [],
                    "molecular_consequences": [],
                    "hgvs_expressions": []
                }

                # Get clinical significance. NCBI restructured ClinVar's esummary
                # response at some point after this parser was written: germline
                # classification moved from a top-level "clinical_significance" key
                # to a nested "germline_classification.description" (part of a split
                # into germline / somatic clinical impact / oncogenicity
                # classifications). Try the current shape first, then fall back to
                # the legacy key so this keeps working if NCBI reverts or if a
                # differently-shaped response is ever returned.
                clin_sig = variant_data.get("germline_classification") or variant_data.get("clinical_significance")
                trait_set = None
                if isinstance(clin_sig, dict):
                    variant["clinical_significance"] = clin_sig.get("description", "Unknown")
                    variant["review_status"] = clin_sig.get("review_status", "Unknown")
                    trait_set = clin_sig.get("trait_set")

                # Get conditions from trait_set (nested under germline_classification
                # in the current schema; top-level in the legacy one)
                for trait in (trait_set or variant_data.get("trait_set") or []):
                    if isinstance(trait, dict) and "trait_name" in trait:
                        variant["conditions"].append(trait["trait_name"])

                # Get variant details from variation_set
                if "variation_set" in variant_data:
                    for var in variant_data["variation_set"]:
                        if not isinstance(var, dict):
                            continue

                        # Get variant type
                        if "variant_type" in var:
                            variant["type"] = var["variant_type"]

                        # Get gene symbols
                        if "gene_sort" in var:
                            genes = var["gene_sort"].split(",")
                            variant["genes"] = [g.strip() for g in genes if g.strip()]

                        # Get molecular consequences
                        if "molecular_consequence_list" in var:
                            mol_cons = var["molecular_consequence_list"]
                            if isinstance(mol_cons, list):
                                variant["molecular_consequences"] = mol_cons

                        # Get HGVS from cdna_change or protein_change
                        if "cdna_change" in var and var["cdna_change"]:
                            variant["hgvs_expressions"].append(var["cdna_change"])
                        if "protein_change" in var and var["protein_change"]:
                            variant["hgvs_expressions"].append(var["protein_change"])

                variants.append(variant)

        except Exception as e:
            # Return partial results if parsing fails
            pass

        return variants

    def mock_execute(
        self,
        gene_name: str,
        variant: Optional[str] = None,
        significance_filter: str = "all",
        max_results: int = 20
    ) -> ToolResult:
        """Mock ClinVar query."""
        return ToolResult(
            success=True,
            data={
                "gene": gene_name,
                "query": f"{gene_name}[gene]",
                "total_found": 2,
                "returned": 2,
                "variants": [
                    {
                        "clinvar_id": "VCV000128957",
                        "version": "3",
                        "name": f"{gene_name}:c.215C>G (p.Arg72Pro)",
                        "type": "single nucleotide variant",
                        "clinical_significance": "Pathogenic",
                        "review_status": "criteria provided, multiple submitters, no conflicts",
                        "conditions": ["Li-Fraumeni syndrome", "Hereditary cancer-predisposing syndrome"],
                        "genes": [gene_name],
                        "molecular_consequences": ["missense variant"],
                        "hgvs_expressions": [
                            f"NC_000017.11:g.7675088C>G",
                            f"NM_000546.6:c.215C>G",
                            f"NP_000537.3:p.Arg72Pro"
                        ]
                    },
                    {
                        "clinvar_id": "VCV000045567",
                        "version": "2",
                        "name": f"{gene_name}:c.743G>A (p.Arg248Gln)",
                        "type": "single nucleotide variant",
                        "clinical_significance": "Pathogenic",
                        "review_status": "criteria provided, single submitter",
                        "conditions": ["Hereditary cancer syndrome"],
                        "genes": [gene_name],
                        "molecular_consequences": ["missense variant"],
                        "hgvs_expressions": [
                            f"NM_000546.6:c.743G>A",
                            f"NP_000537.3:p.Arg248Gln"
                        ]
                    }
                ]
            },
            metadata={"mock": True}
        )
