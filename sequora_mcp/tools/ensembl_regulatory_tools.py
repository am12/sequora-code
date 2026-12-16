"""
Ensembl Regulatory Build Tool - Regulatory Features and Chromatin States

Provides access to Ensembl Regulatory Build for regulatory elements including
enhancers, promoters, CTCF binding sites, and transcription factor binding peaks.

API Documentation: https://rest.ensembl.org/documentation/info/regulatory
"""

import httpx
import asyncio
from typing import Optional, List, Dict, Any
from .base import BioinformaticsTool, ToolResult, run_async


class EnsemblRegulatoryTool(BioinformaticsTool):
    """
    Ensembl Regulatory Build tool for regulatory features.

    Query regulatory features from Ensembl:
    - Enhancers and promoters
    - CTCF binding sites
    - Transcription factor binding peaks
    - Open chromatin regions
    - Regulatory feature activity across cell types

    The Ensembl Regulatory Build provides genome-wide annotations of regulatory
    features for multiple species, with cell type-specific activity states.
    """

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://rest.ensembl.org"
        self.version = "Ensembl Regulatory Build"

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_ensembl_regulatory",
            "description": "Query Ensembl Regulatory Build for regulatory features",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gene_id": {
                        "type": "string",
                        "description": "Ensembl gene ID (e.g., 'ENSG00000141510') or gene symbol"
                    },
                    "species": {
                        "type": "string",
                        "description": "Species name (default: 'human')",
                        "default": "human"
                    },
                    "feature_type": {
                        "type": "string",
                        "description": "Type of regulatory feature: 'all', 'promoter', 'enhancer', 'CTCF', 'TF_binding', 'open_chromatin' (default: 'all')",
                        "default": "all"
                    },
                    "max_features": {
                        "type": "integer",
                        "description": "Maximum number of features to return (default 50)",
                        "default": 50
                    }
                },
                "required": ["gene_id"]
            }
        }

    def real_execute(self, **kwargs) -> ToolResult:
        """Execute real Ensembl Regulatory Build API query."""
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
                "source": "Ensembl Regulatory Build",
                "version": self.version,
                "url": self.base_url
            }
        )

    async def _async_query(
        self,
        gene_id: str = None,
        region: str = None,  # Genomic region (chr:start-end)
        species: str = "human",
        feature_type: str = "all",
        max_features: int = 50,
        **kwargs
    ) -> Dict[str, Any]:
        """Query Ensembl REST API for regulatory features."""
        # Validate inputs
        if not gene_id and not region:
            return {"error": "Either gene_id or region must be provided"}

        try:
            headers = {"Content-Type": "application/json"}
            start = end = strand = None
            window = 0
            async with httpx.AsyncClient(timeout=30.0) as client:
                # If region provided directly, parse it
                if region:
                    import re
                    # Parse region format: chr17:7661779-7687550 or 17:7661779-7687550
                    match = re.match(r'(?:chr)?(\w+):(\d+)-(\d+)', region)
                    if not match:
                        return {"error": f"Invalid region format: {region}. Expected chr:start-end"}
                    chromosome = match.group(1)
                    region_start = int(match.group(2))
                    region_end = int(match.group(3))
                    ensembl_id = None
                else:
                    # First, if gene symbol provided, convert to Ensembl ID
                    ensembl_id = gene_id
                    if not gene_id.startswith("ENS"):
                        lookup_url = f"{self.base_url}/xrefs/symbol/{species}/{gene_id}"
                        response = await client.get(lookup_url, headers=headers)
                        response.raise_for_status()
                        xref_data = response.json()

                        if not xref_data:
                            return {"error": f"Gene symbol '{gene_id}' not found for species '{species}'"}

                        ensembl_id = xref_data[0]["id"]

                    # Get gene location
                    gene_url = f"{self.base_url}/lookup/id/{ensembl_id}"
                    response = await client.get(gene_url, headers=headers, params={"expand": 1})
                    response.raise_for_status()
                    gene_data = response.json()

                    chromosome = gene_data.get("seq_region_name")
                    start = gene_data.get("start")
                    end = gene_data.get("end")
                    strand = gene_data.get("strand")

                    # Expand region to capture regulatory elements (±50kb)
                    window = 50000
                    region_start = max(1, start - window)
                    region_end = end + window

                # Query regulatory features in region
                regulatory_url = f"{self.base_url}/overlap/region/{species}/{chromosome}:{region_start}-{region_end}"
                params = {"feature": "regulatory"}
                response = await client.get(regulatory_url, headers=headers, params=params)
                response.raise_for_status()
                regulatory_data = response.json()

                # Parse and filter regulatory features
                features = []
                feature_type_map = {
                    "promoter": "Promoter",
                    "enhancer": "Enhancer",
                    "CTCF": "CTCF Binding Site",
                    "TF_binding": "TF binding site",
                    "open_chromatin": "Open chromatin"
                }

                for feature in regulatory_data[:max_features]:
                    feature_info = {
                        "feature_id": feature.get("id", ""),
                        "feature_type": feature.get("feature_type", ""),
                        "chromosome": feature.get("seq_region_name", ""),
                        "start": feature.get("start"),
                        "end": feature.get("end"),
                        "strand": feature.get("strand", 0),
                        "description": feature.get("description", ""),
                        "activity": feature.get("activity", [])
                    }

                    # Filter by feature type if specified
                    if feature_type == "all":
                        features.append(feature_info)
                    else:
                        target_type = feature_type_map.get(feature_type, feature_type)
                        if target_type.lower() in feature_info["feature_type"].lower():
                            features.append(feature_info)

                # Count features by type
                feature_counts = {}
                for feature in features:
                    ftype = feature["feature_type"]
                    feature_counts[ftype] = feature_counts.get(ftype, 0) + 1

                return {
                    "gene_id": gene_id,
                    "ensembl_id": ensembl_id,
                    "species": species,
                    "gene_location": {
                        "chromosome": chromosome,
                        "start": start,
                        "end": end,
                        "strand": strand
                    },
                    "search_region": {
                        "chromosome": chromosome,
                        "start": region_start,
                        "end": region_end,
                        "window_kb": window // 1000
                    },
                    "feature_count": len(features),
                    "feature_counts_by_type": feature_counts,
                    "regulatory_features": features
                }

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return {"error": f"Gene '{gene_id}' not found in Ensembl for species '{species}'"}
            return {"error": f"HTTP error from Ensembl API: {e.response.status_code}"}
        except httpx.RequestError as e:
            return {"error": f"Network error accessing Ensembl API: {str(e)}"}
        except Exception as e:
            return {"error": f"Error querying Ensembl Regulatory Build: {str(e)}"}

    def mock_execute(self, **kwargs) -> ToolResult:
        """Return realistic mock Ensembl Regulatory Build data."""
        gene_id = kwargs.get("gene_id", "TP53")
        species = kwargs.get("species", "human")
        feature_type = kwargs.get("feature_type", "all")

        mock_features = [
            {
                "feature_id": "ENSR00000123456",
                "feature_type": "Promoter",
                "chromosome": "17",
                "start": 7661779,
                "end": 7661979,
                "strand": -1,
                "description": "Promoter region for TP53",
                "activity": ["ACTIVE", "POISED", "REPRESSED", "INACTIVE", "NA"]
            },
            {
                "feature_id": "ENSR00000123457",
                "feature_type": "Enhancer",
                "chromosome": "17",
                "start": 7590000,
                "end": 7592000,
                "strand": 0,
                "description": "Distal enhancer element",
                "activity": ["ACTIVE", "INACTIVE", "NA"]
            },
            {
                "feature_id": "ENSR00000123458",
                "feature_type": "CTCF Binding Site",
                "chromosome": "17",
                "start": 7670000,
                "end": 7670500,
                "strand": 0,
                "description": "CTCF binding site",
                "activity": ["ACTIVE"]
            },
            {
                "feature_id": "ENSR00000123459",
                "feature_type": "TF binding site",
                "chromosome": "17",
                "start": 7661800,
                "end": 7661850,
                "strand": -1,
                "description": "Transcription factor binding site",
                "activity": ["ACTIVE", "POISED"]
            },
            {
                "feature_id": "ENSR00000123460",
                "feature_type": "Open chromatin",
                "chromosome": "17",
                "start": 7661700,
                "end": 7662200,
                "strand": 0,
                "description": "Open chromatin region",
                "activity": ["ACTIVE"]
            },
            {
                "feature_id": "ENSR00000123461",
                "feature_type": "Enhancer",
                "chromosome": "17",
                "start": 7720000,
                "end": 7721500,
                "strand": 0,
                "description": "Distal enhancer element",
                "activity": ["ACTIVE", "POISED"]
            },
            {
                "feature_id": "ENSR00000123462",
                "feature_type": "Promoter flanking region",
                "chromosome": "17",
                "start": 7661500,
                "end": 7661779,
                "strand": -1,
                "description": "Promoter flanking region",
                "activity": ["ACTIVE"]
            }
        ]

        # Filter by feature type if specified
        if feature_type != "all":
            feature_type_map = {
                "promoter": "Promoter",
                "enhancer": "Enhancer",
                "CTCF": "CTCF",
                "TF_binding": "TF binding",
                "open_chromatin": "Open chromatin"
            }
            target_type = feature_type_map.get(feature_type, feature_type)
            mock_features = [f for f in mock_features if target_type.lower() in f["feature_type"].lower()]

        # Count features by type
        feature_counts = {}
        for feature in mock_features:
            ftype = feature["feature_type"]
            feature_counts[ftype] = feature_counts.get(ftype, 0) + 1

        return ToolResult(
            success=True,
            data={
                "gene_id": gene_id,
                "ensembl_id": "ENSG00000141510",
                "species": species,
                "gene_location": {
                    "chromosome": "17",
                    "start": 7661779,
                    "end": 7687550,
                    "strand": -1
                },
                "search_region": {
                    "chromosome": "17",
                    "start": 7611779,
                    "end": 7737550,
                    "window_kb": 50
                },
                "feature_count": len(mock_features),
                "feature_counts_by_type": feature_counts,
                "regulatory_features": mock_features
            },
            metadata={"mock": True, "source": "Ensembl Regulatory Build"}
        )
