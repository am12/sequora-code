"""
Ensembl VEP: Comprehensive variant effect prediction and annotation.

Ensembl Variant Effect Predictor (VEP) is the gold standard for variant annotation,
integrating predictions from multiple tools and databases in a single query.

Key capabilities:
- Transcript consequences (missense, nonsense, splice, frameshift, etc.)
- Protein impact prediction (SIFT, PolyPhen-2)
- Conservation scores (GERP, phyloP, phastCons)
- AlphaMissense pathogenicity scores
- ClinVar clinical significance
- Population frequencies (gnomAD, 1000 Genomes, ESP)
- Regulatory feature overlap
- Transcript-specific predictions

Integrated Predictors:
- SIFT: Deleteriousness prediction
- PolyPhen-2: Functional impact prediction
- AlphaMissense: Missense pathogenicity (71M variants)
- CADD: Combined Annotation Dependent Depletion (via plugin)
- REVEL: Ensemble missense predictor (via plugin)
- Conservation: GERP++, phyloP, phastCons

Reference:
- Ensembl: https://www.ensembl.org/info/docs/tools/vep/
- REST API: https://rest.ensembl.org/documentation/info/vep_region_get
- Paper: McLaren et al. (2016) Genome Biology
"""

import httpx
import asyncio
import os
import re
from typing import Dict, List, Optional, Any, Union
from pathlib import Path

from sequora_mcp.tools.base import BioinformaticsTool, ToolResult, run_async
from sequora_mcp.tools.protein_id_mapping import is_uniprot_accession, uniprot_to_ensembl_proteins


class EnsemblVEPTool(BioinformaticsTool):
    """
    Annotate variants using Ensembl Variant Effect Predictor.

    Ensembl VEP provides comprehensive variant annotation including:
    - Functional consequences (missense, nonsense, splice, regulatory)
    - Pathogenicity predictions (SIFT, PolyPhen, AlphaMissense)
    - Clinical significance (ClinVar)
    - Population frequencies (gnomAD, 1000G, ESP)
    - Conservation scores
    - Regulatory impacts

    Usage:
        tool = EnsemblVEPTool(use_mock=False)

        # Option 1: Genomic position
        result = tool.execute(
            variant="17:7674220:G:A",
            genome_build="GRCh38"
        )

        # Option 2: HGVS notation
        result = tool.execute(
            variant="ENST00000269305:c.215C>G",
            genome_build="GRCh38"
        )

        # Option 3: rsID
        result = tool.execute(
            variant="rs1042522",
            genome_build="GRCh38"
        )
    """

    def __init__(self, use_mock: bool = False, **kwargs):
        """
        Initialize Ensembl VEP tool.

        Args:
            use_mock: If True, use mock execution for testing
            **kwargs: Additional configuration (base_url, timeout)
        """
        super().__init__(use_mock=use_mock, **kwargs)

        # Ensembl REST API (public, no auth required)
        self.base_url = kwargs.get("base_url", "https://rest.ensembl.org")
        self.timeout = kwargs.get("timeout", 60.0)

    @property
    def schema(self) -> Dict:
        return {
            "name": "annotate_variant_vep",
            "description": (
                "Annotate genetic variants using Ensembl VEP. Returns comprehensive "
                "variant annotation including transcript consequences, pathogenicity "
                "predictions (SIFT, PolyPhen-2, AlphaMissense), ClinVar clinical "
                "significance, population frequencies (gnomAD), conservation scores, "
                "and regulatory impacts. Supports genomic coordinates, HGVS notation, "
                "and rsIDs."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "variant": {
                        "type": "string",
                        "description": (
                            "Variant identifier. Formats supported:\n"
                            "- Genomic: 'chr:pos:ref:alt' (e.g., '17:7674220:G:A')\n"
                            "- HGVS: 'transcript:c.change' (e.g., 'ENST00000269305:c.215C>G')\n"
                            "- rsID: 'rs1042522'\n"
                            "- Region: 'chr:start-end' for range queries"
                        )
                    },
                    "genome_build": {
                        "type": "string",
                        "description": "Reference genome build",
                        "enum": ["GRCh38", "GRCh37"],
                        "default": "GRCh38"
                    },
                    "include_consequences": {
                        "type": "boolean",
                        "description": "Include detailed transcript consequences",
                        "default": True
                    },
                    "include_predictions": {
                        "type": "boolean",
                        "description": "Include SIFT, PolyPhen, AlphaMissense predictions",
                        "default": True
                    },
                    "include_frequencies": {
                        "type": "boolean",
                        "description": "Include population allele frequencies (gnomAD, 1000G)",
                        "default": True
                    },
                    "include_clinvar": {
                        "type": "boolean",
                        "description": "Include ClinVar clinical significance",
                        "default": True
                    },
                    "canonical_only": {
                        "type": "boolean",
                        "description": "Only report canonical transcript annotations",
                        "default": False
                    }
                },
                "required": ["variant"]
            }
        }

    def real_execute(
        self,
        variant: str,
        genome_build: str = "GRCh38",
        include_consequences: bool = True,
        include_predictions: bool = True,
        include_frequencies: bool = True,
        include_clinvar: bool = True,
        canonical_only: bool = False
    , **kwargs) -> ToolResult:
        """
        Execute Ensembl VEP annotation.

        Args:
            variant: Variant identifier (genomic, HGVS, or rsID)
            genome_build: Reference genome build (GRCh38 or GRCh37)
            include_consequences: Include transcript consequences
            include_predictions: Include pathogenicity predictions
            include_frequencies: Include population frequencies
            include_clinvar: Include ClinVar annotations
            canonical_only: Only canonical transcripts

        Returns:
            ToolResult with comprehensive variant annotation
        """
        # Runs that disable ClinVar (e.g. the VEP benchmark's no-ClinVar condition)
        # remove query_clinvar from the agent's tools, but this tool used to put
        # ClinVar's clinical_significance in its own output, which leaked the
        # answer for 12% of Clinical-dataset variants in the 2026-08-28 run.
        if os.environ.get("SEQUORA_DISABLE_CLINVAR", "").lower() in ("1", "true", "yes"):
            include_clinvar = False
        result = run_async(
            self._async_annotate(
                variant, genome_build, include_consequences,
                include_predictions, include_frequencies,
                include_clinvar, canonical_only
            )
        )
        # Protein HGVS on a UniProt accession: Ensembl resolves some accessions and
        # rejects others with a 400. Retry with the canonical isoform's Ensembl
        # protein IDs, which it always resolves.
        m = re.match(r"^([A-Z0-9]+)(?:-\d+)?:(p\..+)$", variant.strip())
        if (not result.success and m and is_uniprot_accession(m.group(1))
                and "Invalid variant format" in (result.error or "")):
            for ensp in uniprot_to_ensembl_proteins(m.group(1))[:2]:
                retry = run_async(
                    self._async_annotate(
                        f"{ensp}:{m.group(2)}", genome_build, include_consequences,
                        include_predictions, include_frequencies,
                        include_clinvar, canonical_only
                    )
                )
                if retry.success:
                    retry.metadata = {**(retry.metadata or {}), "variant_input": variant,
                                      "resolved_as": f"{ensp}:{m.group(2)}"}
                    return retry
        return result

    async def _async_annotate(
        self,
        variant: str,
        genome_build: str,
        include_consequences: bool,
        include_predictions: bool,
        include_frequencies: bool,
        include_clinvar: bool,
        canonical_only: bool
    ) -> ToolResult:
        """
        Async implementation of VEP annotation.

        Strategy:
        1. Parse variant format (genomic, HGVS, rsID)
        2. Query Ensembl VEP REST API
        3. Extract and structure annotations
        4. Integrate predictions and frequencies
        """
        # Determine variant format and endpoint
        variant_type, parsed_variant = self._parse_variant(variant)

        if not parsed_variant:
            return ToolResult(
                success=False,
                data=None,
                error=f"Invalid variant format: {variant}. Use 'chr:pos:ref:alt', HGVS, or rsID."
            )

        # Map genome build to Ensembl species
        species = "human" if "GRCh" in genome_build else "human"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                # Build VEP query
                if variant_type == "genomic":
                    # Use region endpoint for genomic coordinates
                    endpoint = f"/vep/{species}/region/{parsed_variant}"
                elif variant_type == "hgvs":
                    # Use HGVS endpoint
                    endpoint = f"/vep/{species}/hgvs/{parsed_variant}"
                elif variant_type == "rsid":
                    # Use ID endpoint for rsID
                    endpoint = f"/vep/{species}/id/{parsed_variant}"
                else:
                    return ToolResult(
                        success=False,
                        data=None,
                        error=f"Unsupported variant type: {variant_type}"
                    )

                # Build parameters
                params = {
                    "content-type": "application/json",
                }

                # Add optional features
                if include_predictions:
                    params["SIFT"] = "p"
                    params["PolyPhen"] = "p"
                    params["AlphaMissense"] = 1

                if include_frequencies:
                    params["gnomAD"] = 1
                    params["af_1kg"] = 1
                    params["af_esp"] = 1

                if include_clinvar:
                    params["var_synonyms"] = 1  # Includes ClinVar IDs

                if canonical_only:
                    params["canonical"] = 1

                # Query VEP
                url = f"{self.base_url}{endpoint}"

                # See alphamissense_tools.py for why this retries: Ensembl's VEP REST
                # backend returns transient 429/5xx and timeouts often enough in practice
                # that a bare single attempt wastes an agent turn on errors a short retry
                # would absorb. Permanent errors (400/404) are not retried.
                retry_exc = None
                for attempt in range(3):
                    try:
                        response = await client.get(url, params=params)
                        response.raise_for_status()
                        retry_exc = None
                        break
                    except httpx.TimeoutException as e:
                        retry_exc = e
                    except httpx.HTTPStatusError as e:
                        if e.response.status_code not in (429, 500, 502, 503, 504):
                            raise
                        retry_exc = e
                    if attempt < 2:
                        await asyncio.sleep(2 * (attempt + 1))
                if retry_exc is not None:
                    raise retry_exc

                vep_data = response.json()

                # Parse and structure results
                if not vep_data:
                    return ToolResult(
                        success=False,
                        data=None,
                        error="VEP returned no annotations for this variant"
                    )

                # VEP returns a list (one entry per input variant)
                if isinstance(vep_data, list):
                    vep_entry = vep_data[0] if vep_data else {}
                else:
                    vep_entry = vep_data

                # Structure output
                result_data = self._structure_vep_output(
                    vep_entry,
                    include_consequences,
                    include_predictions,
                    include_frequencies,
                    include_clinvar
                )

                return ToolResult(
                    success=True,
                    data=result_data,
                    metadata={
                        "api": "ensembl_vep",
                        "genome_build": genome_build,
                        "variant_input": variant
                    }
                )

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 400:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Invalid variant format or coordinates: {e.response.text}"
                )
            elif e.response.status_code == 404:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Variant not found: {variant}"
                )
            else:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Ensembl VEP API error ({e.response.status_code}): {e.response.text[:200]}"
                )

        except httpx.TimeoutException:
            return ToolResult(
                success=False,
                data=None,
                error="Ensembl VEP API timeout. Try again later."
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"VEP annotation failed: {type(e).__name__}: {e}"
            )

    def _parse_variant(self, variant: str) -> tuple:
        """
        Parse variant string to determine format.

        Returns:
            (variant_type, parsed_variant) tuple
            variant_type: "genomic", "hgvs", "rsid", or None
        """
        # Remove whitespace
        variant = variant.strip()

        # Check for rsID (rs followed by digits)
        if re.match(r'^rs\d+$', variant):
            return ("rsid", variant)

        # Check for HGVS notation (contains :c. or :p. or :g.)
        if re.search(r':[cgp]\.', variant):
            return ("hgvs", variant)

        # Check for genomic coordinates (chr:pos:ref:alt or chr:pos-end)
        # Format: chr:pos:ref:alt - convert to Ensembl format chr:start-end/allele
        genomic_match = re.match(r'^(\w+):(\d+):([ATGC]+):([ATGC]+)$', variant, re.IGNORECASE)
        if genomic_match:
            chrom, pos, ref, alt = genomic_match.groups()
            pos = int(pos)

            # Calculate end position based on reference length
            # For SNV: start=end
            # For deletion: end = start + len(ref) - 1
            # For insertion: start=end (insertion point)
            if len(ref) == len(alt) == 1:
                # SNV
                end = pos
            elif len(ref) > len(alt):
                # Deletion
                end = pos + len(ref) - 1
            else:
                # Insertion or complex
                end = pos + len(ref) - 1 if len(ref) > 0 else pos

            # Ensembl VEP format: chr:start-end/allele
            ensembl_format = f"{chrom}:{pos}-{end}/{alt}"
            return ("genomic", ensembl_format)

        # Check for range format (chr:start-end)
        range_match = re.match(r'^(\w+):(\d+)-(\d+)$', variant)
        if range_match:
            return ("genomic", variant)

        return (None, None)

    def _structure_vep_output(
        self,
        vep_entry: Dict,
        include_consequences: bool,
        include_predictions: bool,
        include_frequencies: bool,
        include_clinvar: bool
    ) -> Dict[str, Any]:
        """Structure VEP output into organized result."""
        output = {
            "input_variant": vep_entry.get("input", ""),
            "variant_id": vep_entry.get("id", ""),
            "allele_string": vep_entry.get("allele_string", ""),
            "most_severe_consequence": vep_entry.get("most_severe_consequence", ""),
        }

        # Genomic location
        if "seq_region_name" in vep_entry:
            output["location"] = {
                "chromosome": vep_entry.get("seq_region_name"),
                "start": vep_entry.get("start"),
                "end": vep_entry.get("end"),
                "strand": vep_entry.get("strand"),
                "assembly": vep_entry.get("assembly_name", "GRCh38")
            }

        # Transcript consequences
        if include_consequences and "transcript_consequences" in vep_entry:
            output["transcript_consequences"] = []
            for tc in vep_entry["transcript_consequences"]:
                consequence = {
                    "transcript_id": tc.get("transcript_id"),
                    "gene_id": tc.get("gene_id"),
                    "gene_symbol": tc.get("gene_symbol"),
                    "consequence_terms": tc.get("consequence_terms", []),
                    "impact": tc.get("impact"),
                    "biotype": tc.get("biotype"),
                }

                # Protein change
                if "amino_acids" in tc:
                    consequence["amino_acids"] = tc["amino_acids"]
                if "protein_start" in tc:
                    consequence["protein_position"] = tc["protein_start"]
                if "codons" in tc:
                    consequence["codons"] = tc["codons"]
                if "hgvsc" in tc:
                    consequence["hgvs_c"] = tc["hgvsc"]
                if "hgvsp" in tc:
                    consequence["hgvs_p"] = tc["hgvsp"]

                # Predictions (if requested)
                if include_predictions:
                    predictions = {}

                    if "sift_prediction" in tc:
                        predictions["sift"] = {
                            "prediction": tc["sift_prediction"],
                            "score": tc.get("sift_score")
                        }

                    if "polyphen_prediction" in tc:
                        predictions["polyphen"] = {
                            "prediction": tc["polyphen_prediction"],
                            "score": tc.get("polyphen_score")
                        }

                    # AlphaMissense is nested under "alphamissense" in the REST
                    # response (see alphamissense_tools.py); the flat "am_class" key
                    # this used to read never appears, so it was always dropped.
                    am = tc.get("alphamissense")
                    if isinstance(am, dict) and am.get("am_pathogenicity") is not None:
                        predictions["alphamissense"] = {
                            "classification": am.get("am_class"),
                            "score": am.get("am_pathogenicity")
                        }

                    if predictions:
                        consequence["predictions"] = predictions

                output["transcript_consequences"].append(consequence)

        # Population frequencies
        if include_frequencies and "colocated_variants" in vep_entry:
            frequencies = {}
            for cv in vep_entry["colocated_variants"]:
                if "frequencies" in cv:
                    for pop, freq_data in cv["frequencies"].items():
                        frequencies[pop] = freq_data

            if frequencies:
                output["population_frequencies"] = frequencies

        # ClinVar
        if include_clinvar and "colocated_variants" in vep_entry:
            for cv in vep_entry["colocated_variants"]:
                if "clin_sig" in cv:
                    output["clinvar"] = {
                        "clinical_significance": cv["clin_sig"],
                        "variant_id": cv.get("id")
                    }
                    break

        return output

    def mock_execute(
        self,
        variant: str,
        genome_build: str = "GRCh38",
        include_consequences: bool = True,
        include_predictions: bool = True,
        include_frequencies: bool = True,
        include_clinvar: bool = True,
        canonical_only: bool = False
    ) -> ToolResult:
        """Mock VEP execution for testing."""
        return ToolResult(
            success=True,
            data={
                "input_variant": variant,
                "variant_id": "rs1042522",
                "allele_string": "C/G",
                "most_severe_consequence": "missense_variant",
                "location": {
                    "chromosome": "17",
                    "start": 7674220,
                    "end": 7674220,
                    "strand": 1,
                    "assembly": genome_build
                },
                "transcript_consequences": [
                    {
                        "transcript_id": "ENST00000269305",
                        "gene_id": "ENSG00000141510",
                        "gene_symbol": "TP53",
                        "consequence_terms": ["missense_variant"],
                        "impact": "MODERATE",
                        "biotype": "protein_coding",
                        "amino_acids": "P/R",
                        "protein_position": 72,
                        "codons": "Ccc/Cgc",
                        "hgvs_c": "ENST00000269305.8:c.215C>G",
                        "hgvs_p": "ENSP00000269305.4:p.Pro72Arg",
                        "predictions": {
                            "sift": {"prediction": "tolerated", "score": 0.24},
                            "polyphen": {"prediction": "benign", "score": 0.001},
                            "alphamissense": {"classification": "likely_benign", "score": 0.15}
                        }
                    }
                ],
                "population_frequencies": {
                    "gnomAD": {"allele_freq": 0.37},
                    "1000G": {"allele_freq": 0.35}
                },
                "clinvar": {
                    "clinical_significance": ["benign"],
                    "variant_id": "rs1042522"
                }
            },
            metadata={"mock": True, "genome_build": genome_build}
        )
