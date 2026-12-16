"""
STRING Database Tool - Protein-Protein Interaction Networks

Provides access to the STRING database for querying protein-protein interactions,
functional associations, and network neighborhoods.

API Documentation: https://string-db.org/help/api/
"""

import httpx
import asyncio
import re
from typing import Optional, List, Dict, Any
from .base import BioinformaticsTool, ToolResult, run_async


# UniProt's own published accession-number format (see
# https://www.uniprot.org/help/accession_numbers): either the 6-character
# "old" format ([OPQ][0-9][A-Z0-9]{3}[0-9], e.g. P04637, Q9BGT9) or the
# 6-or-10-character "new" format ([A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2},
# e.g. A0A024QZP7). Gene symbols and other free-text identifiers never match
# this. Verified against real accessions: P04637 (human TP53), Q9BGT9
# (macaque, taxon 9541), and A0A024QZP7 (10-char TrEMBL-style accession).
UNIPROT_ACCESSION_RE = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$"
)

# UniProt REST API base, used only for resolving a UniProt accession's real
# NCBI taxonomy ID (see StringInteractionTool._resolve_taxon_id below).
UNIPROT_TAXON_API = "https://rest.uniprot.org"


class StringInteractionTool(BioinformaticsTool):
    """
    STRING database protein interaction network tool.

    Query protein-protein interactions from STRING database, including:
    - Physical interactions (experimental)
    - Functional associations (predicted)
    - Text-mining derived associations
    - Database-curated interactions

    Provides confidence scores and interaction sources for each partner.
    """

    #: STRING's implicit default species (human). Also doubles as the
    #: sentinel this tool checks a caller's `species` value against to
    #: decide whether a UniProt-accession-style query is eligible for
    #: automatic taxon-ID resolution -- see _resolve_taxon_id and the
    #: trigger-condition comment in _async_query.
    DEFAULT_SPECIES = 9606

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.base_url = "https://string-db.org/api"
        self.version = "11.5"
        # In-memory cache of accession -> resolved NCBI taxon ID (or None if
        # resolution failed), scoped to this tool instance's lifetime. Not
        # persisted to disk -- just avoids redundant UniProt calls when the
        # same accession is queried more than once in one session.
        self._taxon_id_cache: Dict[str, Optional[int]] = {}

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_string_interactions",
            "description": "Query STRING database for protein-protein interactions and functional associations",
            "input_schema": {
                "type": "object",
                "properties": {
                    "protein_id": {
                        "type": "string",
                        "description": "Protein identifier: UniProt ID, gene name, or STRING ID"
                    },
                    "species": {
                        "type": "integer",
                        "description": (
                            "NCBI taxonomy ID (default: 9606 for human). Optional when "
                            "protein_id is a UniProt accession (e.g. 'Q9BGT9') and left "
                            "at the default: the tool auto-resolves the real taxon ID "
                            "from UniProt in that case, so non-human accessions no "
                            "longer need the caller to already know their species. An "
                            "explicit non-default value is always honored as-is and "
                            "never overridden. Gene-name queries (e.g. 'TP53') are "
                            "unaffected by auto-resolution -- pass the correct species "
                            "explicitly for those, as before."
                        ),
                        "default": 9606
                    },
                    "max_interactions": {
                        "type": "integer",
                        "description": "Maximum number of interactions to return (default: 10, max: 100)",
                        "default": 10
                    },
                    "confidence_threshold": {
                        "type": "number",
                        "description": "Minimum confidence score 0-1 (default: 0.4, medium confidence)",
                        "default": 0.4
                    },
                    "network_type": {
                        "type": "string",
                        "description": "Network type: 'functional' (default) or 'physical'",
                        "enum": ["functional", "physical"],
                        "default": "functional"
                    }
                },
                "required": ["protein_id"]
            }
        }

    def real_execute(self, **kwargs) -> ToolResult:
        """Execute real STRING API query."""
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
                "source": "STRING",
                "version": self.version,
                "url": f"{self.base_url}"
            }
        )

    async def _async_query(
        self,
        protein_id: Optional[str] = None,
        gene_name: Optional[str] = None,
        species: int = 9606,
        max_interactions: int = 10,
        confidence_threshold: float = 0.4,
        network_type: str = "functional",
        **kwargs
    ) -> Dict[str, Any]:
        """
        Query STRING API for protein interactions.

        Args:
            protein_id: Protein identifier (UniProt, gene name, STRING ID)
            gene_name: Gene symbol -- documented alias for protein_id. Previously
                silently dropped: this method only ever read protein_id, so the
                server wrapper's gene_name-only callers sent identifiers=None to
                STRING and got a 400 "no input provided".
            species: NCBI taxonomy ID. If protein_id is a UniProt accession and
                species is left at the default (9606), the real taxon ID is
                auto-resolved from UniProt before querying STRING -- see the
                trigger-condition comment below and _resolve_taxon_id.
            max_interactions: Maximum number of interactions to return
            confidence_threshold: Minimum confidence score (0-1)
            network_type: 'functional' or 'physical'

        Returns:
            Dict with interaction data or error
        """
        protein_id = protein_id or gene_name
        if not protein_id:
            # Deliberately spells out the exact accepted parameter names.
            # Root cause (confirmed live, 2026-08-25): FastMCP validates
            # kwargs against a pydantic model built from this function's own
            # signature and silently DROPS any unrecognized key (e.g. a
            # caller passing gene_symbol=/gene=/query=/identifier= instead of
            # the real gene_name=) rather than raising -- so a typo'd param
            # name and "genuinely no identifier available" both land here
            # indistinguishably, with the call otherwise proceeding as if
            # only default values were given. This tool has no way to see
            # what the caller actually tried to pass (FastMCP already
            # discarded it before real_execute ever runs), so the fix is to
            # make the failure self-correcting: name the two accepted
            # parameters explicitly so a caller who used a wrong name can fix
            # it on retry instead of concluding no data exists.
            return {
                "error": (
                    "No protein identifier recognized. This tool accepts "
                    "exactly protein_id= (UniProt accession, Ensembl ID, "
                    "gene symbol, or STRING ID) or gene_name= (gene symbol) "
                    "-- no other parameter name is recognized for the "
                    "identifier, and an unrecognized one is silently dropped "
                    "rather than erroring. Retry with one of these two names."
                )
            }

        species_auto_resolved = False

        try:
            # Normalize species to an int up front. The MCP server wrapper
            # (pathways_disease_server.py) declares `species` as a str
            # (default "9606"), so depending on call path this can arrive
            # here as an int, a numeric string, or (via this method's own
            # default) already an int. Every comparison/lookup below -- the
            # auto-resolve default check, the STRING request params,
            # _get_species_name -- needs a real int.
            try:
                species = int(species) if species is not None else self.DEFAULT_SPECIES
            except (TypeError, ValueError):
                species = self.DEFAULT_SPECIES

            # Auto-resolve the real NCBI taxon ID for UniProt-accession-style
            # queries left at the default species. Previously this tool
            # queried STRING with whatever `species` it was given -- almost
            # always 9606 (human), since that's the default at every call
            # layer -- with no way to discover the correct value for a
            # non-human protein. STRING then correctly refuses to resolve a
            # non-human accession against the human namespace (e.g. "Could
            # not resolve 'Q9BGT9' to a STRING identifier in species 9606"),
            # which is STRING behaving correctly given wrong input, not a
            # STRING-side bug. Confirmed live 2026-08-24/25 against a
            # 318-call, 63-organism benchmark: hardcoding species=9606 for
            # every call succeeded on only 80/318 (25%); resolving each
            # accession's real taxon ID from UniProt first (this exact
            # lookup, see _resolve_taxon_id) raised that to 269/318 (85%) in
            # the same benchmark.
            #
            # Trigger condition, deliberately narrow:
            #   (a) protein_id matches UNIPROT_ACCESSION_RE -- gene symbols
            #       like "TP53" never match, so gene-name-based queries are
            #       completely unaffected by this branch, exactly as before
            #       this fix (UniProt's lookup-by-accession endpoint can't
            #       resolve a gene symbol anyway, so there's nothing to gain
            #       by trying).
            #   (b) species == self.DEFAULT_SPECIES (9606) -- an explicit,
            #       non-default species is treated as a deliberate caller
            #       choice (e.g. an intentional cross-species query) and is
            #       never silently overridden. Note that by the time
            #       execution reaches this method, "caller didn't pass
            #       species" and "caller explicitly passed species=9606" are
            #       already indistinguishable -- the MCP server wrapper
            #       supplies "9606" as its own default before this method
            #       ever sees the call -- so both are intentionally treated
            #       the same way. A caller who supplies a UniProt accession
            #       *and* explicitly means human gets a harmless no-op (the
            #       accession simply re-resolves to 9606, at the cost of one
            #       extra cached UniProt call); a caller who supplies a
            #       non-human accession while leaving species at the default
            #       gets it corrected, which is this fix's entire purpose.
            if species == self.DEFAULT_SPECIES and UNIPROT_ACCESSION_RE.match(protein_id.strip().upper()):
                resolved_species = await self._resolve_taxon_id(protein_id.strip())
                if resolved_species is not None and resolved_species != species:
                    species = resolved_species
                    species_auto_resolved = True
                # else: either resolution failed (network error, accession
                # not found, unexpected response -- _resolve_taxon_id never
                # raises) or it confirmed the accession really is species
                # 9606. Either way, fall back to / keep the species value
                # already in hand rather than blocking or failing the
                # STRING call over a UniProt-side hiccup.

            # Validate inputs
            if max_interactions > 100:
                max_interactions = 100
            if confidence_threshold < 0 or confidence_threshold > 1:
                confidence_threshold = 0.4

            # Convert confidence to STRING score (0-1000)
            required_score = int(confidence_threshold * 1000)

            async with httpx.AsyncClient(timeout=30.0) as client:
                # Resolve the query protein's canonical STRING identity FIRST.
                # STRING's /network endpoint returns the full induced subgraph
                # among the queried protein and its top partners -- including
                # edges *between two partners* that don't touch the query at
                # all. The previous code inferred "the query protein" from
                # whichever protein happened to be protein_a on the first
                # edge, which is order-dependent: if that first edge is a
                # partner-partner edge, it misidentifies a partner as the
                # query. That corrupts every downstream edge classification --
                # concretely, it can make the real query protein show up as
                # its own "partner", and it inflates interaction_count to the
                # whole subnetwork's edge count (e.g. 13 for a 5-partner
                # network) instead of just the query's genuine direct edges
                # (5). Resolving identity via the dedicated ID-mapping
                # endpoint up front avoids all of that.
                protein_info = await self._get_protein_info(client, protein_id, species)
                if not protein_info:
                    return {
                        "error": f"Could not resolve '{protein_id}' to a STRING identifier "
                                 f"in species {species}"
                    }
                query_string_id = protein_info.get("string_id", "")
                query_preferred_name = protein_info.get("preferred_name", "") or protein_id

                # Query interaction network
                url = f"{self.base_url}/json/network"
                params = {
                    "identifiers": protein_id,
                    "species": species,
                    "limit": max_interactions,
                    "required_score": required_score,
                    "network_type": network_type
                }

                response = await client.get(url, params=params)
                response.raise_for_status()
                data = response.json()

                if not data:
                    return {
                        "error": f"No interactions found for protein '{protein_id}' in species {species}"
                    }

                # Parse interactions -- keep only edges that genuinely touch the
                # resolved query protein (matched by STRING ID, not name), and
                # dedupe partners (STRING can return both A->B and B->A for the
                # same pair).
                interactions = []
                seen_partners = set()

                for edge in data:
                    string_id_a = edge.get("stringId_A", "")
                    string_id_b = edge.get("stringId_B", "")
                    name_a = edge.get("preferredName_A", string_id_a)
                    name_b = edge.get("preferredName_B", string_id_b)

                    a_is_query = bool(query_string_id) and string_id_a == query_string_id
                    b_is_query = bool(query_string_id) and string_id_b == query_string_id

                    if a_is_query and not b_is_query:
                        partner, partner_string_id = name_b, string_id_b
                    elif b_is_query and not a_is_query:
                        partner, partner_string_id = name_a, string_id_a
                    else:
                        # Neither side is the query (a partner-partner edge from
                        # the induced subnetwork) or a degenerate self-loop --
                        # not a direct interaction of the queried protein.
                        continue

                    dedup_key = partner_string_id or partner
                    if dedup_key in seen_partners:
                        continue
                    seen_partners.add(dedup_key)

                    # Extract interaction details
                    interaction = {
                        "partner": partner,
                        "partner_string_id": partner_string_id,
                        "score": edge.get("score", 0),  # STRING JSON scores are already 0-1
                        "sources": []
                    }

                    # Add evidence sources with scores
                    evidence_types = {
                        "nscore": "neighborhood",
                        "fscore": "fusion",
                        "pscore": "phylogenetic_cooccurrence",
                        "ascore": "coexpression",
                        "escore": "experiments",
                        "dscore": "databases",
                        "tscore": "text_mining"
                    }

                    for score_key, source_name in evidence_types.items():
                        score = edge.get(score_key, 0)
                        if score > 0:
                            interaction["sources"].append({
                                "type": source_name,
                                "score": score
                            })

                    interactions.append(interaction)

                return {
                    "protein_id": protein_id,
                    "query_protein": query_preferred_name,
                    "protein_info": protein_info,
                    "species": species,
                    "species_name": self._get_species_name(species),
                    "species_auto_resolved": species_auto_resolved,
                    "network_type": network_type,
                    "confidence_threshold": confidence_threshold,
                    "interaction_count": len(interactions),
                    "interactions": interactions
                }

        except httpx.HTTPStatusError as e:
            return {"error": f"HTTP error from STRING API: {e.response.status_code} - {e.response.text}"}
        except httpx.RequestError as e:
            return {"error": f"Network error accessing STRING API: {str(e)}"}
        except Exception as e:
            return {"error": f"Error querying STRING database: {str(e)}"}

    async def _get_protein_info(
        self,
        client: httpx.AsyncClient,
        protein_id: str,
        species: int
    ) -> Dict[str, Any]:
        """
        Get additional protein information from STRING.

        Args:
            client: HTTP client
            protein_id: Protein identifier
            species: NCBI taxonomy ID

        Returns:
            Dict with protein information
        """
        try:
            url = f"{self.base_url}/json/get_string_ids"
            params = {
                "identifiers": protein_id,
                "species": species
            }

            response = await client.get(url, params=params)
            response.raise_for_status()
            data = response.json()

            if data:
                protein = data[0]
                return {
                    "string_id": protein.get("stringId", ""),
                    "preferred_name": protein.get("preferredName", ""),
                    "annotation": protein.get("annotation", "")
                }
            return {}

        except Exception:
            return {}

    async def _resolve_taxon_id(self, accession: str) -> Optional[int]:
        """
        Resolve the real NCBI taxonomy ID for a UniProt accession, straight
        from UniProt's own record (GET /uniprotkb/{accession}.json,
        fields=organism_id -- documented at https://www.uniprot.org/help/return_fields).

        Why this exists: STRING's `species` parameter has no auto-detection --
        the caller must already know the correct NCBI taxon ID, and this tool
        used to query STRING with whatever species it was handed, defaulting
        to 9606 (human) whenever the caller didn't override it. That silently
        breaks every non-human accession, because STRING correctly refuses to
        resolve e.g. a macaque or mouse accession against the human-only
        namespace ("Could not resolve '<id>' to a STRING identifier in
        species 9606"). Confirmed live 2026-08-24/25: a 318-call benchmark
        spanning 63 organisms got 80/318 (25%) success hardcoding
        species=9606 for every call; resolving each accession's real taxon ID
        via this exact endpoint first raised that to 269/318 (85%) in the
        same benchmark. Spot-verified individually too: Q9BGT9 (a real
        macaque UniProt accession) resolves here to taxon 9541, and a STRING
        query with species=9541 succeeds where species=9606 previously
        returned the "could not resolve" error above.

        Deliberately self-contained (owns its own short-lived client and
        try/except) so it's safe to call standalone and never raises --
        every failure mode (a non-UniProt-format identifier like a bare gene
        symbol, accession not found, network error, unexpected response
        shape) results in a clean `None`, letting the caller fall back to
        whatever species value it already had rather than blocking or
        crashing the STRING query over a UniProt-side hiccup. In normal use
        from _async_query, only ever called for identifiers that already
        matched UNIPROT_ACCESSION_RE -- the check here is defense in depth
        for any other/future caller, not the primary gate.

        Results are cached in self._taxon_id_cache for the life of this tool
        instance (in-memory only, not persisted to disk) -- repeat queries
        for the same accession in one session (common in batch/benchmark use)
        don't re-hit UniProt.

        Args:
            accession: Candidate UniProt accession (e.g. 'Q9BGT9')

        Returns:
            The resolved NCBI taxon ID as an int, or None if resolution
            wasn't possible for any reason.
        """
        accession = accession.strip()
        if accession in self._taxon_id_cache:
            return self._taxon_id_cache[accession]

        taxon_id: Optional[int] = None
        if UNIPROT_ACCESSION_RE.match(accession.upper()):
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    response = await client.get(
                        f"{UNIPROT_TAXON_API}/uniprotkb/{accession}.json",
                        params={"fields": "organism_id"},
                    )
                    response.raise_for_status()
                    candidate = response.json().get("organism", {}).get("taxonId")
                    if isinstance(candidate, int):
                        taxon_id = candidate
            except (httpx.HTTPError, ValueError, AttributeError, TypeError):
                # HTTPError: network failure, timeout, or non-2xx (e.g. 404
                # for an accession that doesn't exist / was demerged).
                # ValueError: response body wasn't valid JSON.
                # AttributeError/TypeError: JSON parsed but not shaped as
                # expected (e.g. "organism" missing or not a dict).
                taxon_id = None

        self._taxon_id_cache[accession] = taxon_id
        return taxon_id

    def _get_species_name(self, species: int) -> str:
        """Get common species name from taxonomy ID."""
        species_map = {
            9606: "Homo sapiens (human)",
            10090: "Mus musculus (mouse)",
            10116: "Rattus norvegicus (rat)",
            7227: "Drosophila melanogaster (fruit fly)",
            6239: "Caenorhabditis elegans (worm)",
            7955: "Danio rerio (zebrafish)",
            4932: "Saccharomyces cerevisiae (yeast)",
            511145: "Escherichia coli K-12",
            562: "Escherichia coli"
        }
        return species_map.get(species, f"Taxonomy ID {species}")

    def mock_execute(self, **kwargs) -> ToolResult:
        """Return realistic mock interaction data."""
        # Validate required parameter
        protein_id = kwargs.get("protein_id")
        if not protein_id:
            return ToolResult(
                success=False,
                error="protein_id is required",
                data={}
            )

        species = kwargs.get("species", 9606)
        max_interactions = kwargs.get("max_interactions", 10)
        confidence_threshold = kwargs.get("confidence_threshold", 0.4)
        network_type = kwargs.get("network_type", "functional")

        # Mock data for TP53 (tumor protein p53)
        mock_interactions = [
            {
                "partner": "MDM2",
                "partner_string_id": "9606.ENSP00000258149",
                "score": 0.999,
                "sources": [
                    {"type": "experiments", "score": 0.999},
                    {"type": "databases", "score": 0.999},
                    {"type": "text_mining", "score": 0.995}
                ]
            },
            {
                "partner": "MDM4",
                "partner_string_id": "9606.ENSP00000367182",
                "score": 0.985,
                "sources": [
                    {"type": "experiments", "score": 0.950},
                    {"type": "databases", "score": 0.900},
                    {"type": "text_mining", "score": 0.980}
                ]
            },
            {
                "partner": "ATM",
                "partner_string_id": "9606.ENSP00000278616",
                "score": 0.950,
                "sources": [
                    {"type": "experiments", "score": 0.920},
                    {"type": "databases", "score": 0.850},
                    {"type": "text_mining", "score": 0.900}
                ]
            },
            {
                "partner": "CHEK2",
                "partner_string_id": "9606.ENSP00000382580",
                "score": 0.920,
                "sources": [
                    {"type": "experiments", "score": 0.890},
                    {"type": "databases", "score": 0.800},
                    {"type": "text_mining", "score": 0.850}
                ]
            },
            {
                "partner": "CDKN1A",
                "partner_string_id": "9606.ENSP00000244741",
                "score": 0.900,
                "sources": [
                    {"type": "experiments", "score": 0.850},
                    {"type": "databases", "score": 0.750},
                    {"type": "text_mining", "score": 0.900}
                ]
            },
            {
                "partner": "BCL2",
                "partner_string_id": "9606.ENSP00000329439",
                "score": 0.850,
                "sources": [
                    {"type": "text_mining", "score": 0.800},
                    {"type": "databases", "score": 0.600}
                ]
            },
            {
                "partner": "TP73",
                "partner_string_id": "9606.ENSP00000361066",
                "score": 0.820,
                "sources": [
                    {"type": "databases", "score": 0.700},
                    {"type": "text_mining", "score": 0.750},
                    {"type": "phylogenetic_cooccurrence", "score": 0.500}
                ]
            },
            {
                "partner": "BAX",
                "partner_string_id": "9606.ENSP00000263262",
                "score": 0.800,
                "sources": [
                    {"type": "experiments", "score": 0.650},
                    {"type": "text_mining", "score": 0.750}
                ]
            },
            {
                "partner": "PTEN",
                "partner_string_id": "9606.ENSP00000361021",
                "score": 0.780,
                "sources": [
                    {"type": "text_mining", "score": 0.700},
                    {"type": "coexpression", "score": 0.400}
                ]
            },
            {
                "partner": "RB1",
                "partner_string_id": "9606.ENSP00000267163",
                "score": 0.750,
                "sources": [
                    {"type": "databases", "score": 0.600},
                    {"type": "text_mining", "score": 0.650}
                ]
            }
        ]

        # Filter by confidence threshold and limit
        filtered_interactions = [
            i for i in mock_interactions
            if i["score"] >= confidence_threshold
        ][:max_interactions]

        return ToolResult(
            success=True,
            data={
                "protein_id": protein_id,
                "query_protein": "TP53",
                "protein_info": {
                    "string_id": "9606.ENSP00000269305",
                    "preferred_name": "TP53",
                    "annotation": "cellular tumor antigen p53"
                },
                "species": species,
                "species_name": self._get_species_name(species),
                "network_type": network_type,
                "confidence_threshold": confidence_threshold,
                "interaction_count": len(filtered_interactions),
                "interactions": filtered_interactions
            },
            metadata={"mock": True, "source": "STRING"}
        )
