"""
OrthoDB Tool - Orthologous Genes Across Species

Provides access to OrthoDB database for orthologous groups across 5000+ species,
gene age analysis, and evolutionary conservation.

API Documentation: https://www.orthodb.org/api
"""

import httpx
import re
from typing import Optional, Dict, Any
from .base import BioinformaticsTool, ToolResult, run_async


# OrthoDB defines the same orthologous group at every taxonomic level of the
# tree (e.g. "tumor protein p53" exists as a separate group id at Eukaryota,
# Metazoa, Vertebrata, Tetrapoda, Mammalia, ...). Map the friendly level
# names this tool's schema advertises to OrthoDB's actual `level_name`
# strings so a resolved gene can be pinned to the requested clade.
_ORTHODB_LEVEL_ALIASES = {
    "vertebrates": "Vertebrata",
    "vertebrata": "Vertebrata",
    "metazoa": "Metazoa",
    "animals": "Metazoa",
    "eukaryota": "Eukaryota",
    "eukaryotes": "Eukaryota",
    "mammals": "Mammalia",
    "mammalia": "Mammalia",
    "primates": "Primates",
    "fungi": "Fungi",
    "arthropods": "Arthropoda",
    "arthropoda": "Arthropoda",
    "bacteria": "Bacteria",
    "insects": "Insecta",
    "insecta": "Insecta",
    "plants": "Viridiplantae",
    "viridiplantae": "Viridiplantae",
    "tetrapods": "Tetrapoda",
    "tetrapoda": "Tetrapoda",
}

# OrthoDB orthologous-group public IDs look like "1539584at7742" (NCBI gene
# count "at" NCBI taxid of the clade level).
_OG_ID_PATTERN = re.compile(r"^\d+at\d+$")

# UniProt accession, with optional isoform suffix (e.g. Q14764, Q07817-2, P0DTC2).
_UNIPROT_ACCESSION_PATTERN = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})"
    r"(?:-\d+)?$",
    re.IGNORECASE,
)


class OrthoDBTool(BioinformaticsTool):
    """
    OrthoDB orthologous gene database tool.

    Query ortholog information from OrthoDB:
    - Orthologous groups across 5000+ species
    - One-to-one orthologs
    - Gene age and evolutionary origin
    - Phylogenetic profiles
    - Conservation scores

    OrthoDB is a comprehensive database of orthologous groups across vertebrates,
    arthropods, fungi, plants, and bacteria.
    """

    def __init__(self):
        super().__init__()
        # OrthoDB's REST API is version-prefixed (v11); the unprefixed host
        # root 404s.
        self.base_url = "https://data.orthodb.org/v11"
        self.ensembl_url = "https://rest.ensembl.org"
        self.version = "OrthoDB v11"

    @property
    def schema(self) -> Dict:
        return {
            "name": "query_orthodb_orthologs",
            "description": "Query OrthoDB for orthologous genes across species",
            "input_schema": {
                "type": "object",
                "properties": {
                    "gene_id": {
                        "type": "string",
                        "description": "Gene identifier (UniProt ID, gene name, or OrthoDB ID)"
                    },
                    "species": {
                        "type": "string",
                        "description": "Source species (default: 'Homo sapiens')",
                        "default": "Homo sapiens"
                    },
                    "target_species": {
                        "type": "string",
                        "description": "Target species for orthologs (e.g., 'Mus musculus'). If not specified, returns orthologs across multiple species.",
                        "default": None
                    },
                    "max_orthologs": {
                        "type": "integer",
                        "description": "Maximum number of orthologs to return (default 20)",
                        "default": 20
                    }
                },
                "required": ["gene_id"]
            }
        }

    def real_execute(self, **kwargs) -> ToolResult:
        """Execute real OrthoDB API query."""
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
                "source": "OrthoDB",
                "version": self.version,
                "url": self.base_url
            }
        )

    async def _resolve_gene_description(
        self, client: httpx.AsyncClient, gene_symbol: str, species: str
    ) -> Optional[str]:
        """Look up a gene's official description via Ensembl.

        Reuses the same /lookup/symbol/{species}/{name} pattern used
        elsewhere in this codebase (ensembl_tools.py's EnsemblGeneTool) to
        get an authoritative gene description, which we then use as an
        exact-match anchor against OrthoDB group names. OrthoDB's /search
        is a free-text search over group descriptions, so a bare substring
        query like "TP53" also matches unrelated genes whose description
        merely mentions it (e.g. TRIAP1's "TP53 regulated inhibitor of
        apoptosis 1" ranks ahead of TP53 itself).
        """
        species_path = species.strip().lower().replace(" ", "_")
        try:
            response = await client.get(
                f"{self.ensembl_url}/lookup/symbol/{species_path}/{gene_symbol}",
                headers={"Content-Type": "application/json"},
            )
            if response.status_code != 200:
                return None
            description = response.json().get("description", "")
            # Strip the "[Source:HGNC Symbol;Acc:...]" suffix Ensembl appends.
            return re.sub(r"\s*\[Source:.*\]\s*$", "", description).strip()
        except Exception:
            return None

    async def _resolve_accession_to_symbol(
        self, client: httpx.AsyncClient, accession: str
    ):
        """Map a UniProt accession to (gene_symbol, protein_name).

        Ensembl's /lookup/symbol endpoint only accepts gene SYMBOLS, so an
        accession would 400 and leave this tool with no description to anchor
        on -- which the exact-match guard below would then report as "no candidate
        matches", blaming the candidate list for an input-resolution failure.
        The tool's own parameter is called gene_id, so an accession is a
        reasonable thing for a caller to pass.
        """
        try:
            response = await client.get(
                "https://rest.uniprot.org/uniprotkb/search",
                params={
                    "query": f"accession:{accession.split('-')[0]}",
                    "fields": "gene_primary,protein_name",
                    "format": "tsv",
                    "size": "1",
                },
            )
            if response.status_code != 200:
                return None, None
            lines = [l for l in response.text.splitlines() if l.strip()]
            if len(lines) < 2:
                return None, None
            cols = lines[1].split("\t")
            symbol = (cols[0] or "").strip() or None
            # "Major vault protein (MVP) (Lung resistance-related protein)" ->
            # "Major vault protein": the leading name is what OrthoDB group
            # descriptions actually look like.
            name = re.sub(r"\s*\(.*$", "", (cols[1] if len(cols) > 1 else "")).strip() or None
            return symbol, name
        except Exception:
            return None, None

    async def _resolve_group_id(
        self, client: httpx.AsyncClient, gene_id: str, species: str, level: str
    ):
        """Resolve gene_id to an OrthoDB orthologous-group id.

        Returns (og_id, matched_name, resolved_level, candidate_names).
        og_id is None if resolution failed -- callers must not fall back to
        a guess (e.g. "first search hit") in that case, since the first hit
        is frequently the wrong gene (see docstring above).
        """
        if _OG_ID_PATTERN.match(gene_id.strip()):
            return gene_id.strip(), gene_id.strip(), None, []

        # Build the set of exact-match anchors. The guarantee below is that we
        # only ever accept a candidate whose OrthoDB description EXACTLY equals
        # one of these -- never "the first search hit", which is routinely the
        # wrong gene (see _resolve_gene_description). Accessions and protein names
        # are resolved to anchor strings so they work instead of failing.
        search_term = gene_id.strip()
        anchors, symbol = [], None
        if _UNIPROT_ACCESSION_PATTERN.match(search_term):
            symbol, protein_name = await self._resolve_accession_to_symbol(
                client, search_term
            )
            if symbol:
                search_term = symbol          # search OrthoDB by symbol, not accession
                anchors.append(symbol)
            if protein_name:
                anchors.append(protein_name)

        target_description = await self._resolve_gene_description(
            client, symbol or search_term, species
        )
        if target_description:
            anchors.append(target_description)

        # The literal input is an anchor too: a caller who passes an official
        # protein name ("major vault protein") should match candidate
        # descriptions that equal it exactly.
        anchors.append(gene_id.strip())

        # NOTE: do not pass species= to /search -- empirically it either
        # zeroes out every result ("Homo sapiens") or scrambles relevance
        # ranking toward unrelated generic hits (a raw taxid like "9606").
        # /search returns candidate groups in "bigdata" (id/name/level_name/
        # relevance); the plain "data" list is just bare group id strings.
        search_response = await client.get(
            f"{self.base_url}/search", params={"query": search_term, "limit": 100}
        )
        search_response.raise_for_status()
        candidates = search_response.json().get("bigdata") or []

        if not candidates:
            return None, None, None, []

        anchor_cf = {a.strip().casefold() for a in anchors if a and a.strip()}
        exact_matches = [
            c for c in candidates
            if (c.get("name") or "").strip().casefold() in anchor_cf
        ]

        if not exact_matches:
            return None, None, None, [
                (c.get("name") or "").strip() for c in candidates[:10]
            ]

        target_level_name = _ORTHODB_LEVEL_ALIASES.get(level.strip().lower(), level)
        for c in exact_matches:
            if (c.get("level_name") or "").casefold() == target_level_name.casefold():
                return c["id"], c["name"].strip(), c["level_name"], []

        # Requested level isn't available for this exact-name match -- fall
        # back to the first (highest-relevance) exact match rather than
        # failing outright.
        chosen = exact_matches[0]
        return chosen["id"], chosen["name"].strip(), chosen.get("level_name"), []

    async def _async_query(
        self,
        gene_id: str,
        species: str = "Homo sapiens",
        target_species: Optional[str] = None,
        level: str = "vertebrates",
        max_orthologs: int = 20,
        **kwargs
    ) -> Dict[str, Any]:
        """Query OrthoDB API for ortholog information."""
        # The MCP server wrapper's own `species` parameter defaults to None
        # (not "Homo sapiens"), and passes that None through explicitly --
        # which overrides this method's own default. Normalize defensively
        # so the .strip()/.casefold() calls below don't blow up on None.
        species = species or "Homo sapiens"
        level = level or "vertebrates"

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                og_id, matched_name, resolved_level, candidates = await self._resolve_group_id(
                    client, gene_id, species, level
                )

                if og_id is None:
                    if candidates:
                        return {
                            "error": (
                                f"OrthoDB text search for '{gene_id}' returned "
                                f"{len(candidates)} candidate group(s), but none has a "
                                f"description exactly matching the gene symbol, protein "
                                f"name or official description resolved for '{gene_id}' -- "
                                f"refusing to guess which one is correct. Pass an official "
                                f"gene symbol (e.g. 'MVP'), a UniProt accession, or an "
                                f"OrthoDB group id (e.g. '4582at2759') for an exact "
                                f"resolution. Top candidates: {candidates}"
                            )
                        }
                    return {"error": f"Gene '{gene_id}' not found in OrthoDB"}

                # Fetch the full cross-species membership of this group as
                # TSV (v11/tab). The JSON /orthologs?id=<group> endpoint only
                # returns a sparse, oddly-restricted subset (often a single
                # unrelated species) unless paired with a second species --
                # /tab is the reliable way to list every species carrying
                # this ortholog with a real organism name attached.
                tab_response = await client.get(f"{self.base_url}/tab", params={"id": og_id})
                tab_response.raise_for_status()

                lines = tab_response.text.strip().splitlines()
                if not lines or "organism_name" not in lines[0]:
                    return {"error": f"Unexpected OrthoDB /tab response format for group '{og_id}'"}

                orthologs = []
                source_gene = None
                target_species_cf = target_species.strip().casefold() if target_species else None
                species_cf = species.strip().casefold()

                for line in lines[1:]:
                    parts = line.split("\t")
                    if len(parts) < 7:
                        continue
                    _pub_og_id, _og_name, _level_taxid, organism_taxid, organism_name, pub_gene_id = parts[:6]
                    description = "\t".join(parts[6:])

                    entry = {
                        "species": organism_name,
                        "orthodb_gene_id": organism_taxid,
                        "gene_name": pub_gene_id,
                        "description": description,
                    }

                    if organism_name.strip().casefold() == species_cf:
                        source_gene = entry

                    if target_species_cf is None or target_species_cf in organism_name.strip().casefold():
                        orthologs.append(entry)

                orthologs = orthologs[:max_orthologs]

                return {
                    "query_gene": gene_id,
                    "gene_name": (source_gene or {}).get("gene_name", gene_id),
                    "orthodb_id": og_id,
                    "matched_group_name": matched_name,
                    "resolved_level": resolved_level,
                    "source_species": species,
                    "ortholog_count": len(orthologs),
                    "orthologs": orthologs
                }

        except httpx.HTTPStatusError as e:
            return {"error": f"HTTP error from OrthoDB API: {e.response.status_code}"}
        except httpx.RequestError as e:
            return {"error": f"Network error accessing OrthoDB API: {str(e)}"}
        except Exception as e:
            return {"error": f"Error querying OrthoDB: {str(e)}"}
