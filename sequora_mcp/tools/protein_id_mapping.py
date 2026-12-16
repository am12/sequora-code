"""
Protein identifier helpers shared by the variant tools.

Ensembl's VEP HGVS endpoint accepts some UniProt accessions (Q06187:p.P189A works)
and rejects others with a 400 ("Could not get a Transcript object"), and agents
calling it without a transcript ID tend to guess RefSeq transcripts and cDNA
coordinates. These helpers map a UniProt accession or gene symbol to the Ensembl
protein IDs of the canonical UniProt isoform, so a failed UniProt-based query can
be retried with an ID Ensembl always resolves.
"""

import re
import time
from functools import lru_cache
from typing import List, Optional

import requests

#: UniProt accession format (https://www.uniprot.org/help/accession_numbers)
UNIPROT_ACC_RE = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$"
)
ENSP_RE = re.compile(r"^ENSP\d{11}(?:\.\d+)?$")
GENE_SYMBOL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9\-\.]{0,19}$")


def _get_json(url: str, params: Optional[dict] = None, timeout: float = 20.0):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=timeout,
                             headers={"Accept": "application/json"})
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            return r.json() if r.ok else None
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError, ValueError):
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return None


def is_uniprot_accession(value: str) -> bool:
    return bool(UNIPROT_ACC_RE.match((value or "").strip().split("-")[0]))


@lru_cache(maxsize=512)
def gene_to_uniprot(gene: str, taxon: int = 9606) -> Optional[str]:
    """Reviewed (Swiss-Prot) accession for a gene symbol, or None."""
    data = _get_json(
        "https://rest.uniprot.org/uniprotkb/search",
        params={
            "query": f"gene_exact:{gene} AND organism_id:{taxon} AND reviewed:true",
            "fields": "accession", "format": "json", "size": 1,
        },
    )
    results = (data or {}).get("results") or []
    return results[0].get("primaryAccession") if results else None


@lru_cache(maxsize=512)
def uniprot_to_ensembl_proteins(accession: str) -> List[str]:
    """Ensembl protein IDs (unversioned) for the canonical isoform of a UniProt entry."""
    acc = accession.strip().split("-")[0]
    entry = _get_json(f"https://rest.uniprot.org/uniprotkb/{acc}.json")
    if not isinstance(entry, dict):
        return []
    canonical = f"{acc}-1"
    for comment in entry.get("comments", []):
        if comment.get("commentType") == "ALTERNATIVE PRODUCTS":
            for iso in comment.get("isoforms", []):
                if iso.get("isoformSequenceStatus") == "Displayed" and iso.get("isoformIds"):
                    canonical = iso["isoformIds"][0]
    out: List[str] = []
    for xref in entry.get("uniProtKBCrossReferences", []):
        if xref.get("database") != "Ensembl":
            continue
        iso = xref.get("isoformId")
        if iso and iso != canonical:
            continue
        for prop in xref.get("properties", []):
            if prop.get("key") == "ProteinId":
                ensp = prop["value"].split(".")[0]
                if ensp not in out:
                    out.append(ensp)
    return out
