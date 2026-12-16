"""
Variant-specific literature search (Europe PMC full text).

General literature tools (search_pubmed, search_pmc) take a free-text query and
search titles/abstracts. That works for genes and topics, but it almost never
finds a single amino-acid substitution: a query like "BTK P189A variant Bruton
tyrosine kinase" returns nothing, because the substitution is usually written in
the Results or a figure legend of the full text, in one of several notations
(P189A, Pro189Ala, p.Pro189Ala, Pro-189-Ala).

This tool searches Europe PMC's full-text index for the gene together with every
common notation of the substitution, then pulls the sentences that actually
mention it -- from the abstract, or from the open full text when Europe PMC has
it. The caller gets verbatim evidence ("the K523R mutant greatly impairs FANCD2
ubiquitination") rather than a list of titles.

Measured 2026-10-06 on the VEP benchmark's 200 UniFun + 200 Clinical variants:
a gene + exact-substitution hit exists for 66% of UniFun and 42% of Clinical
variants, while the agent's own PubMed queries for the same variants mostly
returned zero results.

Reference: Europe PMC REST API, https://europepmc.org/RestfulWebService
"""

import re
import time
import concurrent.futures as cf
from typing import Dict, List, Optional, Tuple

import requests

from .base import BioinformaticsTool, ToolResult


EPMC_BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"

_THREE = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys", "Q": "Gln",
    "E": "Glu", "G": "Gly", "H": "His", "I": "Ile", "L": "Leu", "K": "Lys",
    "M": "Met", "F": "Phe", "P": "Pro", "S": "Ser", "T": "Thr", "W": "Trp",
    "Y": "Tyr", "V": "Val", "*": "Ter",
}
_ONE = {v.upper(): k for k, v in _THREE.items()}
_ONE["STOP"] = "*"
_ONE["X"] = "*"

# R175H, p.R175H, Arg175His, p.Arg175His, Arg-175-His, R175*, Arg175Ter
_VARIANT_RE = re.compile(
    r"^(?:p\.)?\(?([A-Za-z]{3}|[A-Za-z*])-?(\d+)-?([A-Za-z]{3}|[A-Za-z*])\)?$"
)

# Sentence boundary: '.', '!' or '?' followed by whitespace and an uppercase letter,
# digit or opening bracket. Deliberately simple -- scientific text has many internal
# periods ("et al.", "Fig. 2", "p.Arg175His") that a naive split would cut on.
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def parse_protein_change(variant: str) -> Optional[Tuple[str, int, str]]:
    """'R175H' / 'p.Arg175His' / 'Arg-175-His' -> ('R', 175, 'H'). None if unparseable."""
    m = _VARIANT_RE.match(variant.strip())
    if not m:
        return None
    ref, pos, alt = m.group(1), int(m.group(2)), m.group(3)

    def one(aa: str) -> Optional[str]:
        if len(aa) == 1:
            return aa.upper() if aa.upper() in _THREE or aa == "*" else None
        return _ONE.get(aa.upper())

    r, a = one(ref), one(alt)
    if not r or not a:
        return None
    return r, pos, a


def notation_variants(ref: str, pos: int, alt: str) -> List[str]:
    """Every common way a paper writes the substitution."""
    r3, a3 = _THREE[ref], _THREE[alt]
    forms = [
        f"{ref}{pos}{alt}", f"p.{ref}{pos}{alt}",
        f"{r3}{pos}{a3}", f"p.{r3}{pos}{a3}",
        f"{r3}-{pos}-{a3}", f"{r3}{pos}->{a3}",
    ]
    if alt == "*":
        forms += [f"{ref}{pos}X", f"{r3}{pos}X", f"{r3}{pos}Stop"]
    seen, out = set(), []
    for f in forms:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def _mention_regex(forms: List[str]) -> re.Pattern:
    # Word-boundary-ish match: the form must not be glued to other alphanumerics,
    # so "K523R" does not match inside "AK523RQ" or "K523R1".
    alts = "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9])(?:{alts})(?![A-Za-z0-9])")


def _clean(text: str) -> str:
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", text or "")).strip()


def extract_snippets(text: str, pattern: re.Pattern, max_snippets: int,
                     max_chars: int = 420) -> List[str]:
    """Sentences mentioning the substitution, trimmed to max_chars around the hit."""
    out: List[str] = []
    seen = set()
    for sent in _SENT_SPLIT_RE.split(text):
        m = pattern.search(sent)
        if not m:
            continue
        s = sent.strip()
        if len(s) > max_chars:
            start = max(0, m.start() - max_chars // 2)
            s = ("..." if start else "") + s[start:start + max_chars] + "..."
        key = s[:120]
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= max_snippets:
            break
    return out


class VariantLiteratureTool(BioinformaticsTool):
    """Find papers that mention one specific amino-acid substitution, with the sentences."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.timeout = kwargs.get("timeout", 30.0)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Sequora/3.1 (variant literature search)"})

    @property
    def schema(self) -> Dict:
        return {
            "name": "search_variant_literature",
            "description": (
                "Find publications that mention a specific amino-acid substitution in a gene "
                "(e.g. FANCI K523R), searching Europe PMC full text with every common notation "
                "(K523R, Lys523Arg, p.Lys523Arg, Lys-523-Arg). Returns, per paper, the verbatim "
                "sentences that mention the substitution -- typically the experimental result "
                "(e.g. 'abolishes ubiquitination', 'had no effect on binding')."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "gene": {"type": "string", "description": "Gene symbol, e.g. 'FANCI'"},
                    "variant": {
                        "type": "string",
                        "description": "Protein change, e.g. 'K523R', 'p.Lys523Arg' or 'Lys523Arg'",
                    },
                    "max_papers": {"type": "integer", "default": 6},
                    "max_date": {
                        "type": "string",
                        "description": "Optional publication-date ceiling, 'YYYY-MM-DD'",
                    },
                },
                "required": ["gene", "variant"],
            },
        }

    # ------------------------------------------------------------------ HTTP
    def _get(self, url: str, params: Optional[Dict] = None) -> Optional[requests.Response]:
        """GET with retry on timeouts and 429/5xx. Returns None on a permanent failure."""
        for attempt in range(3):
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                return r
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
        return None

    def _search(self, query: str, page_size: int) -> Tuple[int, List[Dict]]:
        r = self._get(f"{EPMC_BASE}/search", params={
            "query": query, "format": "json", "resultType": "core", "pageSize": page_size,
        })
        if r is None or not r.ok:
            raise RuntimeError(
                f"Europe PMC search failed ({'no response' if r is None else r.status_code})"
            )
        data = r.json()
        return int(data.get("hitCount", 0)), data.get("resultList", {}).get("result", [])

    def _full_text(self, pmcid: str) -> Optional[str]:
        r = self._get(f"{EPMC_BASE}/{pmcid}/fullTextXML")
        if r is None or not r.ok or not r.text.strip().startswith("<"):
            return None
        # Drop the reference list: citations repeat variant names out of context.
        xml = re.sub(r"<ref-list.*?</ref-list>", " ", r.text, flags=re.S)
        return _clean(xml)

    # --------------------------------------------------------------- execute
    def real_execute(
        self,
        gene: str,
        variant: str,
        max_papers: int = 6,
        max_date: Optional[str] = None,
        **kwargs,
    ) -> ToolResult:
        gene = (gene or "").strip()
        parsed = parse_protein_change(variant or "")
        if not gene or parsed is None:
            return ToolResult(
                success=False, data=None,
                error=(f"Could not parse gene/variant ({gene!r}, {variant!r}). Give a gene "
                       "symbol and a protein change such as 'R175H' or 'p.Arg175His'."),
            )
        ref, pos, alt = parsed
        max_papers = max(1, min(int(max_papers or 6), 15))
        forms = notation_variants(ref, pos, alt)
        pattern = _mention_regex(forms)

        query = f'"{gene}" AND (' + " OR ".join(f'"{f}"' for f in forms) + ")"
        if max_date:
            ceiling = max_date.replace("/", "-")
            query += f" AND FIRST_PDATE:[1800-01-01 TO {ceiling}]"

        try:
            hit_count, results = self._search(query, page_size=max(10, 2 * max_papers))
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))

        def evidence_for(rec: Dict) -> Dict:
            abstract = _clean(rec.get("abstractText", ""))
            snippets = extract_snippets(abstract, pattern, 2)
            where = "abstract" if snippets else None
            pmcid = rec.get("pmcid")
            if len(snippets) < 2 and pmcid and rec.get("inEPMC") == "Y":
                body = self._full_text(pmcid)
                if body:
                    more = extract_snippets(body, pattern, 3 - len(snippets))
                    for s in more:
                        if s not in snippets:
                            snippets.append(s)
                    if more:
                        where = "abstract+full_text" if where else "full_text"
            return {
                "pmid": rec.get("pmid"),
                "pmcid": pmcid,
                "title": rec.get("title", "")[:250],
                "year": rec.get("pubYear"),
                "journal": (rec.get("journalInfo") or {}).get("journal", {}).get("title"),
                "mention_found_in": where or "not_in_accessible_text",
                "snippets": snippets[:3],
            }

        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            papers = list(pool.map(evidence_for, results))

        with_mentions = [p for p in papers if p["snippets"]]
        without = [p for p in papers if not p["snippets"]]
        # Papers with readable mentions first; keep a few title-only hits for completeness.
        selected = with_mentions[:max_papers] + without[:max(0, min(3, max_papers - len(with_mentions)))]
        for p in selected:
            if not p["snippets"]:
                p.pop("snippets")

        return ToolResult(
            success=True,
            data={
                "gene": gene,
                "variant": f"{ref}{pos}{alt}",
                "notations_searched": forms,
                "total_hits": hit_count,
                "papers_with_mentions": len(with_mentions),
                "papers": selected,
                "note": (
                    "Snippets are verbatim sentences mentioning the substitution. Check the "
                    "context: residue numbers can refer to another species, isoform or protein "
                    "named in the same paper."
                ),
            },
            metadata={"source": "Europe PMC", "query": query},
        )
