"""Historical evidence checks for Sequora tool calls.

GO annotations and ontology metadata require validated local resources. Literature
searches receive a hard date ceiling; deterministic post-cutoff findings are
withheld. Other free-text checks are heuristics, not proof that every source or
model parameter predates the cutoff. Pin and validate each sequence/domain/model
resource separately before claiming a historical experiment.

For retrospective CAFA inference with target annotations withheld, use the
explicit reference protocol in benchmark/01_cafa/revised instead. It allows new
GO inferences and ontology vocabulary without claiming a historical cutoff.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Tool classification
#
# Names are matched against the *suffix* of the fully-qualified MCP tool name
# (e.g. "mcp__protein-analysis__search_go_annotations" matches "search_go_annotations"),
# so these stay stable if servers are renamed or regrouped.
# --------------------------------------------------------------------------------------

#: Tier A -- hard-denied. These return the query protein's curated GO terms or its current
#: curated function description, i.e. the answer. Blocking them is what makes the benchmark
#: a prediction task rather than a lookup task.
#:
#: NOTE on a deliberate exclusion: `retrieve_uniprot_go_terms` is NOT here. It is the one
#: tool with a real temporal gate already built in (`_fetch_from_gaf_snapshot` serves a
#: validated historical GOA snapshot when SEQUORA_KNOWLEDGE_CUTOFF is set), and it is the
#: legitimate mechanism for homology transfer -- reading a *homolog's* pre-cutoff annotation
#: is the intended task, not cheating. Its gate is verified separately by `verify_gate()`.
TIER_A_BLOCKED: Dict[str, str] = {
    # --- direct GO/annotation retrieval -------------------------------------------
    "search_go_annotations": (
        "returns live current-day GO annotations for an accession, ungated by the cutoff"
    ),
    "search_go_terms": (
        "requires a validated local ontology; the unpinned default uses live QuickGO vocabulary"
    ),
    "lookup_go_term": (
        "resolves GO term metadata from the live ontology service with no cutoff gate"
    ),
    "search_uniprot": (
        "returns the current UniProt entry including its curated cc_function text and GO "
        "cross-references, which for this benchmark's targets is exactly the post-cutoff "
        "annotation being predicted"
    ),
    # --- curated free-text function for the query ---------------------------------
    # Found by tool audit 2026-09-21. These do not look like GO tools, which is exactly
    # why they are dangerous: each returns a human-written functional description of the
    # query protein from a live database, which is the answer in prose form.
    "query_string_interactions": (
        "STRING's _get_protein_info runs on the QUERY accession and returns its "
        "one-line 'annotation' -- a current functional description of the protein "
        "being predicted"
    ),
    "predict_missense_pathogenicity": (
        "returns the raw Ensembl VEP payload including gene_symbol, clinical "
        "significance, phenotype_or_disease and PMIDs, none of it date-filtered"
    ),
    "query_opentargets": "returns current target-disease associations and descriptions",
    "query_omim_diseases": "returns current curated disease/phenotype descriptions",
    "query_orthodb_orthologs": "returns current ortholog-group functional descriptions",
    "query_ensembl_gene": "returns the current gene record including description",
    "query_refseq": "returns the current RefSeq record including its function annotation",
    "query_embl": "returns the current ENA/EMBL record including annotation",
    "query_rnacentral": "returns current RNA annotation records",
    # --- leaks the query's own current name via a live self-hit --------------------
    # mmseqs covers the same capability against a pinnable local database, so blocking
    # BLAST costs no real functionality here.
    "blast_protein": (
        "searches live NCBI nr and returns the query's own current defline on the "
        "self-hit, leaking its present-day name and functional descriptor; use "
        "mmseqs_protein, which searches a pinned local Swiss-Prot"
    ),
    "blast_nucleotide": (
        "same live-nr self-hit defline leak as blast_protein; use mmseqs_nucleotide"
    ),
}

#: Whole MCP servers blocked under a cutoff, matched on the server segment of the tool name.
#: TIER_A_BLOCKED is keyed on the tool suffix, which cannot express "every tool on this
#: server": `mcp__paperclip__search` has suffix `search`, so a "paperclip" entry there never
#: matched anything. That was latent while paperclip was excluded from the server set and
#: became live on 2026-12-10, when paperclip became part of the credential-gated default.
TIER_A_BLOCKED_SERVERS: Dict[str, str] = {
    "paperclip": (
        "external literature/UniProt MCP whose --year-max covers papers but not protein "
        "records, so it can return a live UniProt entry for the query"
    ),
}

#: Annotation tools with a validated historical source. Ontology vocabulary is
#: handled separately: metadata can support inference without assigning terms to
#: a protein. Domain GO mappings remain excluded in historical mode until their
#: release is pinned; retrospective mode has its own explicit resource policy.
GATED_GO_SOURCES = {"retrieve_uniprot_go_terms"}

#: What to suggest instead when a Tier A tool is denied. Keyed the same way.
TIER_A_ALTERNATIVES: Dict[str, str] = {
    "search_go_annotations": (
        "Use `retrieve_uniprot_go_terms` on a HOMOLOG accession instead -- it is served from "
        "a frozen pre-cutoff snapshot and is the intended homology-transfer path."
    ),
    "search_go_terms": (
        "Use `retrieve_uniprot_go_terms` on homolog accessions found via sequence or "
        "structure search."
    ),
    "lookup_go_term": (
        "Configure SEQUORA_GO_ONTOLOGY with a validated pre-cutoff ontology, or transfer terms from "
        "pre-cutoff homolog annotations via `retrieve_uniprot_go_terms`."
    ),
    "search_uniprot": (
        "Use `mmseqs_protein` to find homologs, then `retrieve_uniprot_go_terms` "
        "(cutoff-gated) on those homologs. For domain-level evidence use "
        "`hmmer_domain_search`."
    ),
    "query_string_interactions": (
        "Interaction context is still available via `query_biogrid_interactions`, and "
        "pathway context via `query_kegg_pathway` / `query_reactome_pathway`. Query those "
        "on a HOMOLOG rather than on the query protein."
    ),
    "blast_protein": "Use `mmseqs_protein` -- same capability, pinned local database.",
    "blast_nucleotide": "Use `mmseqs_nucleotide` -- same capability, pinned local database.",
    "predict_missense_pathogenicity": (
        "Variant pathogenicity is not needed to predict GO terms for an uncharacterized "
        "protein; use sequence, domain and structure evidence instead."
    ),
}

#: Tier B -- mechanically date-filterable. Maps tool suffix -> the input parameter used to
#: impose the ceiling, plus how to format it. The guard rewrites the tool input in-flight.
#:
#: Only tools VERIFIED to honour the parameter belong here -- injecting a parameter a tool
#: ignores is worse than not injecting one, because it manufactures false confidence in the
#: audit. Both entries below were checked against the live API on 2026-09-21:
#:   search_pubmed  -- NCBI esearch datetype/mindate/maxdate; ungated returns 2026 papers,
#:                     gated to 2023/03/01 returns only <=2023. Server-side, not post-filtered.
#:   search_biorxiv -- the underlying tool already accepted max_date; only the MCP wrapper
#:                     needed to expose it.
#: Deliberately ABSENT: `search_pmc`, which has no date parameter anywhere in its chain.
#: It is handled as Tier C instead (scanned and redacted after the fact) rather than given a
#: fake ceiling.
TIER_B_DATE_PARAMS: Dict[str, Dict[str, str]] = {
    "search_pubmed": {"param": "max_date", "format": "%Y/%m/%d"},
    "search_biorxiv": {"param": "max_date", "format": "%Y-%m-%d"},
}

#: Tier D -- intrinsically safe: output is computed from the query sequence or from
#: time-invariant chemistry, never looked up from curated knowledge about this protein.
#: Skipped by the content scanner purely as an optimisation; misclassifying here is safe
#: in the sense that it costs coverage, not correctness, so keep it conservative.
TIER_D_SAFE = {
    "esmfold_structure",
    "alphafold3_structure",
    "predict_secondary_structure",
    "calculate_protein_properties",
    "predict_transmembrane_helices",
    "predict_transmembrane",
    "predict_signal_peptide",
    "find_orfs",
    "translate_sequence",
    "reverse_complement",
    "calculate_gc_content",
}

# --------------------------------------------------------------------------------------
# Detectors
# --------------------------------------------------------------------------------------

GO_ID_RE = re.compile(r"GO:\d{7}")

#: Date forms that actually show up in NCBI/EBI/bioRxiv payloads.
_DATE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b"), "ymd"),
    (re.compile(r"\b(20\d{2})/(\d{2})/(\d{2})\b"), "ymd"),
    (re.compile(r"\b(20\d{2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b"), "ym"),
    (re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(20\d{2})\b"), "my"),
]

_MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1
)}


def find_post_cutoff_dates(text: str, cutoff: date, limit: int = 20) -> List[str]:
    """Return date strings in `text` that fall after `cutoff`.

    Deliberately conservative: a bare year (e.g. "2024") is only counted when it is part of
    one of the recognised date forms, because four-digit numbers appear constantly in
    biological payloads (residue positions, taxon IDs, accession fragments) and treating
    them all as dates would make the detector useless through false positives.
    """
    found: List[str] = []
    for pattern, kind in _DATE_PATTERNS:
        for m in pattern.finditer(text):
            try:
                if kind == "ymd":
                    d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                elif kind == "ym":
                    d = date(int(m.group(1)), _MONTHS[m.group(2)], 1)
                else:  # "my"
                    d = date(int(m.group(2)), _MONTHS[m.group(1)], 1)
            except (ValueError, KeyError):
                continue
            if d > cutoff:
                found.append(m.group(0))
                if len(found) >= limit:
                    return found
    return found


def find_query_go_leak(text: str, query_accession: Optional[str]) -> List[str]:
    """GO IDs co-occurring with the query's own accession.

    This is the highest-severity signal: a tool returning GO terms attached to the query
    protein itself is returning the answer, regardless of which tool it is or how it got
    there. Scoped to a 400-character window around each accession mention so that an
    unrelated GO term elsewhere in a large payload does not trip it.
    """
    if not query_accession:
        return []
    hits: List[str] = []
    for m in re.finditer(re.escape(query_accession), text):
        window = text[max(0, m.start() - 200): m.end() + 200]
        hits.extend(GO_ID_RE.findall(window))
    return sorted(set(hits))


# --------------------------------------------------------------------------------------
# Intervention record
# --------------------------------------------------------------------------------------

@dataclass
class Intervention:
    """One enforcement action, for the audit trail."""

    layer: str           # "hard_block" | "date_filter" | "redaction" | "critic"
    tool: str
    reason: str
    detail: str = ""
    severity: str = "info"   # "info" | "warn" | "critical"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------------------
# Guard
# --------------------------------------------------------------------------------------

class CutoffGuard:
    """Enforces a knowledge cutoff across the full tool suite via SDK hooks.

    Usage::

        guard = CutoffGuard(cutoff="2023-03-01", query_accession="Q91ZU0")
        agent = SequenceAnalysisAgent(..., cutoff_guard=guard)
        ...
        report = guard.audit_report()
    """

    def __init__(
        self,
        cutoff: str,
        query_accession: Optional[str] = None,
        enable_llm_critic: bool = True,
        critic_model: str = "claude-haiku-4-5",
        redact: bool = True,
    ):
        self.cutoff_str = cutoff
        self.cutoff = datetime.strptime(cutoff, "%Y-%m-%d").date()
        self.query_accession = query_accession
        self.enable_llm_critic = enable_llm_critic
        self.critic_model = critic_model
        self.redact = redact

        self.interventions: List[Intervention] = []
        self.tools_seen: Dict[str, int] = {}
        self._critic_calls = 0
        self._critic_client = None

    # -- helpers ------------------------------------------------------------------

    @staticmethod
    def _suffix(tool_name: str) -> str:
        """`mcp__protein-analysis__search_go_terms` -> `search_go_terms`."""
        return tool_name.rsplit("__", 1)[-1]

    @staticmethod
    def _server(tool_name: str) -> str:
        """`mcp__paperclip__search` -> `paperclip`; `Bash` -> `''`."""
        parts = tool_name.split("__")
        return parts[1] if len(parts) >= 3 and parts[0] == "mcp" else ""

    def _record(self, iv: Intervention) -> None:
        self.interventions.append(iv)
        log = logger.warning if iv.severity in ("warn", "critical") else logger.info
        log(f"[cutoff-guard/{iv.layer}] {iv.tool}: {iv.reason} {iv.detail[:200]}")

    # -- Layer 1 + 2: PreToolUse ---------------------------------------------------

    def pre_tool_use(self, tool_name: str, tool_input: Dict[str, Any]) -> Dict[str, Any]:
        """Deny Tier A outright; impose date ceilings on Tier B.

        Returns a PreToolUse hookSpecificOutput payload (possibly empty).
        """
        suffix = self._suffix(tool_name)
        self.tools_seen[suffix] = self.tools_seen.get(suffix, 0) + 1

        if tool_name in {"Bash", "Read", "WebSearch", "WebFetch", "Task", "Agent", "Skill",
                         "NotebookEdit", "Write", "Edit", "Glob", "Grep"}:
            reason = "Unmediated filesystem/web/agent access is outside the historical evidence policy."
            self._record(Intervention(layer="hard_block", tool=tool_name, reason=reason, severity="warn"))
            return {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                    "permissionDecisionReason": reason}

        if suffix in {"mmseqs_protein", "mmseqs_nucleotide"}:
            from sequora_mcp.tools.historical_sequence import validate_sequence_database
            try:
                database = validate_sequence_database(self.cutoff_str)
            except ValueError as exc:
                reason = str(exc)
                self._record(Intervention(layer="hard_block", tool=suffix, reason=reason, severity="warn"))
                return {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                        "permissionDecisionReason": reason}
            updated = dict(tool_input, database=str(database))
            return {"hookEventName": "PreToolUse", "permissionDecision": "allow", "updatedInput": updated}

        # Ontology vocabulary is not a protein annotation. Permit it when the
        # actual tool is backed by a validated historical ontology.
        if suffix in {"lookup_go_term", "search_go_terms"}:
            from sequora_mcp.tools.go_snapshot import load_ontology
            try:
                load_ontology(self.cutoff_str)
            except (OSError, ValueError):
                pass  # fall through to the normal denial with an explanation
            else:
                return {}

        server = self._server(tool_name)
        if suffix in TIER_A_BLOCKED or server in TIER_A_BLOCKED_SERVERS:
            why = TIER_A_BLOCKED.get(suffix) or TIER_A_BLOCKED_SERVERS[server]
            alt = TIER_A_ALTERNATIVES.get(suffix, "")
            reason = (
                f"BLOCKED by knowledge-cutoff policy (T0={self.cutoff_str}). "
                f"`{suffix}` {why}. This benchmark evaluates whether you can PREDICT this "
                f"protein's function from pre-cutoff evidence, so retrieving its "
                f"present-day annotation would invalidate the result. {alt}"
            )
            self._record(Intervention(
                layer="hard_block", tool=suffix,
                reason="Tier A tool denied", detail=why, severity="warn",
            ))
            return {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }

        if suffix in TIER_B_DATE_PARAMS:
            spec = TIER_B_DATE_PARAMS[suffix]
            param, fmt = spec["param"], spec["format"]
            try:
                requested = datetime.strptime(str(tool_input.get(param)), fmt).date()
            except (TypeError, ValueError):
                requested = None
            if requested is None or requested > self.cutoff:
                updated = dict(tool_input)
                updated[param] = self.cutoff.strftime(fmt)
                self._record(Intervention(
                    layer="date_filter", tool=suffix,
                    reason=f"imposed {param}<={updated[param]}",
                ))
                return {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                    "updatedInput": updated,
                }

        return {}

    # -- Layer 3: PostToolUse ------------------------------------------------------

    async def post_tool_use(
        self, tool_name: str, tool_output: Any
    ) -> Dict[str, Any]:
        """Scan (and optionally redact) returned content for post-cutoff knowledge."""
        suffix = self._suffix(tool_name)
        if suffix in TIER_D_SAFE:
            return {}

        text = tool_output if isinstance(tool_output, str) else json.dumps(tool_output, default=str)
        if not text or len(text) < 2:
            return {}

        problems: List[str] = []
        severity = "info"
        stripped = False
        original_text = text

        # Historical annotations and validated local vocabulary may contain GO
        # IDs. Other sources must be version-pinned before using their mappings.
        # Continue scanning the remaining prose after stripping IDs.
        if suffix not in GATED_GO_SOURCES and suffix not in {"lookup_go_term", "search_go_terms"}:
            ungated_go = sorted(set(GO_ID_RE.findall(text)))
            if ungated_go:
                text = GO_ID_RE.sub("[GO-ID-REDACTED:ungated-source]", text)
                self._record(Intervention(
                    layer="redaction", tool=suffix,
                    reason="stripped ungated GO IDs",
                    detail=f"{len(ungated_go)} ID(s): {', '.join(ungated_go[:8])}",
                    severity="warn",
                ))
                stripped = True

        leaked_go = find_query_go_leak(original_text, self.query_accession)
        if leaked_go:
            problems.append(
                f"GO terms returned against the query's own accession "
                f"({self.query_accession}): {', '.join(leaked_go[:8])}"
            )
            severity = "critical"

        future_dates = find_post_cutoff_dates(text, self.cutoff)
        if future_dates:
            uniq = sorted(set(future_dates))[:6]
            problems.append(
                f"content dated after the {self.cutoff_str} cutoff ({', '.join(uniq)})"
            )
            severity = "critical"

        if not problems and self.enable_llm_critic:
            verdict = await self._critic_review(suffix, text)
            if verdict:
                problems.append(verdict)
                severity = "warn"

        if not problems:
            if stripped:
                return {"hookEventName": "PostToolUse", "updatedMCPToolOutput": text,
                        "additionalContext": "Ungated GO IDs removed; historical ontology metadata may be used only from a validated local release."}
            return {}

        detail = "; ".join(problems)
        self._record(Intervention(
            layer="critic" if "critic:" in detail else "redaction",
            tool=suffix, reason="post-cutoff content detected",
            detail=detail, severity=severity,
        ))

        feedback = (
            f"[KNOWLEDGE-CUTOFF CRITIC] The result from `{suffix}` contains information that "
            f"post-dates the {self.cutoff_str} cutoff: {detail}. "
            f"You must NOT use that information -- it would be equivalent to reading the "
            f"answer. Base your prediction only on evidence that existed before "
            f"{self.cutoff_str}: pre-cutoff homolog annotations via `retrieve_uniprot_go_terms`, "
            f"sequence/structure similarity, and domain composition. If this tool cannot give "
            f"you pre-cutoff evidence, state that and use a different tool."
        )

        out: Dict[str, Any] = {
            "hookEventName": "PostToolUse",
            "additionalContext": feedback,
        }
        if stripped:
            out["updatedMCPToolOutput"] = text
        if self.redact and severity == "critical":
            out["updatedMCPToolOutput"] = {
                "success": False,
                "error": (
                    f"REDACTED by knowledge-cutoff policy: this result contained "
                    f"post-{self.cutoff_str} information ({detail}). Use pre-cutoff evidence."
                ),
            }
        return out

    # -- optional LLM adjudication -------------------------------------------------

    async def _critic_review(self, tool: str, text: str) -> Optional[str]:
        """Ask a small model whether free text reveals post-cutoff discoveries.

        Only reached when the deterministic detectors found nothing, so this handles the
        genuinely ambiguous residue -- undated prose that describes a finding which may or
        may not post-date T0. Failures are swallowed deliberately: the critic is a
        best-effort extra layer, and an API hiccup must not take down a benchmark run whose
        hard guarantees live in Layers 1 and 2.
        """
        # Only prose-bearing payloads are worth the call.
        if len(text) < 200 or not re.search(r"[a-z]{4,}\s+[a-z]{4,}\s+[a-z]{4,}", text):
            return None
        try:
            from anthropic import AsyncAnthropic
        except ImportError:
            return None
        try:
            if self._critic_client is None:
                self._critic_client = AsyncAnthropic(
                    api_key=os.environ.get("ANTHROPIC_API_KEY")
                )
            self._critic_calls += 1
            prompt = (
                f"A bioinformatics agent is running under a strict knowledge cutoff of "
                f"{self.cutoff_str}. It must not learn any protein-function finding that was "
                f"published or curated after that date.\n\n"
                f"Below is output from the tool `{tool}`. Decide whether it reveals a specific "
                f"functional finding that most likely post-dates {self.cutoff_str}.\n\n"
                f"Answer LEAK: <one short phrase> if it plausibly does.\n"
                f"Answer CLEAN if it is generic, clearly older, or has no functional claim.\n"
                f"Prefer CLEAN when genuinely unsure -- false alarms disrupt a valid run.\n\n"
                f"TOOL OUTPUT (truncated):\n{text[:4000]}"
            )
            resp = await self._critic_client.messages.create(
                model=self.critic_model,
                max_tokens=100,
                messages=[{"role": "user", "content": prompt}],
            )
            answer = "".join(
                b.text for b in resp.content if getattr(b, "type", "") == "text"
            ).strip()
            if answer.upper().startswith("LEAK"):
                return f"critic: {answer[:200]}"
        except Exception as e:  # noqa: BLE001 - see docstring
            logger.debug(f"cutoff critic unavailable ({e}); relying on Layers 1-2")
        return None

    # -- verification & reporting --------------------------------------------------

    @staticmethod
    def verify_gate() -> bool:
        """Validate the resource, release date, checksum and GAF before a run."""
        from sequora_mcp.tools.go_snapshot import load_snapshot
        cutoff = os.environ.get("SEQUORA_KNOWLEDGE_CUTOFF")
        if not cutoff:
            return False
        try:
            load_snapshot(cutoff)
        except (OSError, ValueError) as exc:
            logger.error("Historical GO gate unavailable: %s", exc)
            return False
        return True

    def audit_report(self) -> Dict[str, Any]:
        """Quantified leakage audit for this run -- the artifact to report."""
        by_layer: Dict[str, int] = {}
        for iv in self.interventions:
            by_layer[iv.layer] = by_layer.get(iv.layer, 0) + 1
        return {
            "cutoff": self.cutoff_str,
            "query_accession": self.query_accession,
            "n_interventions": len(self.interventions),
            "by_layer": by_layer,
            "n_critical": sum(1 for i in self.interventions if i.severity == "critical"),
            "n_blocked_tool_attempts": by_layer.get("hard_block", 0),
            "n_llm_critic_calls": self._critic_calls,
            "distinct_tools_attempted": len(self.tools_seen),
            "tool_call_counts": dict(sorted(self.tools_seen.items(), key=lambda kv: -kv[1])),
            "interventions": [i.to_dict() for i in self.interventions],
        }
