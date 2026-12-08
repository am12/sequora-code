"""General-purpose claim confidence calibration (artifact schema 3).

One monotone logistic map serves every claim. It is keyed on what the agent emits
at runtime: claim kind, evidence classes gathered in the run, actor model and review
mode. It is never keyed on benchmark task family, which is unknown for a new task.

    logit q = intercept + sum(offsets[f] * x[f])
              + slope * exp(sum(slope_terms[g])) * logit(p)

Group terms (kind, model, review) default to zero, so an unseen claim kind, model or
review mode uses the shared map. Fitting lives in benchmark/12_calibration; this module
has no numerical dependencies and makes no model calls.
"""
from dataclasses import asdict, dataclass, field
import math
import re

SCHEMA_VERSION = 3
CONFIDENCE_FLOOR = 1e-3  # logit(p) is clipped to [logit(0.001), logit(0.999)]

# Every registered Sequora tool, plus legacy names seen in historical runs, maps to
# one evidence class. Built-in agent tools and output utilities are not evidence.
EVIDENCE_CLASSES = {
    "exact_computation": (
        "translate_dna_to_protein", "calculate_protein_properties"),
    "database_lookup": (
        "search_uniprot", "retrieve_uniprot_go_terms", "search_go_annotations", "lookup_gene",
        "query_ensembl_gene", "query_refseq", "query_embl", "fetch_genomic_sequence", "lookup_snp",
        "query_clinvar", "query_omim_diseases", "query_trrust", "query_ensembl_regulatory",
        "query_gtex_expression", "query_rnacentral", "lookup_go_term", "search_go_terms",
        "query_pdb_structures"),
    "homology": (
        "search_homologs", "mmseqs_protein", "mmseqs_nucleotide", "blast_protein",
        "blast_nucleotide", "trembl_uniref_search", "identify_species", "blast_species_id",
        "identify_species_local", "align_to_genome", "align_to_human_genome",
        "esm_atlas_similarity_search", "foldseek_structure_search", "query_orthodb_orthologs"),
    "domain_signature": (
        "search_interpro_domains", "hmmer_domain_search", "scan_motifs", "scan_jaspar"),
    "predictor": (
        "predict_missense_pathogenicity", "annotate_variant_vep", "predict_splice_effects",
        "predict_genomic_tracks", "predict_signal_peptide", "predict_transmembrane",
        "esm_sae_features", "esm_sae_feature_detail", "prodigal_gene_prediction",
        "td2_gene_prediction", "augustus_gene_prediction", "trnascan_se", "barrnap_rrna",
        "busco_analysis"),
    "structure": (
        "esmfold_structure", "alphafold_structure", "openfold_structure", "get_residue_context"),
    "literature_web": (
        "search_pubmed", "search_pmc", "search_variant_literature", "search_biorxiv",
        "paperclip", "WebSearch", "WebFetch"),
    "network_pathway": (
        "query_string_interactions", "query_biogrid_interactions", "gene_set_enrichment",
        "query_kegg_pathway", "query_reactome_pathway", "query_opentargets"),
}
NOT_EVIDENCE = frozenset((
    "ToolSearch", "Read", "Write", "Edit", "Bash", "Grep", "Glob", "Agent", "Skill",
    "TodoWrite", "ScheduleWakeup", "WaitForMcpServers", "ListMcpResourcesTool",
    "ReadMcpResourceTool", "NotebookEdit", "manipulate_gff", "lifton_liftover",
    "validate_gene_models", "create_expression_heatmap", "create_sequence_logo",
    "create_go_enrichment_plot", "create_phylogenetic_tree", "create_plot", "generate_report"))
TOOL_CLASS = {tool: cls for cls, tools in EVIDENCE_CLASSES.items() for tool in tools}
CLASS_NAMES = tuple(EVIDENCE_CLASSES) + ("other",)
GO_KIND = {"molecular_function": "function", "biological_process": "process",
           "cellular_component": "localization"}
NO_GO_OVERRIDE = frozenset(("pathogenicity", "variant"))


def tool_name(call):
    """Bare tool name from a ToolCall, its dict form or a raw name string."""
    if isinstance(call, str):
        name = call
    elif isinstance(call, dict):
        name = call.get("tool") or call.get("tool_name") or call.get("name") or ""
    else:
        name = getattr(call, "tool_name", "") or ""
    return str(name).rsplit("__", 1)[-1]


def tool_class(name):
    """Evidence class of a tool, or None for non-evidence tools."""
    if name in NOT_EVIDENCE or not name:
        return None
    return TOOL_CLASS.get(name, "other")


def _success(call):
    value = call.get("success") if isinstance(call, dict) else getattr(call, "success", None)
    return value is True


def evidence_profile(tool_calls):
    """Which evidence classes the run actually obtained, and how often tools failed.

    A class counts only if at least one call in it succeeded. Failed calls are gaps,
    not negative evidence; they enter only through the failure rate.
    """
    obtained, attempted, failed = set(), 0, 0
    for call in tool_calls or ():
        cls = tool_class(tool_name(call))
        if cls is None:
            continue
        attempted += 1
        if _success(call):
            obtained.add(cls)
        else:
            failed += 1
    return dict(classes=sorted(obtained), attempted=attempted,
                failure_rate=failed / attempted if attempted else 0.0)


def model_family(model):
    """Normalize a model id: lowercase, no date suffix (claude-haiku-4-5-20251001 -> claude-haiku-4-5)."""
    if not model:
        return "unknown"
    return re.sub(r"-\d{8}$", "", str(model).strip().lower())


def review_mode(critic_model=None):
    if not critic_model:
        return "none"
    name = model_family(critic_model)
    for family in ("haiku", "sonnet", "opus"):
        if family in name:
            return "critic:" + family
    return "critic:other"


def claim_kind(claim, go_namespaces=None):
    """Agent claim_type, except that a claim whose GO terms all lie in one namespace
    takes that namespace's kind (the ontology, not the agent, decides the aspect)."""
    raw = claim.get("claim_type") if isinstance(claim, dict) else getattr(claim, "claim_type", "")
    agent_kind = str(getattr(raw, "value", raw) or "unknown").rsplit(".", 1)[-1].lower()
    if go_namespaces and agent_kind not in NO_GO_OVERRIDE:
        statement = claim.get("statement", "") if isinstance(claim, dict) else getattr(claim, "statement", "")
        kinds = {GO_KIND.get(go_namespaces.get(t)) for t in re.findall(r"\bGO:\d{7}\b", statement or "")}
        if len(kinds) == 1 and None not in kinds:
            return next(iter(kinds)), agent_kind
    return agent_kind, agent_kind


def _cited(claim):
    evidence = claim.get("evidence") if isinstance(claim, dict) else getattr(claim, "evidence", None)
    keys = set()
    for e in evidence or ():
        src = e.get("source", "") if isinstance(e, dict) else getattr(e, "source", "")
        sid = e.get("source_id", "") if isinstance(e, dict) else getattr(e, "source_id", "")
        keys.add((str(src).strip().lower(), str(sid).strip().lower()))
    return len(keys)


def claim_features(claim, *, profile, model, review, go_namespaces=None):
    """Runtime-observable inputs for one claim. `profile` comes from evidence_profile."""
    kind, agent_kind = claim_kind(claim, go_namespaces)
    x = {"ev:" + cls: 1.0 for cls in profile["classes"]}
    if not profile["classes"]:
        x["ev:none"] = 1.0
    x["ev:failure_rate"] = float(profile["failure_rate"])
    x["claim:cited"] = min(math.log1p(_cited(claim)) / math.log(11), 1.0)
    return dict(kind=kind, agent_kind=agent_kind, model=model_family(model), review=review, x=x)


def _logit(p):
    p = min(1 - CONFIDENCE_FLOOR, max(CONFIDENCE_FLOOR, p))
    return math.log(p) - math.log1p(-p)


def _check_probability(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not 0 <= value <= 1:
        raise ValueError("Confidence must be a finite probability")
    return float(value)


@dataclass(frozen=True)
class ClaimCalibrator:
    intercept: float
    slope: float
    offsets: dict = field(default_factory=dict)       # "kind:x", "model:y", "review:z", "ev:...", "claim:..."
    slope_terms: dict = field(default_factory=dict)   # log-slope adjustments for kind/model/review
    supported: dict = field(default_factory=dict)     # {"kind": [...], "model": [...], "review": [...]}
    allow_unseen_models: bool = False
    allow_unseen_reviews: bool = True
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self):
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("Unsupported claim calibrator schema")
        values = [self.intercept, self.slope, *self.offsets.values(), *self.slope_terms.values()]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError("Finite coefficients required")
        if self.slope <= 0:
            raise ValueError("Slope must be positive (monotone map)")
        if any(k.split(":", 1)[0] not in ("kind", "model", "review") for k in self.slope_terms):
            raise ValueError("Slope terms are limited to kind, model and review")

    def applicable(self, features):
        """None if the claim may be calibrated, otherwise the skip reason.

        Claim kinds without training support keep raw confidence: in development, the shared
        map did not transfer to task types absent from training (leave-one-domain-out).
        """
        if features["model"] not in self.supported.get("model", ()) and not self.allow_unseen_models:
            return "model_not_validated"
        if features["kind"] not in self.supported.get("kind", ()):
            return "claim_kind_not_supported"
        if features["review"] not in self.supported.get("review", ()) and not self.allow_unseen_reviews:
            return "review_mode_not_validated"
        return None

    def apply(self, confidence, features):
        """(confidence to report, skip reason or None). Raw confidence is kept when skipped."""
        reason = self.applicable(features)
        return (_check_probability(confidence), reason) if reason else (self.calibrate(confidence, features), None)

    def linear(self, confidence, features):
        p = _check_probability(confidence)
        groups = ("kind:" + features["kind"], "model:" + features["model"], "review:" + features["review"])
        eta = self.intercept + sum(self.offsets.get(g, 0.0) for g in groups)
        eta += sum(self.offsets.get(name, 0.0) * value for name, value in features["x"].items())
        scale = self.slope * math.exp(sum(self.slope_terms.get(g, 0.0) for g in groups))
        return eta + scale * _logit(p)

    def calibrate(self, confidence, features):
        z = self.linear(confidence, features)
        return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, payload):
        return cls(**dict(payload))
