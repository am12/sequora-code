"""Task-aware shared confidence head with deterministic evidence features.

One model shares coefficients across supported task families. A family gate can
retain the raw score when development validation favors it. Unknown task families
are rejected by default: a shared architecture is not proof of unseen-task calibration.
No fitting dependencies, model calls, or raw-claim mutation occur here.
"""
from dataclasses import asdict, dataclass
import math
import re

from .calibration import _probability

EVIDENCE_FEATURES = ("linked", "sources", "source_types", "literature", "database", "alignment",
                     "computational", "experimental", "tools", "tool_failure", "retrieval", "alignment_tool")


def _kind(value):
    return str(value).rsplit(".", 1)[-1].lower()


def evidence_features(output, *, family, prediction):
    """Extract observable provenance, not a judgment that citations are correct.

    Evidence is used only when linked to the scored assertion. General report
    tool statistics remain available even when claim linkage is missing.
    """
    claims=output.get("claims") or []
    if family == "ontology":
        linked=[c for c in claims if prediction in re.findall(r"GO:\d{7}",c.get("statement", ""))]
    elif family == "variant":
        linked=[c for c in claims if _kind(c.get("claim_type"))=="pathogenicity"]
    elif family == "lookup":
        linked=[c for c in claims if re.search(r"^\s*ANSWER\s*:",c.get("statement", ""),re.M|re.I)]
    else:
        linked=[]
    evidence={}
    for claim in linked:
        for e in claim.get("evidence",[]):
            key=(str(e.get("source", "")).strip().lower(),str(e.get("source_id", "")).strip().lower())
            if all(key):evidence[key]=e
    kinds=[_kind(e.get("evidence_type",e.get("type", "unknown"))) for e in evidence.values()]
    tools=[t for t in output.get("tool_calls",[]) if str(t.get("tool_name",t.get("tool",""))).rsplit("__",1)[-1]
           not in {"ToolSearch","Read","Write","Bash","Grep","Glob"}]
    successful={str(t.get("tool_name",t.get("tool",""))).rsplit("__",1)[-1] for t in tools if t.get("success") is True}
    fraction=lambda kind:sum(k==kind for k in kinds)/len(kinds) if kinds else 0.
    return dict(linked=float(bool(linked)),sources=min(math.log1p(len(evidence))/math.log(11),1.),
        source_types=min(len(set(kinds))/7,1.),literature=fraction("literature"),database=fraction("database_annotation"),
        alignment=fraction("sequence_alignment"),computational=fraction("computational"),experimental=fraction("experimental"),
        tools=min(math.log1p(len(successful))/math.log(21),1.),
        tool_failure=sum(t.get("success") is False for t in tools)/len(tools) if tools else 0.,
        retrieval=float(any(any(word in t for word in ("lookup","search","retrieve","query")) for t in successful)),
        alignment_tool=float(any(any(word in t for word in ("mmseqs","blast","align_to_genome")) for t in successful)))


def feature_map(confidence, family, subtype, evidence, mode):
    p=min(1-1e-6,max(1e-6,_probability(confidence)))
    z=(math.log(p)-math.log1p(-p))/5
    values={"bias":1.,"logit":z}
    if mode in {"context","evidence","interactions"}:
        values.update({"family:"+family:1.,"slope:"+family:z,"subtype:"+family+":"+subtype:1.})
    if mode in {"evidence","interactions"}:
        if set(evidence)!=set(EVIDENCE_FEATURES):raise ValueError("Evidence feature schema mismatch")
        for key in EVIDENCE_FEATURES:
            value=_probability(evidence[key]);values["evidence:"+key]=value
            if mode=="interactions":values["interaction:"+family+":"+key]=value
    return values


@dataclass(frozen=True)
class GeneralCalibrationHead:
    scope: str
    mode: str
    coefficients: dict[str,float]
    families: tuple[str,...]
    raw_families: tuple[str,...]=()
    schema_version: int=1

    def __post_init__(self):
        if not isinstance(self.scope,str) or not self.scope.strip() or self.schema_version!=1:
            raise ValueError("Valid scope and schema required")
        if self.mode not in {"raw","scalar","context","evidence","interactions"}:raise ValueError("Unknown head mode")
        if not self.families or any(not isinstance(f,str) or not f for f in self.families):raise ValueError("Supported task families required")
        if len(set(self.families))!=len(self.families) or not set(self.raw_families)<=set(self.families):raise ValueError("Invalid family metadata")
        if any(not isinstance(k,str) or not k or isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v)
               for k,v in self.coefficients.items()):raise ValueError("Finite named coefficients required")

    def calibrate(self, confidence, *, family, subtype, evidence, scope, allow_unseen=False):
        if scope!=self.scope:raise ValueError("Calibration scope mismatch")
        if family not in self.families and not allow_unseen:raise ValueError("Unsupported task family; obtain calibration data first")
        p=_probability(confidence)
        if self.mode=="raw" or family in self.raw_families:return p
        features=feature_map(p,family,subtype,evidence,self.mode)
        z=sum(value*self.coefficients.get(key,0.) for key,value in features.items())
        return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))

    def to_dict(self):return asdict(self)

    @classmethod
    def from_dict(cls,payload):
        value=dict(payload);value["families"]=tuple(value["families"]);value["raw_families"]=tuple(value.get("raw_families",()))
        return cls(**value)
