"""A small monotone confidence transform; no model calls or numerical dependencies."""
from dataclasses import dataclass,field,asdict
import math
import json
import re


def go_claim_bindings(claims,summary=''):
    """Link explicit GO assertions without guessing from prose or term names.

    Prefer one term in the statement. Otherwise require a unique evidence term
    with the same explicit probability in GO_SCORES, and a one-to-one link.
    This repairs formatting omissions without inventing predictions or scores.
    """
    markers=list(re.finditer(r'\bGO_SCORES:\s*',summary));scores={}
    if len(markers)==1:
        try:
            obj,_=json.JSONDecoder().raw_decode(summary[markers[0].end():])
            if isinstance(obj,dict):scores=obj
        except ValueError:pass
    bindings={};fallback={}
    for i,c in enumerate(claims):
        kind=str(c.get('claim_type','')).rsplit('.',1)[-1].lower()
        if kind=='pathogenicity' or re.search(r'\bCLASSIFICATION:\s*(?:FUNCTIONAL|IMPAIRED|PATHOGENIC|BENIGN)\b',c.get('statement',''),re.I):
            continue
        terms=set(re.findall(r'\bGO:\d{7}\b',c.get('statement','')))
        if len(terms)==1:bindings[i]=next(iter(terms))
        elif not terms:
            evidence=' '.join(str(e.get('description',''))+' '+str(e.get('source_id','')) for e in c.get('evidence',[]))
            candidates=set(re.findall(r'\bGO:\d{7}\b',evidence))
            matches={t for t in candidates if type(scores.get(t)) in (int,float) and
                type(c.get('confidence')) in (int,float) and math.isfinite(scores[t]) and
                abs(scores[t]-c['confidence'])<1e-9}
            if len(matches)==1:fallback[i]=next(iter(matches))
    for i,t in fallback.items():
        if list(fallback.values()).count(t)==1 and t not in bindings.values():bindings[i]=t
    return bindings


@dataclass(frozen=True)
class SmallConfidenceHead:
    mode: str = 'identity'
    slope: float = 1.0
    intercept: float = 0.0
    offsets: dict = field(default_factory=dict)
    families: tuple = ()

    def __post_init__(self):
        if self.mode not in ('identity','global','family'):raise ValueError('Unknown calibration mode')
        if not math.isfinite(self.slope) or self.slope <= 0:raise ValueError('Slope must be positive')
        if not math.isfinite(self.intercept) or any(not math.isfinite(v) for v in self.offsets.values()):raise ValueError('Invalid coefficients')

    def calibrate(self,confidence,family):
        if isinstance(confidence,bool) or not isinstance(confidence,(float,int)) or not math.isfinite(confidence) or not 0<=confidence<=1:
            raise ValueError('Confidence must be a finite probability')
        if self.mode=='identity' or family not in self.families:return float(confidence)
        p=min(1-1e-6,max(1e-6,confidence))
        z=self.intercept+self.slope*(math.log(p)-math.log1p(-p))
        if self.mode=='family':z+=self.offsets.get(family,0.)
        return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))

    def to_dict(self):return asdict(self)

    @classmethod
    def from_dict(cls,value):
        v=dict(value);v['families']=tuple(v.get('families',()))
        return cls(**v)
