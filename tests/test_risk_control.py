"""Contracts for asymmetric factuality filtering and conformal risk control."""
import json
import numpy as np
import pytest

from sequora.evidence_calibration import EvidenceConfidenceModel, finalize_report
from sequora.risk_control import FactualityFilter, RiskController, suffix_maximum

SCOPE = dict(score_id="fixed", scope="test")


def test_factuality_quantile_rank_and_strict_ties():
    groups = {str(i): [(i / 20, 0), (.1, 1)] for i in range(19)}
    rule = FactualityFilter.fit(groups, alpha=.05, **SCOPE)
    assert rule.threshold == .9
    assert not rule.retain(.9, **SCOPE)
    assert rule.retain(.91, **SCOPE)
    assert FactualityFilter.fit(dict(list(groups.items())[:18]), alpha=.05, **SCOPE).threshold is None


def test_correct_low_scores_do_not_make_positive_filter_vacuous():
    groups = {str(i): [(.01, 1), (.8, 0)] for i in range(19)}
    assert FactualityFilter.fit(groups, alpha=.1, **SCOPE).threshold == .8
    assert FactualityFilter.fit({str(i): [] for i in range(19)}, alpha=.1, **SCOPE).threshold == -1


def test_monotone_probability_recalibration_preserves_factuality_selection():
    import math
    transform = lambda p: 1/(1+math.exp(-(math.log(p/(1-p))-1.7)))
    groups = {str(i): [(.1+i*.04, i % 2)] for i in range(20)}
    first = FactualityFilter.fit(groups, alpha=.1, **SCOPE)
    mapped = {g:[(transform(p),y) for p,y in values] for g,values in groups.items()}
    second = FactualityFilter.fit(mapped, alpha=.1, **SCOPE)
    for p in (.01,.2,.6,.7,.8,.9,.99):
        assert first.retain(p,**SCOPE) == second.retain(transform(p),**SCOPE)


def test_nonmonotone_fdp_uses_envelope_and_finite_sample_correction():
    # A wrong claim can survive after a correct claim is removed: FDP increases.
    assert suffix_maximum([.5, 1., 0.]) == [1., 1., 0.]
    groups = {str(i): [.05, .3, 0.] for i in range(19)}
    rule = RiskController.fit(groups, [0., .5, 1.], alpha=.1, **SCOPE)
    assert rule.threshold == 1
    safe = RiskController.fit({str(i): [0., 0.] for i in range(9)}, [0., 1.], alpha=.1, **SCOPE)
    assert safe.threshold == 0
    assert safe.corrected_empirical_risk == .1
    tiny = RiskController.fit({"a": [0., 0.]}, [0., 1.], alpha=.1, **SCOPE)
    assert tiny.threshold == 1
    assert tiny.corrected_empirical_risk == 0


def test_validation_and_scope_fail_closed():
    for cls, args in [(FactualityFilter, ({"a": [(.8, 1)]},)),
                      (RiskController, ({"a": [0., 0.]}, [0., 1.]))]:
        with pytest.raises(ValueError, match="disjoint"):
            cls.fit(*args, alpha=.1, fitting_groups=["a"], **SCOPE)
        rule = cls.fit(*args, alpha=.1, **SCOPE)
        with pytest.raises(ValueError, match="mismatch"):
            rule.retain(.9, score_id="changed", scope="test")
        json.dumps(rule.to_dict(), allow_nan=False)
    for grid, losses in [([0., .5], [0.,0.]), ([0.,1.,.5], [0.,0.,0.]), ([0.,1.], [0.,.1]),
                         ([0.,1.], [float("nan"),0.])]:
        with pytest.raises(ValueError):
            RiskController.fit({"a": losses}, grid, alpha=.1, **SCOPE)
    with pytest.raises(ValueError):
        FactualityFilter.fit({"a": [(.8, True)]}, alpha=.1, **SCOPE)


def test_exchangeable_simulation_controls_report_error_and_expected_fdp():
    # Replicates redraw both calibration and test; this checks the theorem's
    # marginal target, not a high-probability conditional guarantee.
    rng = np.random.default_rng(20261027)
    grid = np.linspace(0, 1, 21).tolist()
    errors, risks = [], []
    for _ in range(500):
        scores = rng.uniform(0, 1, (50, 5))
        labels = rng.binomial(1, scores * .75)
        groups = {str(i): list(zip(scores[i].tolist(), labels[i].tolist())) for i in range(49)}
        factual = FactualityFilter.fit(groups, alpha=.1, **SCOPE)
        errors.append(any(y == 0 and factual.retain(float(p), **SCOPE) for p,y in zip(scores[-1],labels[-1])))
        curves = {}
        for i in range(49):
            curves[str(i)] = [float((1-labels[i][scores[i]>t]).mean()) if (scores[i]>t).any() else 0. for t in grid]
        crc = RiskController.fit(curves, grid, alpha=.1, **SCOPE)
        kept = labels[-1][scores[-1]>crc.threshold]
        risks.append(float((1-kept).mean()) if len(kept) else 0.)
    assert np.mean(errors) <= .14
    assert np.mean(risks) <= .13


def test_serialized_evidence_model_and_hierarchy_finalizer():
    model = EvidenceConfidenceModel("test", ("support",), (4.,), -2.)
    restored = EvidenceConfidenceModel.from_dict(json.loads(json.dumps(model.to_dict())))
    assert restored == model
    with pytest.raises(ValueError): model.score(.8, {}, scope="test")
    with pytest.raises(ValueError): model.score(.8, {"support": 1.}, scope="other")
    rule = RiskController(.1, .8, 100, .09, **SCOPE)
    candidates = [dict(claim_id="specific", term="specific", distance=0, raw_confidence=.5, evidence={"support":0.}),
                  dict(claim_id="specific", term="parent", distance=1, raw_confidence=.5, evidence={"support":1.}),
                  dict(claim_id="second", term="parent", distance=0, raw_confidence=.5, evidence={"support":1.})]
    result = finalize_report(candidates, model, rule, allow_backoff=True, **SCOPE)
    assert len(result) == 1 and result[0]["term"] == "parent"
    assert result[0]["confidence"] == pytest.approx(.8807970779778823)
    assert len(candidates) == 3  # input is preserved
