"""What `sequora analyze` prints, with and without a critic.

Both produce the same shape: the delivered claims and summary at the top
level. An actor-critic result adds "actor" and "critic" for the audit trail,
and its top-level claims carry the critic's reviewed confidences.
"""
import contextlib
import io

from sequora.cli import print_result


def render(result):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_result(result, None)
    return buf.getvalue()


def claim(statement="A supported annotation", confidence=0.9):
    return {
        "claim_type": "function",
        "statement": statement,
        "confidence": confidence,
        "evidence": [{"source": "UniProt", "source_id": "P12345"}],
    }


def single_agent_result(**overrides):
    result = {
        "summary": "A single-agent summary.",
        "claims": [claim()],
        "tool_calls": [{"tool": "search_homologs", "success": True}],
        "total_cost_usd": 0.19,
        "processing_time": 60.0,
        "truncated": False,
    }
    result.update(overrides)
    return result


def actor_critic_result(**overrides):
    actor = {
        "summary": "An actor-critic summary.",
        "claims": [claim(confidence=0.9)],
        "tool_calls": [{"tool": "search_homologs", "success": True},
                       {"tool": "blast_protein", "success": False}],
        "truncated": False,
    }
    actor.update(overrides)
    # Same shape as a single-agent result, with the reviewed claims delivered at
    # the top level and the unreviewed ones kept under "actor".
    result = {
        **actor,
        "claims": [claim(confidence=0.75)],
        "mean_confidence": 0.75,
        "actor": actor,
        "critic": {"verification_status": "completed"},
        "total_cost_usd": 0.43,
        "processing_time": 120.0,
        "total_processing_time": 120.0,
    }
    return result


def test_single_agent_summary_and_claims_are_printed():
    out = render(single_agent_result())

    assert "A single-agent summary." in out
    assert "(none)" not in out
    assert "Claims (1)" in out
    assert "Tools: 1 calls (0 failed)" in out


def test_actor_critic_prints_the_summary():
    """The critic never rewrites prose, so the actor's summary is delivered."""
    out = render(actor_critic_result())

    assert "An actor-critic summary." in out
    assert "(none)" not in out


def test_actor_critic_shows_reviewed_confidences_not_the_actors():
    out = render(actor_critic_result())

    assert "[0.75]" in out
    assert "[0.90]" not in out


def test_actor_critic_counts_the_tool_calls():
    out = render(actor_critic_result())

    assert "Tools: 2 calls (1 failed)" in out
    assert "Cost: $0.43" in out
    assert "Time: 2.0 min" in out


def test_truncation_warns_in_both_shapes():
    assert "turn limit" in render(single_agent_result(truncated=True))
    assert "turn limit" in render(actor_critic_result(truncated=True))


def test_no_warning_when_the_run_completed():
    assert "turn limit" not in render(single_agent_result())
    assert "turn limit" not in render(actor_critic_result())


def test_missing_summary_everywhere_still_renders():
    out = render({"claims": [], "tool_calls": []})

    assert "(none)" in out
    assert "Claims (0)" in out
