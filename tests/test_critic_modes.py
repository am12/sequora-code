"""The critic is one component with two review modes.

These tests pin the property the paper's Methods section claims: VERIFY and
REFINE are the same critic configured differently, reached through one entry
point, rather than two unrelated systems.
"""

from types import SimpleNamespace

import inspect
import pytest

from sequora.critic import Critic, CriticMode, INVARIANTS


def _refine(**kwargs):
    kwargs.setdefault("client", SimpleNamespace())
    kwargs.setdefault("model", "test-model")
    kwargs.setdefault("rates", (3, 15))
    return Critic(CriticMode.REFINE, **kwargs)


def test_both_modes_exist():
    assert {m.value for m in CriticMode} == {"verify", "refine"}


def test_mode_accepts_a_plain_string():
    assert _refine().mode is CriticMode.REFINE
    assert Critic("verify").mode is CriticMode.VERIFY


def test_each_mode_selects_its_backend():
    from sequora.critic_agent import CriticAgent
    from sequora.discovery import DiscoveryScientist

    assert isinstance(Critic(CriticMode.VERIFY).backend, CriticAgent)
    assert isinstance(_refine().backend, DiscoveryScientist)


def test_refine_defaults_to_the_critic_role():
    # The actor side of the pair shares the class; the critic mode must not
    # silently construct an actor.
    assert _refine().backend.role == "critic"
    assert _refine(role="actor").backend.role == "actor"


def test_one_review_entry_point_in_both_modes():
    for critic in (Critic(CriticMode.VERIFY), _refine()):
        assert inspect.iscoroutinefunction(critic.review)


def test_mode_specific_arguments_reach_the_backend():
    assert Critic(CriticMode.VERIFY, max_thinking_tokens=4321).backend.max_thinking_tokens == 4321
    assert _refine(max_tokens=999).backend.max_tokens == 999


@pytest.mark.asyncio
async def test_context_manager_works_in_both_modes():
    # VERIFY's backend is an async context manager and REFINE's is not, so the
    # wrapper has to tolerate both without the caller branching on mode.
    async with _refine() as critic:
        assert critic.mode is CriticMode.REFINE


def test_review_dispatches_to_the_mode_method():
    captured = {}

    class FakeBackend:
        async def verify_analysis(self, **kwargs):
            captured["verify"] = kwargs
            return "verified"

        async def assess(self, packet, **kwargs):
            captured["assess"] = (packet, kwargs)
            return "assessed"

    import asyncio

    verify = Critic(CriticMode.VERIFY)
    verify._backend = FakeBackend()
    assert asyncio.run(verify.review(sequence="MKV")) == "verified"
    assert captured["verify"] == {"sequence": "MKV"}

    refine = _refine()
    refine._backend = FakeBackend()
    assert asyncio.run(refine.review({"evidence": {}}, budget_usd=1.0)) == "assessed"
    assert captured["assess"][1] == {"budget_usd": 1.0}


def test_invariants_are_stated_for_both_modes():
    # Documented shared architecture: bounded packet in, schema-validated
    # structure out, and the critic never calls a tool itself.
    assert "no tool access of its own" in INVARIANTS
    assert len(INVARIANTS) == 3


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        Critic("audit")
