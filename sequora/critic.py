"""One critic, two review modes.

Sequora's critic is a single component with one architecture: it receives a
bounded packet describing work the actor has already done, it returns output
validated against a fixed schema, and it never calls a tool itself. What
changes between modes is what it is asked to review and what it is allowed to
ask for in return.

``CriticMode.VERIFY``
    Claim audit. The critic sees the actor's claims and the evidence they
    cite, and reports, per claim, whether the cited sources support the
    statement and whether the stated confidence matches its evidence tier. It
    runs once over a finished analysis. Backend: :mod:`sequora.critic_agent`.

``CriticMode.REFINE``
    Iterative refinement. The critic sees the actor's current analysis and its
    own history of previous rounds, and returns an assessment together with
    explicit analytical requests. The orchestrator executes those requests and
    feeds the results back, so the pair runs over cycles rather than once.
    Backend: :mod:`sequora.discovery`.

REFINE is the mode behind the coral heat-response result; VERIFY is the mode
used in the claim-level ablations. They were previously reached through two
unrelated entry points, which made one architecture look like two systems.
This module is that single entry point. The backends are unchanged, so
existing behaviour and existing callers are untouched.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional


class CriticMode(str, Enum):
    """Review mode. See the module docstring for what each one does."""

    VERIFY = "verify"
    REFINE = "refine"


# What is true of the critic in both modes, asserted in one place so the
# property is testable rather than only described in prose.
INVARIANTS = (
    "bounded input packet",
    "schema-validated structured output",
    "no tool access of its own",
)


class Critic:
    """The critic, configured for one of :class:`CriticMode`.

    ``VERIFY`` constructs a :class:`sequora.critic_agent.CriticAgent`;
    ``REFINE`` constructs a :class:`sequora.discovery.DiscoveryScientist`.
    Mode-specific arguments are passed straight through to the backend, so
    anything the backend accepts is still available here.

    Examples
    --------
    Claim audit over a finished analysis::

        async with Critic(CriticMode.VERIFY, model="claude-sonnet-5-5") as critic:
            result = await critic.review(
                actor_claims=output.claims,
                actor_tool_outputs=output.tool_results,
                sequence=sequence,
            )

    One round of iterative refinement::

        critic = Critic(CriticMode.REFINE, client=client, model=model,
                        rates=rates, role="critic")
        assessment = await critic.review(packet, budget_usd=budget)
    """

    def __init__(self, mode: CriticMode | str = CriticMode.VERIFY, **kwargs: Any):
        self.mode = CriticMode(mode)
        self._backend: Optional[Any] = None
        self._kwargs = kwargs
        if self.mode is CriticMode.VERIFY:
            from .critic_agent import CriticAgent

            self._backend = CriticAgent(**kwargs)
        else:
            from .discovery import DiscoveryScientist

            kwargs.setdefault("role", "critic")
            self._backend = DiscoveryScientist(**kwargs)

    @property
    def backend(self) -> Any:
        """The mode's underlying implementation."""
        return self._backend

    async def review(self, *args: Any, **kwargs: Any) -> Any:
        """Run one review.

        In VERIFY this audits a finished claim set; in REFINE it produces one
        round's assessment and analytical requests. Arguments are the
        backend's own.
        """
        if self.mode is CriticMode.VERIFY:
            return await self._backend.verify_analysis(*args, **kwargs)
        return await self._backend.assess(*args, **kwargs)

    # VERIFY's backend is an async context manager; REFINE's is not. Supporting
    # the protocol in both keeps calling code identical across modes.
    async def __aenter__(self) -> "Critic":
        enter = getattr(self._backend, "__aenter__", None)
        if enter is not None:
            await enter()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        exit_ = getattr(self._backend, "__aexit__", None)
        if exit_ is not None:
            await exit_(exc_type, exc, tb)

    def __repr__(self) -> str:
        return f"Critic(mode={self.mode.value!r}, backend={type(self._backend).__name__})"
