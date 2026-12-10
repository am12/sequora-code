"""paperclip is credential-gated, not opt-in.

The system prompt names paperclip as the first choice for literature evidence. Before
2026-12-10 the default server set excluded it unconditionally, so the prompt pointed at a
server that was never started and every default run fell back to search_pubmed. These tests
pin the routing: present by default when a key exists, absent when it does not, and never
listed in allowed_tools without its server.

Offline: options are built without contacting the API or starting a server.
"""

import pytest

import sequora.agent as agent_mod
from sequora.agent import (
    PAPERCLIP_READ_TOOLS,
    PAPERCLIP_WRITE_TOOLS,
    SequenceAnalysisAgent,
    get_allowed_tools,
    get_mcp_server_configs,
    paperclip_in_play,
)

LOCAL_SERVERS = {
    "sequence-search", "genome-annotation", "protein-analysis",
    "variant-regulation", "pathways-disease", "literature-utilities",
}


@pytest.fixture
def keyed(monkeypatch):
    monkeypatch.setattr(agent_mod, "get_paperclip_key", lambda: "test-key")


@pytest.fixture
def keyless(monkeypatch):
    monkeypatch.setattr(agent_mod, "get_paperclip_key", lambda: None)


def _options(**kwargs):
    return SequenceAnalysisAgent(**kwargs)._build_options()


def test_default_set_includes_paperclip_when_keyed(keyed):
    assert paperclip_in_play(None) is True
    assert "paperclip" in get_mcp_server_configs()


def test_default_set_excludes_paperclip_when_keyless(keyless):
    assert paperclip_in_play(None) is False
    assert set(get_mcp_server_configs()) == LOCAL_SERVERS


def test_keyless_default_is_the_six_local_servers_only(keyless):
    opts = _options(model="claude-sonnet-4-6")
    assert set(opts.mcp_servers) == LOCAL_SERVERS
    assert not [t for t in opts.allowed_tools if "paperclip" in t]
    assert opts.disallowed_tools == []


def test_read_tools_allowed_and_write_tools_blocked_by_default(keyed):
    opts = _options(model="claude-sonnet-4-6")
    allowed = {t for t in opts.allowed_tools if t.startswith("mcp__paperclip__")}
    assert allowed == {f"mcp__paperclip__{t}" for t in PAPERCLIP_READ_TOOLS}
    assert set(opts.disallowed_tools) == {f"mcp__paperclip__{t}" for t in PAPERCLIP_WRITE_TOOLS}


def test_read_and_write_tool_lists_are_disjoint():
    assert not set(PAPERCLIP_READ_TOOLS) & set(PAPERCLIP_WRITE_TOOLS)


@pytest.mark.parametrize("fixture", ["keyed", "keyless"])
def test_no_allowed_tool_without_its_server(fixture, request):
    """The failure this guards: allowed_tools naming a server that was never started."""
    request.getfixturevalue(fixture)
    for subset in (None, ["sequence-search", "protein-analysis"],
                   ["sequence-search", "paperclip"], ["paperclip"]):
        opts = _options(model="claude-sonnet-4-6", mcp_servers_subset=subset)
        started = set(opts.mcp_servers)
        orphans = [t for t in opts.allowed_tools
                   if t.startswith("mcp__") and t.split("__")[1] not in started]
        assert not orphans, f"subset={subset} orphans={orphans[:3]}"


def test_explicit_subset_without_paperclip_stays_without_it(keyed):
    assert paperclip_in_play(["sequence-search"]) is False
    opts = _options(model="claude-sonnet-4-6", mcp_servers_subset=["sequence-search"])
    assert "paperclip" not in opts.mcp_servers
    assert opts.disallowed_tools == []


def test_explicit_opt_in_still_works(keyed):
    opts = _options(model="claude-sonnet-4-6",
                    mcp_servers_subset=["sequence-search", "paperclip"])
    assert "paperclip" in opts.mcp_servers
    assert any(t.startswith("mcp__paperclip__") for t in opts.allowed_tools)


def test_explicit_opt_in_without_a_key_is_dropped_not_fatal(keyless):
    """A keyless request must not register a server that answers 401."""
    opts = _options(model="claude-sonnet-4-6",
                    mcp_servers_subset=["sequence-search", "paperclip"])
    assert "paperclip" not in opts.mcp_servers
    assert not [t for t in opts.allowed_tools if "paperclip" in t]


@pytest.mark.parametrize("tool", ["mcp__paperclip__search", "mcp__paperclip__evidence",
                                  "mcp__paperclip__map", "mcp__paperclip__sql"])
def test_cutoff_guard_blocks_every_paperclip_tool(tool):
    """Benchmarks under a cutoff must not reach a live literature/UniProt service.

    TIER_A_BLOCKED is keyed on the tool suffix, so its "paperclip" entry matched nothing
    (`mcp__paperclip__search` has suffix `search`). Harmless while paperclip was never
    connected; live once it joined the default set.
    """
    from sequora.cutoff_guard import CutoffGuard

    guard = CutoffGuard(cutoff="2023-03-01", query_accession="Q91ZU0")
    assert guard.pre_tool_use(tool, {}).get("permissionDecision") == "deny"


def test_cutoff_guard_still_allows_ordinary_tools():
    from sequora.cutoff_guard import CutoffGuard

    guard = CutoffGuard(cutoff="2023-03-01", query_accession="Q91ZU0")
    out = guard.pre_tool_use("mcp__protein-analysis__hmmer_domain_search", {})
    assert out.get("permissionDecision") != "deny"


def test_keying_adds_exactly_the_read_tools_and_nothing_else(monkeypatch):
    """Turning paperclip on must not disturb the local servers' tool list."""
    monkeypatch.setattr(agent_mod, "get_paperclip_key", lambda: None)
    without = set(get_allowed_tools(None))
    monkeypatch.setattr(agent_mod, "get_paperclip_key", lambda: "test-key")
    with_key = set(get_allowed_tools(None))
    assert with_key - without == {f"mcp__paperclip__{t}" for t in PAPERCLIP_READ_TOOLS}
    assert not without - with_key
