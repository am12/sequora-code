"""Offline harness behavior, using synthetic messages rather than model findings."""
import asyncio
import copy
import json
from pathlib import Path

import pytest
from claude_agent_sdk import (
    AssistantMessage, ResultMessage, TextBlock, ToolResultBlock, ToolUseBlock, UserMessage,
)
from sequora import exploration_agent as research


def actor_report(cwd, revised=False):
    evidence = cwd / "counts.json"
    evidence.write_text('{"higher": 12, "lower": 4}')
    return {
        "summary": "A source-checked descriptive result.",
        "claims": [{"id": "C1", "statement": "12 of 16 genes are higher." if revised else "All 16 genes are higher.",
                    "status": "supported_exploratory", "evidence_paths": [str(evidence)],
                    "limitations": ["Synthetic fixture, not a scientific result."], "next_test": "Check the source signs."}],
        "resolutions": ([{"finding_id": "F1", "action": "accepted", "explanation": "Corrected to 12/16.",
                          "evidence_paths": [str(evidence)]}] if revised else []),
    }


def critic_report(cwd, repaired=False):
    evidence = cwd / "recount.json"
    evidence.write_text('{"higher": 12, "lower": 4}')
    return {
        "summary": "The count now matches." if repaired else "The direction is overstated.",
        "claim_reviews": [{"claim_id": "C1", "verdict": "supported" if repaired else "needs_revision",
                           "reason": "Counted 12/16.", "evidence_paths": [str(evidence)]}],
        "task_reviews": [],
        "findings": [] if repaired else [{
            "id": "F1", "target_type": "claim", "target_id": "C1", "severity": "major",
            "reason": "Four signs disagree.", "evidence_paths": [str(evidence)],
            "reproduction_command": "python recount.py", "requested_change": "Say 12 of 16.",
            "acceptance_test": "Compare the revised statement with the source signs.",
        }],
        "checks": [{"description": "Count directions.", "command": "python recount.py",
                    "observed_result": "12 higher, 4 lower", "evidence_paths": [str(evidence)]}],
    }


class FakeSDK:
    created = []
    mode = None

    def __init__(self, options):
        self.options = options
        self.index = len(self.created)
        self.created.append(self)
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True

    async def query(self, prompt):
        self.payload = json.loads(prompt)
        if self.mode == "transport":
            raise ConnectionError("Provider details must not appear in the run error")
        if self.mode == "timeout":
            await asyncio.sleep(1)

    async def receive_response(self):
        cwd = Path(self.options.cwd)
        is_critic = "actor_report" in self.payload
        report = critic_report(cwd, self.index >= 3) if is_critic else actor_report(cwd, self.index >= 2)
        if self.mode == "resume_feedback":
            report = critic_report(cwd, repaired=True) if is_critic else actor_report(cwd, revised=True)
        if self.mode == "seeded":
            report = critic_report(cwd, self.index >= 2) if is_critic else actor_report(cwd, self.index >= 1)
        if self.mode == "unknown_target" and is_critic:
            report["findings"][0]["target_id"] = "C999"
        if is_critic and self.mode != "missing_requirement":
            report["task_reviews"] = [
                {"requirement_id":key,"verdict":"complete","reason":"Checked source.","evidence_paths":[]}
                for key in self.payload.get("requirements",{})]
        if self.mode == "missing_review" and is_critic:
            report["claim_reviews"] = []
        if self.mode == "missing_resolution" and self.index == 2:
            report["resolutions"] = []
        if self.mode == "evidence_changed" and is_critic:
            Path(self.payload["actor_report"]["claims"][0]["evidence_paths"][0]).write_text("tampered")
        if self.mode == "input_changed":
            Path(next(iter(self.payload["context"]["inputs_sha256"]))).write_text("changed")
        yield AssistantMessage([TextBlock("Checking the source."), ToolUseBlock("t1", "Bash", {"command": "python recount.py"})], "test-model")
        yield UserMessage([ToolResultBlock("t1", "12 higher, 4 lower", is_error=self.mode == "tool_failure")])
        yield ResultMessage(
            subtype="error_max_turns" if self.mode == "turn_limit" else "success",
            duration_ms=1, duration_api_ms=1, is_error=self.mode == "turn_limit", num_turns=2,
            session_id=f"session-{self.index}", total_cost_usd=None if self.mode == "unknown_cost" else 0.1,
            structured_output=report, permission_denials=[{"tool_name": "Bash"}] if self.mode == "denied" else [],
        )


@pytest.fixture
def sdk(monkeypatch):
    FakeSDK.created = []
    FakeSDK.mode = None
    monkeypatch.setattr(research, "ClaudeSDKClient", FakeSDK)
    return FakeSDK


def run(tmp_path, **kwargs):
    (tmp_path / "source.json").write_text('{"higher":12,"lower":4}')
    return asyncio.run(research.explore_with_critique(
        "Count the direction from the supplied data.", str(tmp_path),
        enable_bio_tools=False, artifact_dir=tmp_path / "run", data_files=["source.json"],
        max_budget_usd=1, **kwargs,
    ))


def test_actor_and_critic_have_same_tools_and_independent_model_configuration(tmp_path):
    actor = research.ExplorationAgent(model="actor-model", enable_bio_tools=False, working_directory=tmp_path)
    critic = research.CriticAgent(model="critic-model", working_directory=tmp_path)
    a = actor._build_options(tmp_path, research.ACTOR_SCHEMA)
    c = critic._build_options(tmp_path, research.CRITIC_SCHEMA)
    assert a.tools == c.tools == ["Read", "Write", "Edit", "Bash"]
    assert a.allowed_tools == c.allowed_tools
    assert a.permission_mode == c.permission_mode == "acceptEdits"
    assert a.model == "actor-model" and c.model == "critic-model"
    assert a.cwd == c.cwd == str(tmp_path)
    assert a.mcp_servers == c.mcp_servers == {}
    assert a.max_thinking_tokens == c.max_thinking_tokens == 8000


def test_feedback_is_applied_then_the_revised_actor_is_reviewed(tmp_path, sdk):
    result = run(tmp_path, actor_model="actor-model", critic_model="critic-model")
    assert result["status"] == "completed" and result["final_reviewed"]
    assert result["review_status"] == "supported"
    assert len(result["iterations"]) == 2
    assert result["total_cost_usd"] == pytest.approx(0.4)
    assert [c.options.model for c in sdk.created] == ["actor-model", "critic-model"] * 2
    assert sdk.created[2].payload["critic_feedback"]["findings"][0]["id"] == "F1"
    assert sdk.created[2].payload["required_resolution_ids"] == ["F1"]
    assert sdk.created[0].payload["required_resolution_ids"] == []
    assert sdk.created[1].payload["required_claim_ids"] == ["C1"]
    assert sdk.created[2].payload["previous_report"]["claims"][0]["statement"] == "All 16 genes are higher."
    assert sdk.created[3].payload["actor_report"]["claims"][0]["statement"] == "12 of 16 genes are higher."
    assert len({c.options.cwd for c in sdk.created}) == 4
    assert all(c.closed for c in sdk.created)
    assert result["tool_calls"][0]["result"] == "12 higher, 4 lower"
    assert result["tool_calls"][0]["success"] is True
    assert (tmp_path / "run/02_critic/events.jsonl").is_file()
    manifest = json.loads((tmp_path / "run/manifest.json").read_text())
    assert manifest["inputs_sha256"][str(tmp_path / "source.json")] == research._sha(tmp_path / "source.json")
    assert research._sha(tmp_path / "run/implementation.py") == manifest["implementation_sha256"]
    assert sdk.created[1].options.max_budget_usd <= 0.9


@pytest.mark.parametrize("mode,calls,cost", [
    ("unknown_target", 2, 0.2), ("missing_review", 2, 0.2),
    ("missing_resolution", 3, 0.3), ("turn_limit", 1, 0.1),
    ("unknown_cost", 1, None), ("transport", 1, None),
    ("input_changed", 1, 0.1), ("evidence_changed", 2, 0.2),
])
def test_failures_are_saved_charged_and_stop_follow_on_calls(tmp_path, sdk, mode, calls, cost):
    sdk.mode = mode
    result = run(tmp_path)
    assert result["status"] == "incomplete"
    assert result["final_reviewed"] is False
    assert result["review_status"] == "unreviewed"
    assert len(sdk.created) == calls
    assert result["total_cost_usd"] == (pytest.approx(cost) if cost is not None else None)
    assert all(c.closed for c in sdk.created)
    phase = json.loads(Path(result["phases"][-1]["result_path"]).read_text())
    if mode == "transport":
        assert phase["error"] == "ConnectionError"
    if mode == "input_changed":
        assert result["stop_reason"] == "input_changed"


def test_unresolved_critique_is_not_called_scientifically_supported(tmp_path, sdk):
    result = run(tmp_path, max_iterations=1)
    assert result["status"] == "completed" and result["final_reviewed"]
    assert result["review_status"] == "needs_revision"


def test_timeout_closes_client_and_preserves_unknown_spend(tmp_path, sdk):
    sdk.mode = "timeout"
    actor = research.ExplorationAgent(enable_bio_tools=False, working_directory=tmp_path, timeout=0.01)
    result = asyncio.run(actor.explore("A synthetic task."))
    assert result["status"] == "failed" and result["error"] == "TimeoutError"
    assert result["total_cost_usd"] is None
    assert sdk.created[0].closed


def test_failed_tool_and_permission_denial_remain_visible(tmp_path, sdk):
    sdk.mode = "tool_failure"
    result = run(tmp_path, max_iterations=1)
    assert result["tool_calls"][0]["success"] is False
    sdk.mode = "denied"
    standalone = research.ExplorationAgent(enable_bio_tools=False, working_directory=tmp_path)
    output = asyncio.run(standalone.explore("A synthetic task."))
    assert output["permission_denials"] == [{"tool_name": "Bash"}]


def test_missing_evidence_artifact_and_duplicate_claims_are_rejected(tmp_path):
    report = actor_report(tmp_path)
    report["claims"][0]["evidence_paths"] = [str(tmp_path / "invented.json")]
    with pytest.raises(ValueError, match="does not exist"):
        research._check_report(report, research.ACTOR_SCHEMA, tmp_path)
    report = actor_report(tmp_path)
    report["claims"].append(copy.deepcopy(report["claims"][0]))
    with pytest.raises(ValueError, match="Duplicate"):
        research._check_report(report, research.ACTOR_SCHEMA, tmp_path)


def test_relative_evidence_paths_resolve_before_handoff(tmp_path):
    report = actor_report(tmp_path)
    report["claims"][0]["evidence_paths"] = ["counts.json"]
    research._check_report(report, research.ACTOR_SCHEMA, tmp_path)
    assert report["claims"][0]["evidence_paths"] == [str(tmp_path / "counts.json")]


def test_run_directory_cannot_overwrite_existing_evidence(tmp_path, sdk):
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        run(tmp_path)
    assert not sdk.created


def test_positive_review_does_not_create_resolution_targets(tmp_path, sdk):
    feedback = critic_report(tmp_path, repaired=True)
    actor = research.ExplorationAgent(enable_bio_tools=False, working_directory=tmp_path)
    result = asyncio.run(actor.explore("Keep the supported finding.", feedback=feedback))
    assert result["status"] == "completed"
    assert sdk.created[0].payload["required_resolution_ids"] == []
    assert result["report"]["resolutions"] == []


def test_source_text_is_resolved_by_code_and_raw_response_preserved(tmp_path, sdk):
    result=run(tmp_path,max_iterations=1)
    critic=result["iterations"][0]["critique"]
    finding=critic["report"]["findings"][0]
    assert finding["source_text"]=="All 16 genes are higher."
    assert "source_text" not in critic["raw_response"]["structured_output"]["findings"][0]


def test_independent_investigation_has_no_actor_report_or_prior_artifacts(tmp_path, sdk):
    result=run(tmp_path,independent_critic=True,requirements={"R1":"Count from source."})
    assert result["status"]=="completed" and result["final_reviewed"]
    assert len(sdk.created)==5
    independent=sdk.created[1].payload
    assert independent["previous_report"] is None
    assert independent["critic_feedback"] is None
    assert independent["context"]["prior_phase_results"]==[]
    assert "actor_report" not in independent
    assert "01_actor" not in json.dumps(independent)
    assert sdk.created[2].payload["context"]["independent_investigation_result"]==result["independent_investigation_result"]
    assert result["total_cost_usd"]==pytest.approx(.5)


def test_missing_requirement_review_stops_the_loop(tmp_path,sdk):
    sdk.mode="missing_requirement"
    result=run(tmp_path,requirements={"R1":"Required comparison."})
    assert result["status"]=="incomplete"
    assert len(sdk.created)==2
    assert "task requirement" in result["stop_reason"]


def test_finding_can_target_an_omitted_task_requirement(tmp_path):
    report=critic_report(tmp_path)
    report["task_reviews"]=[{"requirement_id":"R1","verdict":"missing","reason":"Comparison omitted.","evidence_paths":[]}]
    report["findings"][0].update(target_type="requirement",target_id="R1")
    research._check_report(report,research.CRITIC_SCHEMA,tmp_path,actor_report=actor_report(tmp_path),requirements={"R1":"Compare both populations."})
    assert report["findings"][0]["source_text"]=="Compare both populations."


def write_seed(tmp_path):
    directory = tmp_path / "prior_actor"
    directory.mkdir()
    report = actor_report(directory)
    path = directory / "result.json"
    path.write_text(json.dumps({"status": "completed", "report": report,
                                "total_cost_usd": 9.0, "tool_calls": []}))
    return path


def test_existing_actor_is_reviewed_revised_and_reviewed_without_double_charge(tmp_path, sdk):
    seed = write_seed(tmp_path)
    sdk.mode = "seeded"
    result = run(tmp_path, initial_actor_result=seed)
    assert result["status"] == "completed" and result["review_status"] == "supported"
    assert [p["role"] for p in result["phases"]] == ["critic", "actor", "critic"]
    assert result["total_cost_usd"] == pytest.approx(.3)
    assert sdk.created[0].payload["actor_report"]["claims"][0]["statement"] == "All 16 genes are higher."
    assert sdk.created[1].payload["required_resolution_ids"] == ["F1"]
    assert sdk.created[2].payload["actor_report"]["claims"][0]["statement"] == "12 of 16 genes are higher."
    manifest = json.loads((tmp_path / "run/manifest.json").read_text())
    assert manifest["seed_artifacts_sha256"][str(seed)] == research._sha(seed)


def test_existing_actor_evidence_is_pinned_during_review(tmp_path, sdk):
    seed = write_seed(tmp_path)
    sdk.mode = "evidence_changed"
    result = run(tmp_path, initial_actor_result=seed)
    assert result["status"] == "incomplete"
    assert result["stop_reason"] == "evidence_changed"
    assert len(sdk.created) == 1


def test_incomplete_seed_is_rejected_before_model_calls(tmp_path, sdk):
    seed = write_seed(tmp_path)
    value = json.loads(seed.read_text()); value["status"] = "failed"
    seed.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="must be completed"):
        run(tmp_path, initial_actor_result=seed)
    assert not sdk.created


def test_missing_seed_evidence_is_rejected_before_model_calls(tmp_path, sdk):
    seed = write_seed(tmp_path)
    (seed.parent / "counts.json").unlink()
    with pytest.raises(ValueError, match="existing absolute"):
        run(tmp_path, initial_actor_result=seed)
    assert not sdk.created


def test_seed_is_withheld_from_optional_independent_investigation(tmp_path, sdk):
    seed = write_seed(tmp_path)
    sdk.mode = "seeded"
    result = run(tmp_path, initial_actor_result=seed, independent_critic=True)
    assert result["status"] == "completed"
    assert result["total_cost_usd"] == pytest.approx(.4)
    assert sdk.created[0].payload["previous_report"] is None
    assert sdk.created[0].payload["context"]["prior_phase_results"] == []
    assert str(seed) not in json.dumps(sdk.created[0].payload)
    assert sdk.created[1].payload["actor_report"]["claims"][0]["statement"] == "All 16 genes are higher."


def write_seed_pair(tmp_path):
    actor_path = write_seed(tmp_path)
    actor = json.loads(actor_path.read_text())["report"]
    directory = tmp_path / "prior_critic"
    work = directory / "work"; work.mkdir(parents=True)
    report = critic_report(work)
    research._check_report(report, research.CRITIC_SCHEMA, work, actor_report=actor)
    path = directory / "result.json"
    path.write_text(json.dumps({"status": "completed", "report": report}))
    (directory / "input.json").write_text(json.dumps({"actor_report": actor, "requirements": {}}))
    return actor_path, path


def test_existing_feedback_starts_with_revision_and_is_finally_reviewed(tmp_path, sdk):
    actor, critic = write_seed_pair(tmp_path)
    critic_hash = research._sha(critic)
    sdk.mode = "resume_feedback"
    result = run(tmp_path, initial_actor_result=actor, initial_critic_result=critic, max_iterations=1)
    assert result["status"] == "completed" and result["review_status"] == "supported"
    assert [p["role"] for p in result["phases"]] == ["actor", "critic"]
    assert sdk.created[0].payload["required_resolution_ids"] == ["F1"]
    assert sdk.created[1].payload["actor_report"]["claims"][0]["statement"] == "12 of 16 genes are higher."
    assert result["total_cost_usd"] == pytest.approx(.2)
    assert research._sha(critic) == critic_hash


def test_existing_feedback_must_review_exact_seed_actor(tmp_path, sdk):
    actor, critic = write_seed_pair(tmp_path)
    path = critic.parent / "input.json"
    payload = json.loads(path.read_text())
    payload["actor_report"]["claims"][0]["statement"] = "A different report."
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="different actor report"):
        run(tmp_path, initial_actor_result=actor, initial_critic_result=critic)
    assert not sdk.created
