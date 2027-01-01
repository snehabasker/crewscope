"""End to end through real Strands agents with a scripted model."""

import json

import pytest

pytest.importorskip("strands")
from strands.models import Model  # noqa: E402

from crewscope.cases import make_cases  # noqa: E402
from crewscope.evaluate import make_records, read_jsonl, score  # noqa: E402
from crewscope.strands_backend import make_model, run_case  # noqa: E402
from crewscope.tracing import make_provider  # noqa: E402

DUPLICATE = make_cases(3)[2]
PROPOSAL = {"checks": "P3 yes", "rule": "P3", "decision": "refund"}


class ScriptedModel(Model):
    """Asks for both tools, lists the facts, then fills in the proposal."""

    def __init__(self, fail=False):
        self.fail = fail

    def update_config(self, **_):
        pass

    def get_config(self):
        return {}

    async def structured_output(self, *_, **__):
        raise NotImplementedError
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **_):
        if self.fail:
            raise RuntimeError("customer said secret")
        names = [t["name"] for t in tool_specs or []]
        asked = any("toolResult" in block for m in messages for block in m["content"])
        args = {"transaction_id": DUPLICATE.transaction.transaction_id}
        calls = ([("Proposal", PROPOSAL)] if "Proposal" in names
                 else [] if asked else [(n, args) for n in names])
        yield {"messageStart": {"role": "assistant"}}
        for i, (name, value) in enumerate(calls):
            yield {"contentBlockStart": {"start": {"toolUse": {"name": name, "toolUseId": f"{name}{i}"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(value)}}}}
            yield {"contentBlockStop": {}}
        if not calls:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": "other_identical_charges: 1"}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use" if calls else "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 100, "outputTokens": 10, "totalTokens": 110},
                            "metrics": {"latencyMs": 1}}}


def traced(tmp_path, fail=False, **kwargs):
    provider = make_provider(tmp_path / "s.jsonl")
    outcome = run_case(DUPLICATE, ScriptedModel(fail), provider, "scripted", **kwargs)
    provider.shutdown()
    return outcome, read_jsonl(tmp_path / "s.jsonl")


def test_one_connected_trace_with_calls_under_their_agent(tmp_path):
    outcome, spans = traced(tmp_path)
    assert outcome.decision == "refund" and outcome.duplicate_found
    by_id = {s["span_id"]: s for s in spans}
    assert [s["name"] for s in spans if s["parent_id"] is None] == ["workflow dispute-strands"]
    assert len({s["trace_id"] for s in spans}) == 1
    calls = [s for s in spans if s["name"].startswith(("chat", "execute_tool"))]
    assert all(by_id[s["parent_id"]]["name"].startswith("invoke_agent") for s in calls)
    tools = sorted(s["name"] for s in calls if s["name"].startswith("execute_tool"))
    assert tools == ["execute_tool find_duplicate_charges", "execute_tool get_transaction"]


def test_same_metrics_as_the_crewai_version(tmp_path):
    outcome, spans = traced(tmp_path)
    record = make_records([DUPLICATE], [outcome], spans)[0]
    assert record["tool_calls"] == 2 and record["llm_calls"] == 3
    assert record["input_tokens"] == 300 and record["output_tokens"] == 30
    assert score([record])["model_accuracy"] == 1


def test_customer_text_is_not_in_the_trace(tmp_path):
    _, spans = traced(tmp_path)
    text = json.dumps(spans, ensure_ascii=False)
    assert DUPLICATE.message not in text and DUPLICATE.transaction.merchant not in text


def test_broken_tool_is_visible(tmp_path):
    outcome, _ = traced(tmp_path, broken_tool=True)
    assert outcome.duplicate_found is False


def test_model_failure_is_traced_and_goes_to_a_human(tmp_path):
    outcome, spans = traced(tmp_path, fail=True)
    assert outcome.decision == "escalate" and outcome.guard == "no_valid_proposal"
    assert any(s["status"] == "ERROR" and s["name"].startswith("chat") for s in spans)
    assert "secret" not in json.dumps(spans)


def test_unknown_provider_is_refused():
    with pytest.raises(ValueError):
        make_model("nope/model")
