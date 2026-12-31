"""End to end through real CrewAI with a scripted model: tools, trace tree, metrics, OTLP."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from crewai import BaseLLM
from crewai.events.types.llm_events import LLMCallType

from crewscope.cases import make_cases
from crewscope.crew import run_case
from crewscope.evaluate import make_records, read_jsonl, score
from crewscope.tracing import CrewTracer, make_provider

DUPLICATE = make_cases(3)[2]


class ScriptedLLM(BaseLLM):
    """Asks for both tools, lists the facts, then returns a decision."""

    fail: bool = False

    def supports_function_calling(self):
        return True

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None, **_):
        self._emit_call_started_event(messages=messages, from_task=from_task, from_agent=from_agent)
        if self.fail:
            self._emit_call_failed_event("customer said secret", from_task, from_agent)
            raise RuntimeError("model down")
        asked = isinstance(messages, list) and any(m.get("role") == "tool" for m in messages)
        if tools and not asked:
            args = json.dumps({"transaction_id": DUPLICATE.transaction.transaction_id})
            reply = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": args}}
                     for i, n in enumerate(("get_transaction", "find_duplicate_charges"))]
        elif tools:
            reply = "other_identical_charges: 1"
        else:
            reply = json.dumps({"decision": "refund", "rule": "P3", "checks": "P3 yes"})
        self._emit_call_completed_event(
            response=reply, call_type=LLMCallType.LLM_CALL, from_task=from_task,
            from_agent=from_agent, messages=messages,
            usage={"prompt_tokens": 100, "completion_tokens": 10})
        return reply


def traced(tmp_path, **kwargs):
    llm_args = {"fail": kwargs.pop("fail", False)}
    with CrewTracer(make_provider(tmp_path / "s.jsonl", kwargs.pop("otlp", None))):
        outcome = run_case(DUPLICATE, ScriptedLLM(model="scripted", **llm_args), **kwargs)
    return outcome, read_jsonl(tmp_path / "s.jsonl")


def test_one_connected_trace_with_calls_under_their_agent(tmp_path):
    outcome, spans = traced(tmp_path)
    assert outcome.decision == "refund" and outcome.duplicate_found
    by_id = {s["span_id"]: s for s in spans}
    assert [s["name"] for s in spans if s["parent_id"] is None] == ["crew dispute-crew"]
    assert len({s["trace_id"] for s in spans}) == 1
    calls = [s for s in spans if s["name"].startswith(("chat", "execute_tool"))]
    assert sum(s["name"].startswith("execute_tool") for s in calls) == 2
    assert all(by_id[s["parent_id"]]["name"].startswith("invoke_agent") for s in calls)
    for s in spans:
        if s["parent_id"]:
            parent = by_id[s["parent_id"]]
            assert parent["start_ns"] <= s["start_ns"] <= s["end_ns"] <= parent["end_ns"]


def test_metrics_and_score(tmp_path):
    outcome, spans = traced(tmp_path)
    record = make_records([DUPLICATE], [outcome], spans)[0]
    assert record["tool_calls"] == 2
    assert record["input_tokens"] == 100 * record["llm_calls"] > 0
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
    assert outcome.decision == "escalate" and "model down" in outcome.error
    assert any(s["status"] == "ERROR" and s["name"].startswith("chat") for s in spans)
    assert "secret" not in json.dumps(spans)


@pytest.fixture
def collector():
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            paths.append((self.path, int(self.headers["Content-Length"])))
            self.rfile.read(paths[-1][1])
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", paths
    server.shutdown()


def test_spans_are_sent_over_otlp(tmp_path, collector):
    url, paths = collector
    traced(tmp_path, otlp=url)
    assert paths and paths[0][0] == "/v1/traces" and paths[0][1] > 0
