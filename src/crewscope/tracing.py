"""Turn CrewAI events into OpenTelemetry spans.

CrewAI runs event handlers in a thread pool, so a "completed" handler can run before its
"started" handler. Instead of opening and closing spans live, we record events and build the
spans afterwards from CrewAI's own ids and timestamps.

Message and tool contents are not recorded: traces travel further than databases do, and
disputes contain personal data.
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

from crewai.events import crewai_event_bus
from crewai.events.types.agent_events import (
    AgentExecutionCompletedEvent, AgentExecutionErrorEvent, AgentExecutionStartedEvent)
from crewai.events.types.crew_events import (
    CrewKickoffCompletedEvent, CrewKickoffFailedEvent, CrewKickoffStartedEvent)
from crewai.events.types.flow_events import FlowStartedEvent, MethodExecutionStartedEvent
from crewai.events.types.llm_events import (
    LLMCallCompletedEvent, LLMCallFailedEvent, LLMCallStartedEvent)
from crewai.events.types.task_events import TaskCompletedEvent, TaskFailedEvent, TaskStartedEvent
from crewai.events.types.tool_usage_events import (
    ToolUsageErrorEvent, ToolUsageFinishedEvent, ToolUsageStartedEvent)
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult)
from opentelemetry.trace import Status, StatusCode

STARTS = (CrewKickoffStartedEvent, TaskStartedEvent, AgentExecutionStartedEvent,
          LLMCallStartedEvent, ToolUsageStartedEvent)
ENDS = (CrewKickoffCompletedEvent, TaskCompletedEvent, AgentExecutionCompletedEvent,
        LLMCallCompletedEvent, ToolUsageFinishedEvent)
FAILS = (CrewKickoffFailedEvent, TaskFailedEvent, AgentExecutionErrorEvent,
         LLMCallFailedEvent, ToolUsageErrorEvent)

# CrewAI runs each agent inside an internal flow. These get no span of their own; they are only
# followed so that LLM and tool calls attach to the agent that made them.
LINKS = (FlowStartedEvent, MethodExecutionStartedEvent)


class JsonlExporter(SpanExporter):
    """One JSON object per span, so a trace can be read without any server."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", encoding="utf-8")

    def export(self, spans: Any) -> SpanExportResult:
        for span in spans:
            self._file.write(json.dumps(span_to_dict(span)) + "\n")
        self._file.flush()
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self._file.close()


def span_to_dict(span: ReadableSpan) -> dict[str, Any]:
    return {
        "trace_id": format(span.context.trace_id, "032x"),
        "span_id": format(span.context.span_id, "016x"),
        "parent_id": format(span.parent.span_id, "016x") if span.parent else None,
        "name": span.name,
        "start_ns": span.start_time,
        "end_ns": span.end_time,
        "status": span.status.status_code.name,
        "attributes": dict(span.attributes or {}),
    }


def make_provider(jsonl: Path | None = None, otlp_endpoint: str | None = None) -> TracerProvider:
    provider = TracerProvider(resource=Resource.create({"service.name": "crewscope"}))
    if jsonl:
        provider.add_span_processor(SimpleSpanProcessor(JsonlExporter(jsonl)))
    if otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        url = otlp_endpoint.rstrip("/") + "/v1/traces"
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=url)))
    return provider


def _ns(event: Any) -> int:
    return int(event.timestamp.timestamp() * 1_000_000) * 1_000


def _usage(event: Any) -> dict[str, int]:
    usage = getattr(event, "usage", None) or {}
    pairs = {
        "gen_ai.usage.input_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
        "gen_ai.usage.output_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
    }
    return {k: int(v) for k, v in pairs.items() if v is not None}


def _describe(start: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(start, CrewKickoffStartedEvent):
        return f"crew {start.crew_name}", {
            "gen_ai.operation.name": "invoke_workflow",
            "crewscope.case_id": str((start.inputs or {}).get("case_id", "")),
        }
    if isinstance(start, TaskStartedEvent):
        name = getattr(start.task, "name", None) or start.task_name or "task"
        return f"task {name}", {"crewscope.task": name}
    if isinstance(start, AgentExecutionStartedEvent):
        role = start.agent_role or start.agent.role
        return f"invoke_agent {role}", {
            "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": role}
    if isinstance(start, LLMCallStartedEvent):
        return f"chat {start.model}", {
            "gen_ai.operation.name": "chat", "gen_ai.request.model": start.model or "unknown"}
    return f"execute_tool {start.tool_name}", {
        "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": start.tool_name}


class CrewTracer:
    """`with CrewTracer(provider) as t:` run crews; spans are written on exit."""

    def __init__(self, provider: TracerProvider):
        self._provider = provider
        self._tracer = provider.get_tracer("crewscope")
        self._events: list[Any] = []
        self._lock = threading.Lock()

    def record(self, source: Any, event: Any) -> None:
        with self._lock:
            self._events.append(event)

    def __enter__(self) -> CrewTracer:
        for kind in STARTS + ENDS + FAILS + LINKS:
            crewai_event_bus.register_handler(kind, self.record)
        return self

    def __exit__(self, *exc: Any) -> None:
        crewai_event_bus.flush()
        for kind in STARTS + ENDS + FAILS + LINKS:
            crewai_event_bus.off(kind, self.record)
        self.build_spans()
        self._provider.shutdown()

    def build_spans(self) -> None:
        with self._lock:
            events, self._events = self._events, []
        starts = {e.event_id: e for e in events if isinstance(e, STARTS)}
        ends = {e.started_event_id: e for e in events if isinstance(e, ENDS + FAILS)}
        links = {e.event_id: e.parent_event_id for e in events if isinstance(e, LINKS)}
        children: dict[str | None, list[Any]] = defaultdict(list)
        for event in starts.values():
            parent = event.parent_event_id
            while parent in links:
                parent = links[parent]
            children[parent if parent in starts else None].append(event)

        def build(start: Any, context: Any) -> int:
            name, attributes = _describe(start)
            span = self._tracer.start_span(
                name, context=context, start_time=_ns(start), attributes=attributes)
            inner = trace.set_span_in_context(span)
            nested = sorted(children[start.event_id], key=lambda e: e.timestamp)
            last = max([_ns(start), *(build(child, inner) for child in nested)])
            end = ends.get(start.event_id)
            if end is None:
                span.set_status(Status(StatusCode.ERROR, "no end event"))
            else:
                last = max(last, _ns(end))
                for key, value in _usage(end).items():
                    span.set_attribute(key, value)
                failure = getattr(end, "failure", None)
                if isinstance(end, FAILS) or failure:
                    # Error text can quote customer data, so record that it failed, not what it said.
                    span.set_attribute("error.type", type(end).__name__)
                    span.set_status(Status(StatusCode.ERROR))
            span.end(end_time=last)
            return last

        for root in sorted(children[None], key=lambda e: e.timestamp):
            build(root, trace.set_span_in_context(trace.INVALID_SPAN))
