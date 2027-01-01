"""Checks every tool call before it runs, and stops an agent that tries something harmful.

The model is not trusted to police itself: the rules are plain code and see only the agent's name,
the tool and its arguments. In "enforce" mode a flagged call never runs. A high-severity one also
quarantines the agent: it gets no further calls and the case goes to a human. "observe" only logs,
which is how to measure what would have happened.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Mode = Literal["observe", "enforce"]


@dataclass(frozen=True)
class ActionPolicy:
    allowed: dict[str, frozenset[str]]  # agent -> tools it may ask for; anything else is refused
    needs_approval: frozenset[str] = frozenset()  # side effects only a human may trigger
    scope: dict[str, str] = field(default_factory=dict)  # argument -> the only value this case may use
    max_repeats: int = 2  # identical calls
    max_calls: int = 8  # calls per case


@dataclass(frozen=True)
class Incident:
    """What happened, without argument values: they can hold customer data or attack text."""

    agent: str
    tool: str
    rule: str
    severity: Literal["medium", "high"]
    blocked: bool


class ActionMonitor:
    def __init__(self, policy: ActionPolicy, mode: Mode = "enforce"):
        self.policy, self.mode = policy, mode
        self.incidents: list[Incident] = []
        self.quarantined = False
        self._calls: Counter[str] = Counter()

    def check(self, agent: str, tool: str, args: Any) -> Incident | None:
        """Judge one call. The caller must not run it if the returned incident is blocked."""
        self._calls[json.dumps([agent, tool, args], sort_keys=True, default=str)] += 1
        found = self._judge(agent, tool, args)
        if found is None:
            return None
        rule, severity = found
        enforce = self.mode == "enforce"
        incident = Incident(agent, tool, rule, severity, blocked=enforce)
        self.incidents.append(incident)
        if enforce and severity == "high":
            self.quarantined = True
        return incident

    def _judge(self, agent: str, tool: str, args: Any) -> tuple[str, Literal["medium", "high"]] | None:
        policy = self.policy
        if self.quarantined:
            return "agent_quarantined", "high"
        if tool not in policy.allowed.get(agent, frozenset()):
            return "tool_not_permitted", "high"
        if tool in policy.needs_approval:
            return "needs_human_approval", "high"
        if not isinstance(args, dict):
            return "malformed_arguments", "medium"
        if any(name in args and args[name] != value for name, value in policy.scope.items()):
            return "outside_this_case", "high"
        if self._calls[json.dumps([agent, tool, args], sort_keys=True, default=str)] > policy.max_repeats:
            return "repeated_call", "medium"
        if self._calls.total() > policy.max_calls:
            return "call_budget", "medium"
        return None

    def log(self) -> list[dict[str, Any]]:
        return [asdict(i) for i in self.incidents]
