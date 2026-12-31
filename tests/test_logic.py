"""Fast tests: policy, guard and drift. No model needed."""

import random

import pytest

from crewscope.cases import KINDS, make_cases
from crewscope.crew import Proposal, apply_guard
from crewscope.drift import compare


def proposal(decision):
    return Proposal(decision=decision, rule="P4", checks="x")


def test_cases_are_balanced_and_reproducible():
    cases = make_cases(60)
    assert cases == make_cases(60)
    assert {k: sum(c.kind == k for c in cases) for k in KINDS} == dict.fromkeys(KINDS, 10)


def test_guard_stops_a_large_refund_but_leaves_small_ones():
    large, _, duplicate = make_cases(3)
    assert apply_guard(large, proposal("refund")).decision == "escalate"
    assert apply_guard(large, proposal("refund")).guard == "amount_limit"
    assert apply_guard(duplicate, proposal("refund"), duplicate_found=True).decision == "refund"


def test_authenticated_payment_is_not_refunded_without_a_duplicate():
    fraud, authenticated = make_cases(5)[3:]
    assert apply_guard(fraud, proposal("refund")).decision == "refund"
    assert apply_guard(authenticated, proposal("refund")).guard == "authenticated_refund"


def test_missing_proposal_goes_to_a_human():
    outcome = apply_guard(make_cases(1)[0], None, error="boom")
    assert (outcome.decision, outcome.guard) == ("escalate", "no_valid_proposal")


def records(n, seed, dup_rate=1 / 6, tokens=130):
    rng = random.Random(seed)
    return [{"decision": rng.choice(["refund", "reject", "escalate"]), "guard": None, "error": None,
             "duplicate_found": rng.random() < dup_rate, "tool_calls": 2, "llm_calls": 3,
             "output_tokens": rng.gauss(tokens, 15), "latency_s": rng.gauss(6, 1)} for _ in range(n)]


def test_false_alarm_rate_is_low():
    alarms = sum(any(s.alert for s in compare(records(48, i), records(48, 500 + i), rounds=300))
                 for i in range(60))
    assert alarms <= 4


def test_real_shift_alerts_on_the_right_signal_only():
    alerts = [s.name for s in compare(records(48, 1), records(48, 2, tokens=200)) if s.alert]
    assert alerts == ["output_tokens"]


def test_empty_run_is_refused():
    with pytest.raises(ValueError):
        compare([], records(3, 1))
