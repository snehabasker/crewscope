"""Drift alerts that need no ground truth.

Each signal of a new run is compared with a baseline run by a permutation test: shuffle the two
runs together many times and count how often chance alone gives a gap this large. An alert needs
both a small p-value and a gap big enough to matter, so noise alone rarely wakes anyone up.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Any

ALPHA = 0.01
SHARES = ("decision",)  # compared as a distribution
RATES = ("guard", "duplicate_found", "error")  # share of cases where it is set
MEANS = ("tool_calls", "llm_calls", "output_tokens", "latency_s")
MIN_SHIFT = 0.10  # for shares and rates, in absolute terms
MIN_RELATIVE = 0.20  # for means


@dataclass(frozen=True)
class Signal:
    name: str
    baseline: str
    current: str
    gap: float
    p_value: float
    alert: bool


def _tvd(a: list, b: list) -> float:
    """Total variation distance: the share of cases that moved to another category."""
    ca, cb = Counter(a), Counter(b)
    return sum(abs(ca[k] / len(a) - cb[k] / len(b)) for k in ca.keys() | cb.keys()) / 2


def _mean_gap(a: list, b: list) -> float:
    return abs(sum(a) / len(a) - sum(b) / len(b))


def _p_value(a: list, b: list, stat: Any, rounds: int, seed: int) -> float:
    rng, pool, observed = random.Random(seed), a + b, stat(a, b)
    hits = 0
    for _ in range(rounds):
        rng.shuffle(pool)
        hits += stat(pool[: len(a)], pool[len(a):]) >= observed - 1e-12
    return (hits + 1) / (rounds + 1)


def compare(baseline: list[dict], current: list[dict], rounds: int = 5000, seed: int = 0) -> list[Signal]:
    if not baseline or not current:
        raise ValueError("both runs need at least one record")
    signals = []
    for name in SHARES + RATES + MEANS:
        if name in SHARES:
            a, b, stat = [r[name] for r in baseline], [r[name] for r in current], _tvd
        elif name in RATES:
            a, b = [float(bool(r[name])) for r in baseline], [float(bool(r[name])) for r in current]
            stat = _mean_gap
        else:
            a, b, stat = [r[name] for r in baseline], [r[name] for r in current], _mean_gap
        gap, p = stat(a, b), _p_value(a, b, stat, rounds, seed)
        if name in MEANS:
            base = sum(a) / len(a)
            gap = gap / base if base else float(gap > 0)
            large = gap >= MIN_RELATIVE
            shown = [f"{sum(x) / len(x):.2f}" for x in (a, b)]
        elif name in RATES:
            large = gap >= MIN_SHIFT
            shown = [f"{sum(x) / len(x):.0%}" for x in (a, b)]
        else:
            large = gap >= MIN_SHIFT
            shown = [" ".join(f"{k}:{v}" for k, v in sorted(Counter(x).items())) for x in (a, b)]
        signals.append(Signal(name, shown[0], shown[1], gap, p, bool(p < ALPHA and large)))
    return signals
