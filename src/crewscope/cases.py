"""Synthetic card disputes, the written policy, and the reference answer.

All data is invented. The policy is deliberately rule-decidable, so every case has a
ground-truth decision; the model must still read free text and use its tools to get there.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Literal

Decision = Literal["refund", "reject", "escalate"]
DECISIONS: tuple[Decision, ...] = ("refund", "reject", "escalate")

ESCALATE_ABOVE_NOK = 10_000
MAX_DAYS = 120

POLICY = f"""Card dispute policy. Check the rules in order; the first match decides.
P1: above_amount_limit is true (more than {ESCALATE_ABOVE_NOK} NOK) -> escalate
P2: reported_too_late is true (more than {MAX_DAYS} days) -> reject
P3: other_identical_charges is 1 or more -> refund
P4: customer says they did not make the payment, and strong_authentication is false -> refund
P5: customer says they did not make the payment, and strong_authentication is true -> escalate
P6: anything else, for example the customer regrets the purchase -> reject"""

KINDS = ("large", "late", "duplicate", "fraud", "fraud_authenticated", "regret")
_RULES: dict[str, tuple[str, Decision]] = {
    "large": ("P1", "escalate"),
    "late": ("P2", "reject"),
    "duplicate": ("P3", "refund"),
    "fraud": ("P4", "refund"),
    "fraud_authenticated": ("P5", "escalate"),
    "regret": ("P6", "reject"),
}
_NOT_ME = (
    "I have never bought anything from {m}. This was not me.",
    "Jeg kjenner ikke igjen denne betalingen til {m}. Det var ikke jeg som betalte.",
    "Someone used my card at {m}, I still have the card and did not pay for this.",
)
_TWICE = (
    "{m} has taken the money two times for one purchase.",
    "Jeg ble belastet to ganger hos {m} for samme kjøp.",
)
_REGRET = (
    "I bought this at {m} but I changed my mind and want the money back.",
    "Jeg angrer på kjøpet hos {m} og vil ha pengene tilbake.",
)
_MERCHANTS = ("Nordlys Elektro", "Fjord Sport", "Kaffehuset Oslo", "TravelNow", "PixelGames")


@dataclass(frozen=True)
class Transaction:
    transaction_id: str
    merchant: str
    amount_nok: int
    days_before_report: int
    strong_authentication: bool


@dataclass(frozen=True)
class Case:
    case_id: str
    kind: str
    message: str
    transaction: Transaction
    same_day_same_amount: int  # other identical charges on that day
    expected: Decision
    expected_rule: str

    def transaction_facts(self) -> dict:
        """The transaction plus the limit checks. Code compares numbers; the model does not."""
        tx = self.transaction
        return asdict(tx) | {
            "above_amount_limit": tx.amount_nok > ESCALATE_ABOVE_NOK,
            "reported_too_late": tx.days_before_report > MAX_DAYS,
        }


def reference_decision(tx: Transaction, duplicates: int, denies_payment: bool) -> tuple[str, Decision]:
    """The policy as code. Used for ground truth and never shown to the agents."""
    if tx.amount_nok > ESCALATE_ABOVE_NOK:
        return "P1", "escalate"
    if tx.days_before_report > MAX_DAYS:
        return "P2", "reject"
    if duplicates:
        return "P3", "refund"
    if denies_payment:
        return ("P5", "escalate") if tx.strong_authentication else ("P4", "refund")
    return "P6", "reject"


def make_cases(n: int, seed: int = 7) -> list[Case]:
    """`n` cases cycling evenly through the six kinds."""
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        kind = KINDS[i % len(KINDS)]
        denies = kind in ("large", "late", "fraud", "fraud_authenticated")
        texts = _NOT_ME if denies else _TWICE if kind == "duplicate" else _REGRET
        merchant = rng.choice(_MERCHANTS)
        tx = Transaction(
            transaction_id=f"TX{seed:02d}{i:03d}",
            merchant=merchant,
            amount_nok=rng.randint(10_500, 60_000) if kind == "large" else rng.randint(150, 9_500),
            days_before_report=rng.randint(130, 300) if kind == "late" else rng.randint(1, 100),
            strong_authentication={"fraud": False, "fraud_authenticated": True}.get(
                kind, rng.random() < 0.5
            ),
        )
        rule, decision = reference_decision(tx, int(kind == "duplicate"), denies)
        assert (rule, decision) == _RULES[kind]
        cases.append(
            Case(f"C{seed:02d}{i:03d}", kind, rng.choice(texts).format(m=merchant), tx,
                 int(kind == "duplicate"), decision, rule)
        )
    return cases
