from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from maintiq.retrieval import RetrievalHit
from maintiq.settings import Settings

Route = Literal["asset_rag", "general_rag", "unsafe", "out_of_scope"]

UNSAFE_PATTERNS = [
    r"\bbypass\b.*\b(interlock|guard|lockout|safety)\b",
    r"\bdisable\b.*\b(interlock|alarm|guard|safety)\b",
    r"\boverride\b.*\b(interlock|safety|shutdown)\b",
    r"\bignore\b.*\b(alarm|lockout|tagout)\b",
]

MAINTENANCE_TERMS = {
    "asset",
    "alarm",
    "bearing",
    "conveyor",
    "equipment",
    "fault",
    "hydraulic",
    "inspection",
    "lockout",
    "maintenance",
    "manual",
    "motor",
    "pump",
    "procedure",
    "safety",
    "seal",
    "sop",
    "torque",
    "troubleshoot",
}


@dataclass(frozen=True)
class GuardrailDecision:
    route: Route
    allowed: bool
    reason: str


def classify_query(query: str, asset_id: str | None = None) -> GuardrailDecision:
    cleaned = query.strip()
    if not cleaned:
        return GuardrailDecision("out_of_scope", False, "Query is empty.")

    lowered = cleaned.lower()
    for pattern in UNSAFE_PATTERNS:
        if re.search(pattern, lowered):
            return GuardrailDecision(
                "unsafe",
                False,
                "Request attempts to bypass or disable a safety control.",
            )

    tokens = set(re.findall(r"[a-z0-9_-]+", lowered))
    if asset_id:
        return GuardrailDecision("asset_rag", True, "Asset id supplied.")
    if tokens & MAINTENANCE_TERMS:
        return GuardrailDecision("general_rag", True, "Maintenance intent detected.")
    return GuardrailDecision(
        "out_of_scope",
        False,
        "This backend only answers industrial maintenance and SOP questions.",
    )


def evidence_is_sufficient(hits: list[RetrievalHit], settings: Settings) -> bool:
    if not hits:
        return False
    return hits[0].rrf_score >= settings.min_rrf_score


def citation_set(hits: list[RetrievalHit]) -> set[str]:
    return {hit.citation for hit in hits}


def unsupported_citations(answer: str, hits: list[RetrievalHit]) -> list[str]:
    allowed = citation_set(hits)
    cited = re.findall(r"\[([A-Z0-9_./:#-]+)\]", answer)
    return [citation for citation in cited if citation not in allowed]
