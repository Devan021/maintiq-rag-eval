from __future__ import annotations

import re
from collections.abc import Iterable


def vector_literal(values: Iterable[float]) -> str:
    return "[" + ",".join(f"{value:.8f}" for value in values) + "]"


def compact_text(text: str, limit: int = 600) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def normalize_asset_id(asset_id: str | None) -> str | None:
    if not asset_id:
        return None
    normalized = asset_id.strip().upper()
    return normalized or None
