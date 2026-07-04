from __future__ import annotations

from typing import Any

from maintiq.settings import Settings


def langfuse_callbacks(settings: Settings) -> list[Any]:
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return []
    try:
        from langfuse.langchain import CallbackHandler
    except Exception:
        return []
    return [CallbackHandler()]
