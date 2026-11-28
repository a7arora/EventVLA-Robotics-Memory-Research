"""Helpers for persisting Gemini API token usage with DAgger annotations."""

from __future__ import annotations


def usage_metadata(response) -> dict | None:
    """Return the token counts needed to estimate API charges, if present."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    fields = (
        "prompt_token_count",
        "candidates_token_count",
        "thoughts_token_count",
        "total_token_count",
        "cached_content_token_count",
    )
    result = {}
    for name in fields:
        value = getattr(usage, name, None)
        if value is not None:
            result[name] = int(value)
    if not result:
        return None
    result["prompt_tokens_details"] = [
        {"modality": str(getattr(getattr(item, "modality", None), "value", getattr(item, "modality", None))),
         "token_count": getattr(item, "token_count", None)}
        for item in (getattr(usage, "prompt_tokens_details", None) or [])
    ]
    result["candidates_tokens_details"] = [
        {"modality": str(getattr(getattr(item, "modality", None), "value", getattr(item, "modality", None))),
         "token_count": getattr(item, "token_count", None)}
        for item in (getattr(usage, "candidates_tokens_details", None) or [])
    ]
    return result
