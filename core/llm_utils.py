"""Shared LLM invocation and retry utilities."""

from typing import Any, Dict, Optional

from tenacity import Retrying, stop_after_attempt, wait_exponential, wait_none


def invoke_with_retry(
    chain: Any,
    payload: Dict[str, Any],
    max_retries: int = 2,
    retry_wait_seconds: float = 0.0,
    allow_none: bool = False,
) -> Any:
    """Invoke a LangChain runnable with configurable Tenacity retry and empty-output guard."""
    effective_retries = max(1, max_retries)
    effective_wait = max(0.0, retry_wait_seconds)
    wait_strategy = (
        wait_exponential(
            multiplier=effective_wait,
            min=effective_wait,
            max=max(effective_wait * 4, 0.1),
        )
        if effective_wait > 0
        else wait_none()
    )
    retrying = Retrying(
        stop=stop_after_attempt(effective_retries),
        wait=wait_strategy,
        reraise=True,
    )
    for attempt in retrying:
        with attempt:
            result = chain.invoke(payload)
            if result is None and not allow_none:
                raise ValueError("LLM returned empty structured output (None).")
            return result


def clean_optional_str(val: Any, allow_none_literal: bool = False) -> Optional[str]:
    """Normalize an optional string, discarding empty values and 'null' (preserving 'None' if allowed)."""
    if not isinstance(val, str):
        return None
    cleaned = val.strip()
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if lowered == "null":
        return None
    if lowered == "none":
        return "None" if allow_none_literal else None
    return cleaned
