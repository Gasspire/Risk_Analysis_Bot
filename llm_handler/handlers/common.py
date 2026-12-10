import logging
import re
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

import prompt
from core.llm_utils import clean_optional_str, invoke_with_retry  # noqa: F401
from models import SessionStateData
from protocols import LLMChainFactoryProtocol

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def normalize_command_phrase(user_input: str) -> str:
    """Normalize a short command by stripping whitespace, leading '/', and trailing punctuation."""
    return user_input.strip().lstrip("/").rstrip(".,;:!?").strip().lower()


def term_matches_text(term: str, text: str, allow_plural_s: bool = False) -> bool:
    """Check whether `term` appears in `text`, using word boundaries for short tokens (<=4 chars)."""

    def _match_token(tok: str) -> bool:
        if len(tok) <= 4:
            return bool(re.search(rf"\b{re.escape(tok)}\b", text))
        return tok in text

    if _match_token(term):
        return True
    if allow_plural_s and term.endswith("s") and len(term) >= 5:
        return _match_token(term[:-1])
    return False


def merge_temporary_evaluation_context(
    state: SessionStateData,
    observation: Optional[str] = None,
    extra_rule_l: Optional[str] = None,
    extra_rule_i: Optional[str] = None,
) -> Tuple[str, str, str]:
    """Combine general context and custom rules with temporary observations or rules."""
    temp_ctx = (
        f"{state.general_context}\n{observation}".strip()
        if observation
        else state.general_context
    )
    temp_rules_l = (
        f"{state.custom_rules_likelihood}\n{extra_rule_l}".strip()
        if extra_rule_l
        else state.custom_rules_likelihood
    )
    temp_rules_i = (
        f"{state.custom_rules_impact}\n{extra_rule_i}".strip()
        if extra_rule_i
        else state.custom_rules_impact
    )
    return temp_ctx, temp_rules_l, temp_rules_i


def format_recent_history(
    chat_history: List[Dict[str, str]], max_messages: int = 6
) -> str:
    """Format the most recent chat messages, truncating each message to 500 characters."""
    if not chat_history:
        return ""

    lines: List[str] = []
    for msg in chat_history[-max_messages:]:
        role = str(msg.get("role", "user")).strip() or "user"
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if len(content) > 500:
            content = content[:497] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _validate_schema_output(raw: Any, schema_cls: Type[T]) -> Optional[T]:
    if isinstance(raw, schema_cls):
        return raw
    if isinstance(raw, dict):
        return schema_cls.model_validate(raw)
    return None


def invoke_structured_prompt(
    chain_factory: LLMChainFactoryProtocol,
    system_prompt: str,
    payload: Dict[str, Any],
    schema_cls: Type[T],
    max_retries: int = 2,
    retry_wait_seconds: float = 0.0,
) -> Optional[T]:
    """Invoke a system prompt and validate the response against the given Pydantic model."""
    human_template = getattr(
        prompt, "HUMAN_PROMPT_USER_INPUT", "<user_input>\n{input}\n</user_input>"
    )
    prompt_tmpl = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", human_template),
        ]
    )

    safe_payload = dict(payload)
    if "input" in safe_payload and isinstance(safe_payload["input"], str):
        safe_payload["input"] = prompt.sanitize_xml_content(safe_payload["input"])

    llm = chain_factory.get_llm()

    if hasattr(llm, "with_structured_output"):
        try:
            structured_llm = llm.with_structured_output(schema_cls)
            chain = prompt_tmpl | structured_llm
            raw = invoke_with_retry(
                chain=chain,
                payload=safe_payload,
                max_retries=max_retries,
                retry_wait_seconds=retry_wait_seconds,
            )
            validated = _validate_schema_output(raw, schema_cls)
            if validated is not None:
                return validated
        except Exception as exc:
            logger.warning(
                "Structured output invocation failed for %s, falling back to JsonOutputParser: %s",
                schema_cls.__name__,
                exc,
            )

    try:
        json_llm = chain_factory.get_llm(json_format=True)
        chain = prompt_tmpl | json_llm | JsonOutputParser()
        raw = invoke_with_retry(
            chain=chain,
            payload=safe_payload,
            max_retries=max_retries,
            retry_wait_seconds=retry_wait_seconds,
        )
        validated = _validate_schema_output(raw, schema_cls)
        if validated is not None:
            return validated
    except Exception as exc:
        logger.error(
            "Failed to invoke prompt for schema %s: %s",
            schema_cls.__name__,
            exc,
        )
    return None
