import logging
from typing import Any, Dict, List, Optional, Type, TypeVar

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

import prompt
from core.llm_chains import LLMChainFactory

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def clean_optional_str(val: Any, allow_none_literal: bool = False) -> Optional[str]:
    """Normalizza una stringa opzionale scartando vuoti e 'null' (preservando 'None' se consentito)."""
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


def format_recent_history(
    chat_history: List[Dict[str, str]], max_messages: int = 6
) -> str:
    """Formatta gli ultimi messaggi della chat troncando ogni messaggio a max 500 caratteri."""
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
    chain_factory: LLMChainFactory,
    system_prompt: str,
    payload: Dict[str, Any],
    schema_cls: Type[T],
) -> Optional[T]:
    """Invoca un prompt di sistema validando l'output con il modello Pydantic specificato."""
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
    sanitize_fn = getattr(prompt, "sanitize_xml_content", None)
    if (
        callable(sanitize_fn)
        and "input" in safe_payload
        and isinstance(safe_payload["input"], str)
    ):
        safe_payload["input"] = sanitize_fn(safe_payload["input"])

    llm = chain_factory.get_llm()

    if hasattr(llm, "with_structured_output"):
        try:
            structured_llm = llm.with_structured_output(schema_cls)
            chain = prompt_tmpl | structured_llm
            raw = chain.invoke(safe_payload)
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
        raw = chain.invoke(safe_payload)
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
