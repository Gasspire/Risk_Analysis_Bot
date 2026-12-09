"""Contracts and request payload for IntentType conversational handlers."""

from dataclasses import dataclass, field
from typing import Any, Dict, Protocol, Tuple, runtime_checkable

from models import SessionStateData


@dataclass(frozen=True)
class IntentRequest:
    """Normalized request passed to every IntentHandler implementation."""

    user_input: str
    state: SessionStateData
    entities: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class IntentHandler(Protocol):
    """Unified OCP/ISP contract for handling a single conversational intent."""

    def handle(self, request: IntentRequest) -> Tuple[str, SessionStateData]: ...
