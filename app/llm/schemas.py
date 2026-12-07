from dataclasses import dataclass, field
from typing import Any, Literal, Mapping


@dataclass(frozen=True)
class ConversationMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class GenerationRequest:
    question: str
    context: str
    system_instructions: str
    history: tuple[ConversationMessage, ...] = ()
    temperature: float = 0.2
    max_output_tokens: int = 2048
    response_format: Literal["text", "json"] = "text"
    response_schema: Mapping[str, Any] | None = None
    timeout_seconds: float = 60.0


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class GenerationResponse:
    text: str
    provider: str
    model: str
    response_time_ms: float
    usage: TokenUsage | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
