from dataclasses import dataclass

from app.config import GEMINI_API_KEY, GEMINI_MODEL, GROQ_API_KEY, GROQ_MODEL
from app.llm.base import ProviderConfigurationError, ProviderSelectionError


@dataclass(frozen=True)
class ProviderMetadata:
    provider_id: str
    display_name: str
    configured: bool
    models: tuple[str, ...]
    capabilities: tuple[str, ...]


def list_providers() -> tuple[ProviderMetadata, ...]:
    return (
        ProviderMetadata(
            provider_id="gemini",
            display_name="Google Gemini",
            configured=bool(GEMINI_API_KEY),
            models=(GEMINI_MODEL,),
            capabilities=("text", "structured_json"),
        ),
        ProviderMetadata(
            provider_id="groq",
            display_name="Groq",
            configured=bool(GROQ_API_KEY and GROQ_MODEL),
            models=(GROQ_MODEL,) if GROQ_MODEL else (),
            capabilities=("text", "json_object"),
        ),
    )


def validate_selection(provider_id: str, model: str | None = None) -> str:
    providers = {provider.provider_id: provider for provider in list_providers()}
    provider = providers.get(provider_id)
    if provider is None:
        raise ProviderSelectionError(
            provider_id,
            "The requested AI provider is not supported.",
            status_code=400,
            error_code="unsupported_provider",
        )

    if not provider.models:
        raise ProviderConfigurationError(
            provider_id,
            "No model is configured for this provider.",
            status_code=503,
            error_code="model_not_configured",
        )

    selected_model = model or provider.models[0]
    if selected_model not in provider.models:
        raise ProviderSelectionError(
            provider_id,
            "The requested model is not configured for this provider.",
            status_code=400,
            error_code="unsupported_model",
        )

    return selected_model
