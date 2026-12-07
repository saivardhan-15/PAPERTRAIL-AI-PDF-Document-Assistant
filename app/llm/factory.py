from app.config import GEMINI_API_KEY, GROQ_API_KEY
from app.llm.base import LLMProvider, ProviderConfigurationError, ProviderSelectionError
from app.llm.providers.gemini import GeminiProvider
from app.llm.providers.groq import GroqProvider
from app.llm.registry import validate_selection


def create_provider(
    provider_id: str,
    model: str | None = None,
    timeout_seconds: float = 60.0,
) -> LLMProvider:
    selected_model = validate_selection(provider_id, model)

    if provider_id == "gemini":
        if not GEMINI_API_KEY:
            raise ProviderConfigurationError(
                provider_id,
                "Google Gemini is not configured. Add GEMINI_API_KEY to your local environment.",
                status_code=503,
                error_code="provider_not_configured",
            )
        return GeminiProvider(
            api_key=GEMINI_API_KEY,
            model_name=selected_model,
            timeout_seconds=timeout_seconds,
        )

    if provider_id == "groq":
        if not GROQ_API_KEY:
            raise ProviderConfigurationError(
                provider_id,
                "Groq is not configured. Add GROQ_API_KEY to your local environment.",
                status_code=503,
                error_code="provider_not_configured",
            )
        return GroqProvider(api_key=GROQ_API_KEY, model_name=selected_model)

    raise ProviderSelectionError(
        provider_id,
        "The requested AI provider is not available.",
        status_code=400,
        error_code="unsupported_provider",
    )
