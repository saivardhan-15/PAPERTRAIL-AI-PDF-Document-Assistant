from app.llm.factory import create_provider
from app.llm.schemas import GenerationRequest, GenerationResponse


class LLMRouter:
    def __init__(self) -> None:
        self._providers = {}

    def generate(
        self,
        request: GenerationRequest,
        provider_id: str = "gemini",
        model: str | None = None,
    ) -> GenerationResponse:
        cache_key = (provider_id, model, request.timeout_seconds)
        provider = self._providers.get(cache_key)
        if provider is None:
            provider = create_provider(
                provider_id,
                model,
                timeout_seconds=request.timeout_seconds,
            )
            self._providers[cache_key] = provider
        return provider.generate(request)
