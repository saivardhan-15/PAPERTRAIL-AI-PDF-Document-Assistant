from abc import ABC, abstractmethod

from app.llm.schemas import GenerationRequest, GenerationResponse


class ProviderError(RuntimeError):
    def __init__(
        self,
        provider: str,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.error_code = error_code
        self.retry_after_seconds = retry_after_seconds


class ProviderConfigurationError(ProviderError):
    pass


class ProviderSelectionError(ProviderError):
    pass


class InvalidProviderResponseError(ProviderError):
    pass


class LLMProvider(ABC):
    provider_id: str
    model_name: str

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResponse:
        raise NotImplementedError
