from time import perf_counter
from typing import Any

from google import genai
from google.genai import types

from app.llm.base import InvalidProviderResponseError, LLMProvider, ProviderError
from app.llm.prompts import build_gemini_prompt
from app.llm.schemas import GenerationRequest, GenerationResponse, TokenUsage


class GeminiProvider(LLMProvider):
    provider_id = "gemini"

    def __init__(
        self,
        api_key: str,
        model_name: str,
        timeout_seconds: float = 60.0,
        client: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self._timeout_seconds = timeout_seconds
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                api_version="v1beta",
                timeout=max(1, int(timeout_seconds * 1000)),
            ),
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        prompt = build_gemini_prompt(request)
        config: dict[str, Any] = {
            "temperature": request.temperature,
            "max_output_tokens": request.max_output_tokens,
        }

        if request.response_format == "json":
            if request.response_schema is None:
                raise InvalidProviderResponseError(
                    self.provider_id,
                    "A response schema is required for JSON output.",
                    error_code="missing_response_schema",
                )
            config["response_mime_type"] = "application/json"
            config["response_schema"] = dict(request.response_schema)

        started = perf_counter()
        try:
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(**config),
            )
        except Exception as exc:
            status_code = self._get_status_code(exc)
            error_code = getattr(exc, "status", None)
            retry_after = getattr(exc, "retry_after_seconds", None)
            raise ProviderError(
                self.provider_id,
                "The Gemini request could not be completed.",
                status_code=status_code,
                error_code=str(error_code) if error_code else None,
                retry_after_seconds=retry_after
                if isinstance(retry_after, (int, float))
                else None,
            ) from exc

        elapsed_ms = (perf_counter() - started) * 1000
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise InvalidProviderResponseError(
                self.provider_id,
                "Gemini returned an empty response.",
                status_code=502,
                error_code="empty_response",
            )

        return GenerationResponse(
            text=text,
            provider=self.provider_id,
            model=self.model_name,
            response_time_ms=elapsed_ms,
            usage=self._read_usage(getattr(response, "usage_metadata", None)),
            metadata=self._read_metadata(response),
        )

    @staticmethod
    def _get_status_code(error: Exception) -> int | None:
        for attribute in ("code", "status_code"):
            value = getattr(error, attribute, None)
            if isinstance(value, int):
                return value
        return None

    @staticmethod
    def _read_usage(usage_metadata: Any | None) -> TokenUsage | None:
        if usage_metadata is None:
            return None

        def optional_count(attribute: str) -> int | None:
            value = getattr(usage_metadata, attribute, None)
            return value if isinstance(value, int) else None

        return TokenUsage(
            input_tokens=optional_count("prompt_token_count"),
            output_tokens=optional_count("candidates_token_count"),
            total_tokens=optional_count("total_token_count"),
        )

    @staticmethod
    def _read_metadata(response: Any) -> dict[str, Any]:
        model_version = getattr(response, "model_version", None)
        return {"model_version": model_version} if model_version else {}
