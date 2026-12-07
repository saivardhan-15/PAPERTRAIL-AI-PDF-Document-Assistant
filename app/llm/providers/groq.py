from app.llm.providers.openai_compatible import OpenAICompatibleProvider


class GroqProvider(OpenAICompatibleProvider):
    def __init__(self, api_key: str, model_name: str) -> None:
        super().__init__(
            provider_id="groq",
            model_name=model_name,
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )
