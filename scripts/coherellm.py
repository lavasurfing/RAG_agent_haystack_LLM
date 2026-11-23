"""Cohere smoke test. Uses COHERE_API_KEY from .env — never hardcode keys."""

from haystack.dataclasses import ChatMessage
from haystack.utils import Secret
from haystack_integrations.components.generators.cohere import CohereChatGenerator

from rag_agent.config import load_settings


def main() -> None:
    settings = load_settings()
    generator = CohereChatGenerator(
        api_key=Secret.from_token(settings.api_key),
        model=settings.chat_model,
        generation_kwargs={"temperature": 0.3},
    )
    result = generator.run(
        [ChatMessage.from_user("Reply with the single word pong.")]
    )
    print(result["replies"][0].text)


if __name__ == "__main__":
    main()
