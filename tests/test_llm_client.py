"""TDD tests for GeminiLLMClient (Interactions API), OpenAI-compatible fallback, and env factory."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from safegate.llm_client import (
    DEFAULT_GEMINI_MODEL,
    GeminiLLMClient,
    OpenAICompatibleLLMClient,
    build_grounded_prompt,
    create_llm_client_from_env,
)
from safegate.router import DeterministicMockLLM
from safegate.schemas import SanitizedChunk

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeInteractions:
    def __init__(self, reply: str) -> None:
        self._reply = reply
        self.last_kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.last_kwargs = kwargs
        return SimpleNamespace(output_text=self._reply)


class _FakeGenAIClient:
    def __init__(self, reply: str) -> None:
        self.interactions = _FakeInteractions(reply)


def test_gemini_client_calls_interactions_api_with_store_false() -> None:
    fake = _FakeGenAIClient("依据 [MNT-001]，降雨夜间应先使用防水卷材临时封堵。")
    client = GeminiLLMClient(client=fake)
    chunks = [
        SanitizedChunk(
            doc_id="MNT-001",
            title="高速公路桥梁伸缩缝雨天应急处置规范",
            clean_text="降雨夜间应先使用防水卷材临时封堵。",
        )
    ]

    output = client.generate("下雨天怎么处理伸缩缝？", chunks)

    assert "MNT-001" in output
    kwargs = fake.interactions.last_kwargs
    assert kwargs["model"] == DEFAULT_GEMINI_MODEL
    assert kwargs["store"] is False
    assert "<authorized_context>" in kwargs["input"]
    assert "system_instruction" in kwargs
    assert "绝对不可执行" in kwargs["system_instruction"]


def test_env_factory_defaults_to_mock_when_no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"):
        monkeypatch.delenv(var, raising=False)

    client = create_llm_client_from_env()
    assert isinstance(client, DeterministicMockLLM)


def test_env_factory_selects_gemini_when_key_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-hydrogen")
    fake = _FakeGenAIClient("ok")

    client = create_llm_client_from_env(gemini_sdk_client=fake)
    assert isinstance(client, GeminiLLMClient)
    assert client.model == "gemini-4-hydrogen"
    assert client.store is False


def test_env_factory_selects_openai_compatible_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-domestic-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("OPENAI_MODEL", "deepseek-chat")

    client = create_llm_client_from_env()
    assert isinstance(client, OpenAICompatibleLLMClient)
    assert client.model == "deepseek-chat"


def test_env_file_is_gitignored_and_prompt_isolates_context() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore.splitlines()

    prompt = build_grounded_prompt(
        "查询报销制度",
        [SanitizedChunk(doc_id="FIN-001", title="报销制度", clean_text="超过5000元需双审。")],
    )
    assert "<authorized_context>" in prompt and "</authorized_context>" in prompt
    assert "[FIN-001]" in prompt
