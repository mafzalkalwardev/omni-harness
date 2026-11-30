"""Unit tests for OpenAI-compatible base URL normalization."""

from harness.kimi_client import normalize_openai_base_url


def test_openrouter_host_gains_api_v1() -> None:
    assert normalize_openai_base_url("https://openrouter.ai") == "https://openrouter.ai/api/v1"
    assert normalize_openai_base_url("https://openrouter.ai/") == "https://openrouter.ai/api/v1"


def test_explicit_and_other_bases_are_preserved() -> None:
    assert (
        normalize_openai_base_url("https://openrouter.ai/api/v1") == "https://openrouter.ai/api/v1"
    )
    assert normalize_openai_base_url("https://api.moonshot.ai/v1/") == "https://api.moonshot.ai/v1"
    assert normalize_openai_base_url("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434/v1"
