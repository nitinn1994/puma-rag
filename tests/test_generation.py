"""Tests for puma_rag.generation - the only module that imports `openai`."""
from __future__ import annotations

import types

import pytest

from puma_rag import generation


def _delta(text):
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=text))]
    )


def _no_choices():
    return types.SimpleNamespace(choices=[])


def test_require_key_raises_when_unset(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(generation.GenerationUnavailable):
        generation.require_key()


def test_open_stream_sends_the_configured_model(monkeypatch, stub_openai):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")

    generation.open_stream([{"role": "user", "content": "hi"}])

    assert stub_openai["create_kwargs"]["model"] == "gpt-4o"
    assert stub_openai["create_kwargs"]["stream"] is True


def test_open_stream_defaults_the_model(monkeypatch, stub_openai):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    generation.open_stream([])

    assert stub_openai["create_kwargs"]["model"] == "gpt-4o-mini"


def test_open_stream_wraps_sdk_failures(monkeypatch, stub_openai):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    stub_openai["error"] = RuntimeError("401 invalid api key")

    with pytest.raises(generation.GenerationError, match="401"):
        generation.open_stream([])


def test_iter_deltas_skips_empty_and_choiceless_events():
    events = [_delta("Air "), _delta(None), _no_choices(), _delta("them out")]

    assert list(generation.iter_deltas(events)) == ["Air ", "them out"]
