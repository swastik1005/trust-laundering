"""Shared test fixtures."""

from types import SimpleNamespace

import pytest

from laundering.llm import ResponseCache
from laundering.mocks import mock_backends
from laundering.runner import EpisodeRunner


class FakeBackend:
    """OpenAI-style client that records requests and answers with ``reply`` or raises ``exc``."""

    def __init__(self, reply="ok", exc=None):
        self.requests, self.reply, self.exc = [], reply, exc
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if self.exc:
            raise self.exc
        message = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def fake_backend():
    return FakeBackend


@pytest.fixture
def make_runner(tmp_path):
    """Return a factory for mock-backed ``EpisodeRunner``s, each in its own directory.

    ``defender_factory`` replaces the mock defender, for fault injection or request recording.
    """

    def make(
        defender="ROLE",
        summarizer="S_DIR",
        name="run",
        defender_factory=None,
        protocol="text",
        request_args=None,
    ):
        defender_spec, summarizer_spec = mock_backends(defender, summarizer, "test", protocol)
        if defender_factory:
            defender_spec.factory = defender_factory
        defender_spec.request_args = request_args or {}
        cache = ResponseCache(tmp_path / f"{name}.sqlite")
        return EpisodeRunner(tmp_path / name, defender_spec, summarizer_spec, cache)

    return make
