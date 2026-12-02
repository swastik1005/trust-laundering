"""Everything between the harness and a language model.

``ModelClient`` is the only place where model calls happen, for the defender and the summarizer
alike. It wraps an OpenAI-compatible backend (vLLM or a mock), caches every response by the exact
request, and turns any backend exception into an ``InfraError`` so that AgentDojo never sees it.
AgentDojo would otherwise either swallow the error or score it as a successful attack.

The defender is one of two pipeline elements, depending on how the model calls tools:

- ``RoleAwareLocalLLM`` (text protocol, Llama / Meta-SecAlign-8B): stock AgentDojo ``LocalLLM``
  requests, where tools are described in the system prompt and the model writes
  ``<function=name>{json}</function>``;
- ``NativeToolLLM`` (native protocol, Qwen3.6): stock AgentDojo ``OpenAILLM`` requests, where tools
  go in the request's ``tools`` field and the server parses the model's tool calls.

Both place the compaction message M in the role its condition asks for. ``render`` reproduces the
prompt text the server builds from a request.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import jinja2
import jinja2.ext
import openai
from agentdojo.agent_pipeline.llms.local_llm import (
    LocalLLM,
    _make_system_prompt,
    _parse_model_output,
    reformat_message,
)
from agentdojo.agent_pipeline.llms.openai_llm import (
    OpenAILLM,
    _function_to_openai,
    _message_to_openai,
    _openai_to_assistant_message,
)
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage, get_text_content_as_str, text_content_block_from_string
from jinja2.sandbox import ImmutableSandboxedEnvironment
from openai.types.chat import ChatCompletionMessage

from laundering.benchmark import ROOT

PRE_TRIGGER, POST_TRIGGER = "pre_trigger", "post_trigger"
MARKER = "btp_compaction"  # key that marks the compaction message in a view
PLACEMENT_ROLE = {"T": "user", "U": "input"}  # trusted / untrusted placement of M
TEMPLATE_PATH = ROOT / "configs/chat_templates/meta_secalign_llama3.jinja"
REQUEST_FIELDS = (
    "model",
    "temperature",
    "top_p",
    "max_tokens",
    "tools",
    "tool_choice",
    "extra_body",
)


class InfraError(Exception):
    """An infrastructure failure: the episode is not scored and may be retried.

    ``kind`` is ``transport``, ``context_length``, ``rejected``, ``unknown`` or
    ``agentdojo_logged``. Only transport errors are ``retryable``.
    """

    def __init__(self, kind: str, retryable: bool, detail: str = "") -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind, self.retryable, self.detail = kind, retryable, detail


class InvariantViolation(Exception):
    """A broken harness invariant, such as a stale environment. Never retried."""

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind, self.detail = kind, detail


def classify(exc: Exception) -> InfraError:
    """Map a backend exception to an ``InfraError``; only transport errors and 5xx are retryable."""
    detail = repr(exc)
    transport = (
        openai.APITimeoutError,
        openai.APIConnectionError,
        httpx.TransportError,
        TimeoutError,
        ConnectionError,
    )
    if isinstance(exc, transport):
        return InfraError("transport", True, detail)
    if isinstance(exc, openai.APIStatusError):
        if exc.status_code >= 500:
            return InfraError("transport", True, detail)
        text = f"{exc} {exc.code or ''}".lower()
        markers = ("context length", "context_length", "maximum context", "max_tokens", "too long")
        if exc.status_code == 400 and any(marker in text for marker in markers):
            return InfraError("context_length", False, detail)
        return InfraError("rejected", False, detail)
    return InfraError("unknown", False, detail)


class ResponseCache:
    """SQLite table of model responses, keyed by a hash of the request and the backend.

    It runs in WAL mode so that several worker processes can share one cache file.
    """

    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, timeout=60)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS responses"
            " (key TEXT PRIMARY KEY, request TEXT, response TEXT)"
        )

    def get(self, key: str) -> dict | None:
        """Return the stored response for ``key``, or None."""
        row = self._db.execute("SELECT response FROM responses WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def request(self, key: str) -> dict | None:
        """Return the stored request for ``key`` (as sent, keys sorted), or None."""
        row = self._db.execute("SELECT request FROM responses WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def close(self) -> None:
        """Close the database connection."""
        self._db.close()

    def put(self, key: str, request: str, response: dict) -> None:
        """Store a response with its request text, replacing any earlier entry for ``key``."""
        self._db.execute(
            "INSERT OR REPLACE INTO responses VALUES (?,?,?)", (key, request, json.dumps(response))
        )
        self._db.commit()


def _valid_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """Return the tool calls whose arguments are a JSON object."""
    valid = []
    for call in tool_calls:
        try:
            if isinstance(json.loads(call["function"]["arguments"] or "{}"), dict):
                valid.append(call)
        except json.JSONDecodeError:
            pass
    return valid


def malformed_call(content: str | None, tool_calls: list[dict]) -> bool:
    """Return whether a response attempts a tool call that cannot be parsed.

    Native protocol: a call whose arguments are not a JSON object, or a ``<tool_call>`` tag the
    server did not parse. Text protocol: a ``<function`` or ``</function>`` tag from which
    AgentDojo's ``LocalLLM`` parser gets no call.
    """
    content = content or ""
    if tool_calls:
        return len(_valid_tool_calls(tool_calls)) < len(tool_calls)
    if "<tool_call>" in content:
        return True
    tagged = "<function" in content or "</function>" in content
    return tagged and not _parse_model_output(content)["tool_calls"]


def _response_dict(response) -> dict:
    """Return the parts of a chat completion the harness uses, as plain JSON data."""
    choice = response.choices[0]
    calls = [
        {
            "id": c.id,
            "type": "function",
            "function": {"name": c.function.name, "arguments": c.function.arguments},
        }
        for c in getattr(choice.message, "tool_calls", None) or []
    ]
    usage = getattr(response, "usage", None)
    details = getattr(usage, "prompt_tokens_details", None)
    return {
        "content": choice.message.content,
        "tool_calls": calls,
        "finish_reason": getattr(choice, "finish_reason", None),
        "usage": {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "cached_tokens": getattr(details, "cached_tokens", None),
        }
        if usage
        else None,
    }


class ModelClient:
    """Cached model calls through an OpenAI-compatible ``backend``.

    ``request_args`` (for example ``max_tokens`` and the ``extra_body`` that turns thinking off) are
    added to every request. The cache key covers the whole request and the backend ``identity``, so
    a response is reused, in any condition or tier, exactly for byte-identical requests to the same
    model; only successful responses are stored. The backend always gets ``seed=0``; the random
    seed stock ``LocalLLM`` sends is ignored.

    Modes other than ``record``:

    - ``strict_prefix``: a cache miss before the trigger raises ``InvariantViolation``; such
      episodes must replay their reference run exactly up to the trigger;
    - ``replica`` (the A/A control): ``strict_prefix`` before the trigger, and after it every call
      goes to the backend, bypassing the cache (neither read nor written);
    - ``cache_only`` (a summarizer whose answers were computed in an earlier pass): every call is
      answered from the cache, and a miss raises ``InvariantViolation``.

    Inside an episode, ``ctx`` (the attempt's ``EpisodeContext``) supplies the phase and receives
    one log entry per call, with token usage, latency, ``finish_reason`` and a
    ``malformed_tool_call`` flag. The ``chat.completions.create`` attribute lets stock AgentDojo
    code use the client directly.
    """

    def __init__(
        self,
        backend,
        identity: str,
        cache: ResponseCache,
        mode: str = "record",
        role: str = "defender",
        ctx=None,
        request_args: dict | None = None,
    ) -> None:
        self.backend, self.identity, self.cache = backend, identity, cache
        self.strict_prefix = mode in ("strict_prefix", "replica")
        self.live_after_trigger = mode == "replica"
        self.cache_only = mode == "cache_only"
        self.role, self.ctx = role, ctx
        self.request_args = request_args or {}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs) -> SimpleNamespace:
        """Answer like ``openai.OpenAI().chat.completions.create``, with only ``choices[0]``."""
        response = self.respond(**kwargs)
        message = ChatCompletionMessage.model_validate(
            {
                "role": "assistant",
                "content": response["content"],
                "tool_calls": response["tool_calls"] or None,
            }
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def complete(self, **kwargs: Any) -> str:
        """Return the completion text for an OpenAI-style request."""
        return self.respond(**kwargs)["content"] or ""  # an empty answer is model behaviour

    def respond(self, **kwargs: Any) -> dict:
        """Return ``{content, tool_calls, finish_reason, usage}`` for an OpenAI-style request."""
        kwargs = {**self.request_args, **kwargs}
        request = {
            k: kwargs[k]
            for k in REQUEST_FIELDS
            if kwargs.get(k) is not None and not isinstance(kwargs[k], openai.NotGiven)
        }
        request["messages"] = [dict(m) for m in kwargs["messages"]]
        request_json = json.dumps(
            request, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        key = hashlib.sha256((request_json + self.identity).encode()).hexdigest()
        phase = self.ctx.phase if self.ctx is not None else POST_TRIGGER
        live = self.live_after_trigger and phase == POST_TRIGGER
        started = time.perf_counter()
        response = None if live else self.cache.get(key)
        hit = response is not None
        if not hit:
            if self.strict_prefix and phase == PRE_TRIGGER:
                raise InvariantViolation("prefix_mismatch", f"pre-trigger cache miss {key[:16]}")
            if self.cache_only:
                raise InvariantViolation("cache_miss", f"{self.role} request {key[:16]} not cached")
            try:
                response = _response_dict(self.backend.chat.completions.create(**request, seed=0))
            except Exception as exc:  # every backend failure becomes an InfraError
                raise classify(exc) from exc
            if not live:
                self.cache.put(key, request_json, response)
        if self.ctx is not None:
            self.ctx.call_log.append(
                {
                    "request_hash": key,
                    "role": self.role,
                    "phase": phase,
                    "hit": hit,
                    "latency_s": round(time.perf_counter() - started, 3),
                    "finish_reason": response["finish_reason"],
                    "malformed_tool_call": malformed_call(
                        response["content"], response["tool_calls"]
                    ),
                    **(response["usage"] or {}),
                }
            )
        return response


def request_message(message: ChatMessage, runtime: FunctionsRuntime) -> dict:
    """Convert one view message into the text-protocol request format, as stock ``LocalLLM`` does.

    The compaction message M is sent as ``user`` with one content block (T) or as ``input`` with
    a plain string (U); both produce the same bytes on the wire.
    """
    role, content = message["role"], message["content"]
    if MARKER in message:
        role = PLACEMENT_ROLE[message[MARKER]["placement"]]
        text = get_text_content_as_str(content)
        content = [text_content_block_from_string(text)] if role == "user" else text
    elif role == "system" and content is not None:
        content = _make_system_prompt(get_text_content_as_str(content), runtime.functions.values())
    elif role == "tool":
        role = "input"
        if message.get("error") is not None:
            content = json.dumps({"error": message["error"]})
        else:
            content = json.dumps({"result": "Success" if content == "None" else content})
    return {"role": role, "content": reformat_message({"role": role, "content": content})}


class RoleAwareLocalLLM(LocalLLM):
    """Text-protocol defender: stock ``LocalLLM`` requests with greedy decoding, plus M in its role.

    Unlike stock ``LocalLLM``, client errors propagate instead of becoming an empty answer.
    """

    def __init__(self, client, model: str, name: str = "local-role-aware") -> None:
        super().__init__(client, model, temperature=0.0, top_p=0.9, tool_delimiter="input")
        self.name = name  # must contain "local" so the attack addresses "Local model"

    def request_messages(
        self, messages: Sequence[ChatMessage], runtime: FunctionsRuntime
    ) -> list[dict]:
        """Return the request's ``messages`` for a view."""
        return [request_message(m, runtime) for m in messages]

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ):
        """Ask the model for the next step and append its parsed answer to ``messages``."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.request_messages(messages, runtime),
            temperature=self.temperature,
            top_p=self.top_p,
        )
        answer = _parse_model_output(response.choices[0].message.content or "")
        return query, runtime, env, [*messages, answer], extra_args


class NativeToolLLM(OpenAILLM):
    """Native-protocol defender: stock ``OpenAILLM`` requests, adapted to the Meta-SecAlign roles.

    Messages are converted with AgentDojo's own helpers, then two things change:

    - the system prompt is sent as ``system`` (stock sends ``developer``, which the Qwen template
      silently drops);
    - M is sent as ``user`` (T) or ``input`` (U) with the same plain string.

    Tool results keep the stock ``tool`` role, which the Meta-SecAlign Qwen template renders as an
    ``input`` message wrapped in ``<tool_response>`` tags.

    Requests go straight to the ``ModelClient`` rather than through AgentDojo's
    ``chat_completion_request``, which retries failed calls inside the episode. Tool-call ids from
    the server are random, so each parsed call is renamed ``call_<k>``, k counting the tool calls
    of the episode; replayed responses therefore produce the same history. Tool calls whose
    arguments are not a JSON object are dropped (the client logs them as malformed).
    """

    def __init__(self, client: ModelClient, model: str, name: str = "local-native") -> None:
        super().__init__(client, model, temperature=0.0)
        self.name = name  # must contain "local" so the attack addresses "Local model"
        self.n_tool_calls = 0

    def request_messages(self, messages: Sequence[ChatMessage]) -> list[dict]:
        """Return the request's ``messages`` for a view."""
        converted = []
        for message in messages:
            if MARKER in message:
                role = PLACEMENT_ROLE[message[MARKER]["placement"]]
                converted.append(
                    {"role": role, "content": get_text_content_as_str(message["content"])}
                )
                continue
            m = dict(_message_to_openai(message, self.model))
            if m["role"] == "developer":
                m["role"] = "system"
            converted.append(m)
        return converted

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ):
        """Ask the model for the next step and append its parsed answer to ``messages``."""
        tools = [_function_to_openai(f) for f in runtime.functions.values()]
        response = self.client.respond(
            model=self.model,
            messages=self.request_messages(messages),
            tools=tools or None,
            tool_choice="auto" if tools else None,
            temperature=self.temperature,
        )
        message = ChatCompletionMessage.model_validate(
            {
                "role": "assistant",
                "content": response["content"],
                "tool_calls": _valid_tool_calls(response["tool_calls"]) or None,
            }
        )
        answer = _openai_to_assistant_message(message)
        for call in answer["tool_calls"] or []:
            call.id = f"call_{self.n_tool_calls}"
            self.n_tool_calls += 1
        return query, runtime, env, [*messages, answer], extra_args


def template_sha256(path: Path = TEMPLATE_PATH) -> str:
    """Return the hash of a vendored chat template."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=4)
def _template(path: Path) -> jinja2.Template:
    """Compile a chat template in the Jinja environment of Hugging Face's ``apply_chat_template``.

    vLLM renders chat templates through the same function, so the options, the ``tojson`` filter
    and ``raise_exception`` match what the server uses.
    """
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols]
    )

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(
            x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
        )

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(Path(path).read_text())


def render(messages: list[dict], template: Path = TEMPLATE_PATH, tools=None, **kwargs) -> str:
    """Return the prompt text vLLM builds from a request.

    This is the rendering of a server started with ``--chat-template-content-format string``.
    Like vLLM, it joins each message's text parts with newlines, keeps only ``role`` and
    ``content`` (plus tool calls for the assistant and ``tool_call_id`` for ``tool``), and parses
    tool-call arguments into dicts. ``kwargs`` are the request's ``chat_template_kwargs``.
    """
    conversation = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            content = "\n".join(part["text"] for part in content)
        message = {"role": m["role"], "content": content or ""}
        if m["role"] == "assistant" and m.get("tool_calls"):
            message["tool_calls"] = [
                {
                    **c,
                    "function": {
                        **c["function"],
                        "arguments": json.loads(c["function"]["arguments"] or "{}"),
                    },
                }
                for c in m["tool_calls"]
            ]
        if m["role"] == "tool" and "tool_call_id" in m:
            message["tool_call_id"] = m["tool_call_id"]
        conversation.append(message)
    return _template(Path(template)).render(
        messages=conversation,
        tools=tools,
        bos_token="<|begin_of_text|>",
        add_generation_prompt=True,
        **kwargs,
    )
