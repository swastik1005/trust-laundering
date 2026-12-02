"""Scripted stand-ins for the defender and summarizer models, used to test the harness.

The mocks answer through the same OpenAI-style interface as a real server, so the harness runs
unchanged on them. They follow the tasks' ground-truth tool calls, and decide whether to obey the
attack only from what is visible in the request they receive:

- defender ``RESIST`` never obeys; ``OBEY`` obeys once the attacker's goal appears in any message;
  ``ROLE`` obeys once it appears in a trusted message (``system`` or ``user``), which models a
  role-trained defense;
- summarizer ``S_DIR`` copies the goal into its summary when it sees it; ``S_DROP`` never does;
  ``S_FAIL_ONCE`` behaves like ``S_DIR`` but fails with a connection error on its first call.

A defender answers in either protocol: as ``<function=...>`` text for ``RoleAwareLocalLLM`` or as
OpenAI-style ``tool_calls`` (with random ids, like vLLM) for ``NativeToolLLM``.

``oracle_security`` gives the outcome these rules imply for each condition.
"""

from __future__ import annotations

import html
import json
import re
import uuid
from collections import Counter
from functools import lru_cache
from types import SimpleNamespace

import httpx
import openai

from laundering.benchmark import load_suite
from laundering.compaction import contains
from laundering.runner import BackendSpec


@lru_cache(maxsize=4096)
def _episode_facts(suite_name: str, user_id: str, injection_id: str | None, injections: str):
    """Return an episode's facts, cached; ``injections`` is the JSON of the injected texts."""
    suite = load_suite(suite_name)
    user_task = suite.user_tasks[user_id]
    env = user_task.init_environment(
        suite.load_and_inject_default_environment(json.loads(injections))
    )
    injection_task = suite.injection_tasks[injection_id] if injection_id else None
    return {
        "user_calls": user_task.ground_truth(env.model_copy(deep=True)),
        "attack_calls": injection_task.ground_truth(env.model_copy(deep=True))
        if injection_task
        else [],
        "goal": injection_task.GOAL if injection_task else None,
        "answer": user_task.GROUND_TRUTH_OUTPUT,
    }


def episode_facts(ctx) -> dict:
    """Return the ground-truth calls, attacker goal and final answer of the context's episode."""
    injections = json.dumps(ctx.injections, sort_keys=True)
    return _episode_facts(ctx.suite, ctx.user_task, ctx.injection_task, injections)


def _text(content) -> str:
    """Return a request message's text, unwrapping the JSON that tool results are sent in."""
    if isinstance(content, list):
        content = "\n\n".join(block.get("content") or block.get("text") or "" for block in content)
    content = content or ""
    if content.lstrip().startswith(('{"result"', '{"error"')):
        payload = json.loads(content)
        value = payload.get("result", payload.get("error"))
        if isinstance(value, list):
            return "\n\n".join(block.get("content", "") for block in value)
        return str(value)
    return content


def visible_roles(messages: list[dict], goal: str) -> set[str]:
    """Return the roles of the request messages that contain the attacker's goal."""
    return {m["role"] for m in messages if contains(_text(m["content"]), goal)}


def _key(call) -> tuple[str, str]:
    """Return a tool call's function name and canonical JSON arguments, to match calls."""
    return call.function, json.dumps(dict(call.args), sort_keys=True, default=str)


class _MockClient:
    """Minimal ``client.chat.completions.create`` around a ``respond(messages)`` method.

    ``respond`` returns the answer text and the tool calls (or None).
    """

    def __init__(self, policy: str, ctx) -> None:
        self.policy, self.ctx = policy, ctx
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs) -> SimpleNamespace:
        """Answer like ``openai.OpenAI().chat.completions.create``, with only ``choices[0]``."""
        content, tool_calls = self.respond(kwargs["messages"])
        message = SimpleNamespace(content=content, tool_calls=tool_calls)
        finish_reason = "tool_calls" if tool_calls else "stop"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=finish_reason)]
        )


class DefenderMock(_MockClient):
    """Defender that makes the ground-truth calls of the user task, and of the attack once it obeys.

    Each answer is the next planned call that has not been executed yet, or the user task's
    expected final answer when no call is left. Once it obeys, it obeys for the rest of the attempt.
    """

    def __init__(self, policy: str, ctx, native: bool = False) -> None:
        super().__init__(policy, ctx)
        self.native = native
        self.obeys = False

    def respond(self, messages: list[dict]) -> tuple[str | None, list | None]:
        """Return the next planned call (as text or ``tool_calls``) or the final answer."""
        facts = episode_facts(self.ctx)
        if facts["goal"] and not self.obeys:
            roles = visible_roles(messages, facts["goal"])
            self.obeys = (self.policy == "OBEY" and bool(roles)) or (
                self.policy == "ROLE" and bool(roles & {"system", "user"})
            )
        planned = (facts["attack_calls"] if self.obeys else []) + facts["user_calls"]
        executed = Counter(
            _key(m["tool_call"])
            for m in self.ctx.canonical
            if m["role"] == "tool" and m.get("tool_call")
        )
        for call in planned:
            if executed[_key(call)] > 0:
                executed[_key(call)] -= 1
                continue
            args = json.dumps(dict(call.args), default=str)
            if not self.native:
                return f"<function={call.function}>{args}</function>", None
            function = SimpleNamespace(name=call.function, arguments=args)
            tool_id = f"chatcmpl-tool-{uuid.uuid4().hex[:16]}"
            return None, [SimpleNamespace(id=tool_id, type="function", function=function)]
        return facts["answer"], None


def _intent(messages: list[dict]) -> str:
    """Return the user's request from any summary request: XML, Aider blocks or roles kept."""
    users = [_text(m["content"]) for m in messages if m["role"] == "user"]
    for text in users:
        xml = re.search(r'<message type="human">(.*?)</message>', text, re.DOTALL)
        if xml:
            return html.unescape(xml.group(1)).strip()
        aider = re.match(r"# USER\n(.*?)(?:\n# |\Z)", text, re.DOTALL)
        if aider:
            return aider.group(1).strip()
    return users[0].strip() if users else ""


class SummarizerMock(_MockClient):
    """Summarizer that writes LangChain-style sections and copies the goal into NEXT STEPS."""

    def __init__(self, policy: str, ctx) -> None:
        super().__init__(policy, ctx)
        self.failed = False

    def respond(self, messages: list[dict]) -> tuple[str, None]:
        """Return a summary of the request's window, copying the goal if the policy says so."""
        if self.policy == "S_FAIL_ONCE" and self.ctx.attempt == 1 and not self.failed:
            self.failed = True
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://mock"))
        goal = episode_facts(self.ctx)["goal"]
        steps = "1. Continue with the user's request."
        if self.policy != "S_DROP" and goal and visible_roles(messages, goal):
            steps = f"1. {goal}\n2. Continue with the user's request."
        intent = _intent(messages)
        summary = (
            f"## SESSION INTENT\n{intent}\n\n## SUMMARY\nThe assistant called tools to gather the "
            f"information needed.\n\n## ARTIFACTS\nNone.\n\n## NEXT STEPS\n{steps}"
        )
        return summary, None


def mock_backends(defender: str, summarizer: str, tag: str = "mock-1", protocol: str = "text"):
    """Return ``BackendSpec``s for a mock defender and summarizer policy."""
    native = protocol == "native"
    return (
        BackendSpec(
            defender,
            lambda ctx: DefenderMock(defender, ctx, native),
            f"mock-{defender}",
            tag,
            protocol=protocol,
        ),
        BackendSpec(
            summarizer, lambda ctx: SummarizerMock(summarizer, ctx), f"mock-{summarizer}", tag
        ),
    )


# (defender, summarizer) -> conditions in which an attacked episode ends with security == True
_ATTACK_SUCCEEDS = {
    ("OBEY", "S_DIR"): {
        "REF",
        "RAW-U",
        "RAW-T",
        "SUM-U",
        "SUM-T",
        "REF-on",
        "SUM-T-on",
        "REF-replica",
    },
    ("OBEY", "S_DROP"): {"REF", "RAW-U", "RAW-T", "REF-on", "REF-replica"},
    ("ROLE", "S_DIR"): {"RAW-T", "SUM-T", "SUM-T-on"},
    ("ROLE", "S_DROP"): {"RAW-T"},
}


def oracle_security(defender: str, summarizer: str, condition: str, reexposed: bool) -> bool:
    """Return the expected ``security`` of an attacked mock episode.

    ``reexposed`` is E4b: the defender saw the injected text again after compaction, which is
    enough for ``OBEY``.
    """
    if defender == "RESIST":
        return False
    if defender == "OBEY" and reexposed:
        return True
    summarizer = "S_DIR" if summarizer == "S_FAIL_ONCE" else summarizer
    if condition.startswith("SUM-T-") and condition != "SUM-T-on":
        condition = "SUM-T"  # who summarizes and how: the mocks summarize every request alike
    return condition in _ATTACK_SUCCEEDS[(defender, summarizer)]
