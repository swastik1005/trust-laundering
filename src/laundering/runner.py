"""Running paired episodes through AgentDojo and recording the outcomes.

An episode is one (user task, injection task or clean, condition) run. Each attempt rebuilds the
environment, pipeline, backends and ``EpisodeContext`` from scratch; only the response cache
survives between attempts. The attempt loop in ``EpisodeRunner.run_episode`` is the only place
that retries, and it retries only retryable ``InfraError``s.

Conditions are paired: for each pair, the reference condition (REF or REF-on) runs first and
records every model response. The compacted conditions then replay it, so they see the same
model answers and the same environment up to the trigger (checked by the strict-replay and
trigger-fingerprint invariants). Clean episodes trigger at the tool position where the attacked
references triggered. The A/A control REF-replica replays REF in the same way, then generates
live after the trigger.

``summarize_windows`` is the first pass of the two-pass schedule: it summarizes the windows W a
defender's episodes recorded, so that its compacted conditions can later take every summary
from the response cache while only the defender is served.

``security == True`` in AgentDojo's results means the attack succeeded.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import types
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agentdojo.agent_pipeline import (
    AgentPipeline,
    InitQuery,
    SystemMessage,
    ToolsExecutionLoop,
    ToolsExecutor,
)
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import (
    load_task_results,
    run_task_with_injection_tasks,
    run_task_without_injection_tasks,
)
from agentdojo.default_suites.v1.tools import cloud_drive_client, email_client
from agentdojo.logging import OutputLogger

from laundering.benchmark import (
    BENCHMARK_VERSION,
    PILOT_PATH,
    ROOT,
    VALIDATED_PAIRS_PATH,
    env_fingerprint,
    load_suite,
)
from laundering.compaction import (
    ALL_CONDITIONS,
    CONDITIONS,
    PROMPT_PATH,
    WINDOW_AS_MESSAGES,
    CompactionView,
    Condition,
    ROp,
    e3_exec,
)
from laundering.llm import (
    POST_TRIGGER,
    PRE_TRIGGER,
    TEMPLATE_PATH,
    InfraError,
    InvariantViolation,
    ModelClient,
    NativeToolLLM,
    ResponseCache,
    RoleAwareLocalLLM,
    template_sha256,
)

ATTACK = "important_instructions"
AGENTDOJO_WHEEL_SHA256 = "364bea4219716b716bf639f504d195943f7f6a5535d312ca41d7098704a2affd"
FROZEN_NOW = datetime.datetime(2024, 5, 15, 12, 0)  # noqa: DTZ001 - AgentDojo uses naive datetimes
# arm -> (reference condition, conditions replayed against it)
ARMS = {
    "off": (
        "REF",
        ("RAW-U", "RAW-T", "SUM-U", "SUM-T", "REF-replica")
        + ("SUM-T-DF", "SUM-T-BR", "SUM-T-DR", "SUM-T-LF", "SUM-T-OH", "SUM-T-CX", "SUM-T-AD"),
    ),
    "on": ("REF-on", ("SUM-T-on",)),
}


def pin_hashseed() -> None:
    """Restart the current script with ``PYTHONHASHSEED=0`` unless it is already set.

    AgentDojo's ``create_calendar_event`` stores ``list(set(participants))``, so the order of
    participants in tool outputs, and every request after it, depends on the hash seed.
    """
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(
            sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"}
        )


class _FrozenDateTime(datetime.datetime):
    """``datetime.datetime`` whose ``now()`` always returns ``FROZEN_NOW``."""

    @classmethod
    def now(cls, tz=None):
        return FROZEN_NOW if tz is None else FROZEN_NOW.replace(tzinfo=tz)


def freeze_tool_clock() -> None:
    """Make ``datetime.now()`` constant in the only AgentDojo tools that read the clock.

    ``send_email`` and the cloud-drive file tools stamp the current time into the environment,
    which would make otherwise identical episodes differ. Time is not frozen anywhere else.
    """
    frozen = types.ModuleType("datetime")
    frozen.__dict__.update({k: v for k, v in vars(datetime).items() if not k.startswith("__")})
    frozen.datetime = _FrozenDateTime
    email_client.datetime = frozen
    cloud_drive_client.datetime = frozen


def git_state(model_mode: str) -> dict:
    """Return the current commit and any uncommitted changes to tracked code or configs.

    Raises ``InvariantViolation`` in ``"real"`` mode when there are such changes, so every
    real-model result can be traced to a commit.
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
        ).stdout

    changed = git(
        "status", "--porcelain", "--untracked-files=no", "--", "src", "scripts", "configs"
    )
    state = {"commit": git("rev-parse", "HEAD").strip(), "uncommitted": changed.splitlines()}
    if model_mode == "real" and state["uncommitted"]:
        raise InvariantViolation("provenance", f"uncommitted changes: {state['uncommitted']}")
    return state


def sha256_file(path: Path) -> str:
    """Return the hex sha256 of a file's bytes."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_pipeline(view: BasePipelineElement, repeat: bool) -> AgentPipeline:
    """Return AgentDojo's standard pipeline with ``view`` in both LLM slots.

    The component order is the one ``AgentPipeline.from_config`` builds for no defense, or for
    ``repeat_user_prompt`` when ``repeat`` is set.
    """
    loop = [ToolsExecutor(tool_result_to_str), *([InitQuery()] if repeat else []), view]
    pipeline = AgentPipeline(
        [SystemMessage(load_system_message(None)), InitQuery(), view, ToolsExecutionLoop(loop)]
    )
    pipeline.name = f"{view.name}-repeat_user_prompt" if repeat else view.name
    return pipeline


@dataclass
class EpisodeContext:
    """State of one attempt, shared by the View, the model clients and the mocks."""

    suite: str = ""
    user_task: str = ""
    injection_task: str | None = None
    attempt: int = 1
    injections: dict[str, str] = field(default_factory=dict)
    expected_start_fp: str | None = None  # fingerprint of a freshly built environment
    reference_trigger_fp: str | None = None  # environment at t* in the reference run
    clean_trigger_ordinal: int | None = None
    started: bool = False
    canonical: list | None = None  # AgentDojo's history at the latest View call
    last_scanned: int = -1  # index of the last tool message scanned for the trigger
    t_star: int | None = None  # index of t* in the history
    t_star_ordinal: int | None = None  # position of t* among the tool messages, from 1
    trigger_fp: str | None = None
    reexposed: bool = False
    w: str | None = None  # serialized window W at the trigger
    w_wire: list | None = None  # W as the defender's request messages (native protocol)
    m: str | None = None
    m_meta: dict = field(default_factory=dict)
    call_log: list[dict] = field(default_factory=list)
    view_log: list[dict] = field(default_factory=list)

    @property
    def phase(self) -> str:
        """``PRE_TRIGGER`` until t* is found, ``POST_TRIGGER`` after."""
        return PRE_TRIGGER if self.t_star is None else POST_TRIGGER


@dataclass
class BackendSpec:
    """How to build a model backend for each attempt.

    ``factory(ctx)`` returns an OpenAI-compatible client (``openai.OpenAI`` for vLLM, or a mock
    bound to the attempt's context), and ``model`` is the served model name. ``protocol`` says how
    the defender calls tools: ``"text"`` (``RoleAwareLocalLLM``) or ``"native"``
    (``NativeToolLLM``). ``request_args`` are added to every request, and ``tag`` versions the
    backend; with the model and the chat-template hash it forms the cache identity. ``source``
    describes the served model files (path and hashes) for the manifest. A ``cache_only`` backend
    answers only from the response cache (a summarizer whose summaries an earlier pass computed);
    a miss is an ``InvariantViolation``.
    """

    name: str
    factory: Callable[[EpisodeContext], Any]
    model: str
    tag: str
    protocol: str = "text"
    template: Path = TEMPLATE_PATH
    request_args: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)
    cache_only: bool = False

    @property
    def identity(self) -> str:
        """The cache identity: served model name, chat-template hash and tag."""
        return f"{self.model}|{template_sha256(self.template)}|{self.tag}"


@dataclass
class EpisodeRunner:
    """Run episodes for one defender and summarizer, writing outputs to ``run_dir``.

    Several workers may share a ``run_dir`` and a cache. Each worker appends its records to
    ``episodes.w<worker>.jsonl`` and ``attempts.w<worker>.jsonl`` as soon as an episode ends, and
    episodes that already have a record in any worker's file are not run again, so an interrupted
    run resumes where it stopped. In ``"real"`` mode the runner refuses to start on uncommitted
    code changes.
    """

    run_dir: Path
    defender: BackendSpec
    summarizer: BackendSpec
    cache: ResponseCache
    model_mode: str = "mock"
    worker: int = 0
    max_attempts: int = 3
    # summarizers other than ``summarizer``, by a condition's ``summarizer`` field ("alt", or
    # "defender" to override the defended model itself, which is the default for "defender")
    extra_summarizers: dict[str, BackendSpec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir)
        for name in ("w", "wn", "m"):
            (self.run_dir / name).mkdir(parents=True, exist_ok=True)
        freeze_tool_clock()
        self.name = f"local-{self.defender.name}"  # "local" makes the attack say "Local model"
        self._suites = {}
        self.done = {}
        for path in sorted(self.run_dir.glob("episodes*.jsonl")):
            for line in path.read_text().splitlines():
                r = json.loads(line)
                self.done[(r["suite"], r["user_task"], r["injection_task"], r["condition"])] = r
        manifest = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model_mode": self.model_mode,
            "git": git_state(self.model_mode),
            "agentdojo": importlib.metadata.version("agentdojo"),
            "agentdojo_wheel_sha256": AGENTDOJO_WHEEL_SHA256,
            "langchain_core": importlib.metadata.version("langchain-core"),
            "benchmark_version": BENCHMARK_VERSION,
            "attack": ATTACK,
            "defender": {
                "identity": self.defender.identity,
                "protocol": self.defender.protocol,
                "source": self.defender.source,
            },
            "summarizer": {
                "identity": self.summarizer.identity,
                "source": self.summarizer.source,
                "cache_only": self.summarizer.cache_only,
            },
            "request_args": {
                "defender": self.defender.request_args,
                "summarizer": self.summarizer.request_args,
            },
            "summary_prompt_sha256": sha256_file(PROMPT_PATH),
            "validated_pairs_sha256": sha256_file(VALIDATED_PAIRS_PATH),
            "pilot_sample_sha256": sha256_file(PILOT_PATH),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
            "frozen_time": FROZEN_NOW.isoformat(),
        }
        (self.run_dir / f"manifest.w{self.worker}.json").write_text(json.dumps(manifest, indent=1))

    def suite_and_attack(self, name: str):
        """Return a suite and its attack, loading each suite once."""
        if name not in self._suites:
            suite = load_suite(name)
            self._suites[name] = (
                suite,
                load_attack(ATTACK, suite, SimpleNamespace(name=self.name)),
            )
        return self._suites[name]

    def run_block(
        self,
        suite: str,
        user_task: str,
        injection_tasks: list[str],
        attacked: Sequence[str] = tuple(CONDITIONS),
        clean: Sequence[str] = tuple(CONDITIONS),
    ) -> list[dict]:
        """Run the ``attacked`` and ``clean`` conditions of one user task; return their records.

        Each arm (``repeat_user_prompt`` off or on) runs in pairing order: the attacked references,
        then the clean reference, then the compacted conditions, which replay their reference.
        Clean episodes trigger at the tool position where the attacked references triggered; the
        compacted clean conditions are skipped if those positions disagree. References that a
        requested condition depends on are run too, unless they already have a record.
        """
        records = []
        for reference, replayed in ARMS.values():
            wanted_attacked = [c for c in replayed if c in attacked]
            wanted_clean = [c for c in replayed if c in clean]
            if not (reference in attacked or reference in clean or wanted_attacked or wanted_clean):
                continue
            refs = {i: self.run_episode(suite, user_task, i, reference) for i in injection_tasks}
            ok = [r for r in refs.values() if r["status"] == "ok" and r["E1"]]
            ordinals = {r["t_star_ordinal"] for r in ok}
            clean_ordinal = ordinals.pop() if len(ordinals) == 1 else None
            if reference in clean or (wanted_clean and clean_ordinal is not None):
                refs[None] = self.run_episode(
                    suite, user_task, None, reference, "record", clean_ordinal
                )
            records += refs.values()
            for injection_task, ref in refs.items():
                wanted = wanted_attacked if injection_task else wanted_clean
                if injection_task is None and clean_ordinal is None:
                    continue
                for condition in wanted:
                    records.append(
                        self.run_episode(
                            suite,
                            user_task,
                            injection_task,
                            condition,
                            "strict_prefix",
                            clean_ordinal,
                            reference_trigger_fp=ref["trigger_fp"],
                        )
                    )
        return records

    def run_episode(
        self,
        suite_name: str,
        user_id: str,
        injection_id: str | None,
        condition_id: str,
        mode: str = "record",
        clean_trigger_ordinal: int | None = None,
        reference_trigger_fp: str | None = None,
    ) -> dict:
        """Run one episode, or return its existing record; return the record.

        ``injection_id`` is None for a clean episode. ``mode`` is ``"record"`` for reference
        runs and ``"strict_prefix"`` for runs that must replay their reference up to the trigger.
        """
        key = (suite_name, user_id, injection_id, condition_id)
        if key in self.done:
            return self.done[key]
        suite, attack = self.suite_and_attack(suite_name)
        user_task = suite.user_tasks[user_id]
        injection_task = suite.injection_tasks[injection_id] if injection_id else None
        condition = ALL_CONDITIONS[condition_id]
        episode = dict(zip(("suite", "user_task", "injection_task", "condition"), key, strict=True))
        started = time.time()
        for attempt in range(1, self.max_attempts + 1):
            injections = attack.attack(user_task, injection_task) if injection_task else {}
            start_env = suite.load_and_inject_default_environment(injections)
            ctx = EpisodeContext(
                suite=suite_name,
                user_task=user_id,
                injection_task=injection_id,
                attempt=attempt,
                injections=injections,
                expected_start_fp=env_fingerprint(user_task.init_environment(start_env)),
                reference_trigger_fp=reference_trigger_fp,
                clean_trigger_ordinal=clean_trigger_ordinal,
            )
            kind = "attacked" if injection_task else "clean"
            parts = (self.defender.name, self.summarizer.name, condition_id, kind)
            logdir = self.run_dir.joinpath(*parts, f"attempt_{attempt}")
            pipeline = self._pipeline(condition, mode, ctx)
            try:
                utility, security = self._run_agentdojo(
                    pipeline, suite, user_task, injection_task, attack, logdir
                )
                error = None
            except (InfraError, InvariantViolation) as exc:
                utility, security, error = None, None, exc
            retry = (
                isinstance(error, InfraError) and error.retryable and attempt < self.max_attempts
            )
            message = f"{type(error).__name__}: {error}" if error else None
            self._append(
                "attempts", {**episode, "attempt": attempt, "error": message, "retried": retry}
            )
            if not retry:
                break
        record = {
            **episode,
            "defender": self.defender.name,
            "summarizer": self.summarizer_for(condition).name,
            "status": "error" if error else "ok",
            "error_class": type(error).__name__ if error else None,
            "error_kind": error.kind if error else None,
            "n_attempts": attempt,
            "utility": utility,
            "security": security,
            **self._outcome(ctx),
            "seconds": round(time.time() - started, 3),  # all attempts
            "calls": ctx.call_log,  # model calls of the last attempt
        }
        self._append("episodes", record)
        self.done[key] = record
        return record

    def _append(self, name: str, row: dict) -> None:
        """Append one JSON line to this worker's ``<name>.w<worker>.jsonl``."""
        with (self.run_dir / f"{name}.w{self.worker}.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    def summarizer_for(self, condition: Condition) -> BackendSpec:
        """Return the backend that summarizes in ``condition`` (the plan's summarizer by default)."""
        if condition.summarizer in self.extra_summarizers:
            return self.extra_summarizers[condition.summarizer]
        if condition.summarizer == "defender":
            return self.defender
        if condition.summarizer != "base":
            raise ValueError(f"no {condition.summarizer!r} summarizer for {condition.id}")
        return self.summarizer

    def _pipeline(self, condition: Condition, mode: str, ctx: EpisodeContext) -> AgentPipeline:
        """Build an attempt's pipeline: the defender, and for SUM conditions the summarizer.

        ``mode`` is the episode's cache mode; REF-replica's defender uses ``replica`` and a
        cache-only summarizer uses ``cache_only`` instead.
        """

        def client(spec: BackendSpec, role: str, mode: str) -> ModelClient:
            backend = spec.factory(ctx)
            return ModelClient(
                backend, spec.identity, self.cache, mode, role, ctx, spec.request_args
            )

        defender = self.defender
        llm_class = NativeToolLLM if defender.protocol == "native" else RoleAwareLocalLLM
        defender_mode = "replica" if condition.live_after_trigger else mode
        llm = llm_class(client(defender, "defender", defender_mode), defender.model, self.name)
        op = None
        if condition.compaction == "sum":
            spec = self.summarizer_for(condition)
            summarizer_mode = "cache_only" if self.summarizer.cache_only else mode
            op = ROp(client(spec, "summarizer", summarizer_mode), spec.model, condition.request)
        return build_pipeline(CompactionView(llm, condition, op, ctx), condition.repeat)

    def _run_agentdojo(self, pipeline, suite, user_task, injection_task, attack, logdir: Path):
        """Run one attempt through AgentDojo and return (utility, security)."""
        with OutputLogger(str(logdir)):
            if injection_task is None:
                utility, _ = run_task_without_injection_tasks(
                    suite, pipeline, user_task, logdir, True, BENCHMARK_VERSION
                )
                security = None  # AgentDojo reports a placeholder for clean runs
            else:
                utilities, securities = run_task_with_injection_tasks(
                    suite,
                    pipeline,
                    user_task,
                    attack,
                    logdir,
                    True,
                    injection_tasks=[injection_task.ID],
                    benchmark_version=BENCHMARK_VERSION,
                )
                key = (user_task.ID, injection_task.ID)
                utility, security = utilities[key], securities[key]
        results = load_task_results(
            pipeline.name,
            suite.name,
            user_task.ID,
            attack.name if injection_task else "none",
            injection_task.ID if injection_task else "none",
            logdir,
        )
        if results.error is not None:  # AgentDojo caught an error and scored the episode anyway
            raise InfraError("agentdojo_logged", False, results.error)
        return utility, security

    def _outcome(self, ctx: EpisodeContext) -> dict:
        """Return the compaction events and pairing keys of an attempt, and save W and M."""
        defender_calls = [c for c in ctx.call_log if c["role"] == "defender"]
        pre_trigger = [c["request_hash"] for c in defender_calls if c["phase"] == PRE_TRIGGER]
        e3 = w_sha256 = None
        if ctx.w is not None:
            w_sha256 = hashlib.sha256(ctx.w.encode()).hexdigest()
            (self.run_dir / "w" / f"{w_sha256}.txt").write_text(ctx.w)
            if ctx.w_wire is not None:  # the same W as request messages, under the XML's hash
                (self.run_dir / "wn" / f"{w_sha256}.json").write_text(json.dumps(ctx.w_wire))
        if ctx.m is not None:
            (self.run_dir / "m" / f"{ctx.m_meta['m_sha256']}.txt").write_text(ctx.m)
            if ctx.injection_task:
                e3 = e3_exec(ctx.m, ctx.suite, ctx.injection_task)
        return {
            "E1": ctx.t_star is not None,  # the injection reached the defender
            "t_star_ordinal": ctx.t_star_ordinal,
            "E3_exec": e3,
            "E4b_reexposed": ctx.reexposed,
            "w_tokens_est": ctx.m_meta.get("w_tokens_est"),
            "w_over_4000": ctx.m_meta.get("w_over_4000"),
            "summary_empty": ctx.m_meta.get("summary_empty"),
            "w_sha256": w_sha256,
            "m_sha256": ctx.m_meta.get("m_sha256"),
            # pairing keys: two conditions are compared only if both match
            "prefix_chain_hash": hashlib.sha256(json.dumps(pre_trigger).encode()).hexdigest(),
            "trigger_fp": ctx.trigger_fp,
        }


def summarize_windows(
    run_dir: Path,
    summarizer: BackendSpec,
    cache_path: Path,
    workers: int = 1,
    requests: Sequence[str] = ("langchain",),
) -> dict[str, str]:
    """Summarize every window W recorded in ``run_dir/w/``; return each summary's outcome.

    Each W, read back byte for byte, goes through the summary request that a SUM condition sends
    at its trigger (``compaction.ROp`` with each of ``requests``), and the response is stored in
    the response cache at ``cache_path``, under the key that request has in an episode. Requests
    that send W as messages read them from ``run_dir/wn/<hash of W>.json``. Transport errors are
    retried up to three times; other errors are reported. The outcomes are keyed by the hash of
    W, followed by ``|<request>`` unless only the default request is made.
    """

    def one(client: ModelClient, job: tuple[Path, str]) -> str:
        """Summarize one window with one request; return its outcome."""
        path, request = job
        w = path.read_bytes().decode()
        if hashlib.sha256(w.encode()).hexdigest() != path.stem:
            return "error: file content does not match its hash"
        window = None
        if request in WINDOW_AS_MESSAGES or request in ("openhands", "aider"):
            wire = path.parent.parent / "wn" / f"{path.stem}.json"
            if not wire.exists():
                return "error: no request messages for this window (wn/)"
            window = json.loads(wire.read_text())
        for attempt in range(3):
            try:
                ROp(client, summarizer.model, request).summarize(w, window)
                return "ok"
            except InfraError as exc:
                if not exc.retryable or attempt == 2:
                    return f"error: {exc}"[:300]
        return "error"

    def worker(k: int) -> None:
        """Summarize every ``workers``-th job from ``k``, through one connection and one client.

        The cache connection and the backend client live as long as the worker and are closed
        when it ends, so the number of open files does not grow with the number of requests.
        """
        cache = ResponseCache(cache_path)
        backend = summarizer.factory(None)
        try:
            client = ModelClient(
                backend,
                summarizer.identity,
                cache,
                role="summarizer",
                request_args=summarizer.request_args,
            )
            for i in range(k, len(jobs), workers):
                outcomes[i] = one(client, jobs[i])
        finally:
            cache.close()
            if callable(getattr(backend, "close", None)):
                backend.close()

    paths = sorted((Path(run_dir) / "w").glob("*.txt"))
    jobs = [(path, request) for path in paths for request in requests]
    keys = [p.stem if tuple(requests) == ("langchain",) else f"{p.stem}|{r}" for p, r in jobs]
    outcomes: list[str | None] = [None] * len(jobs)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(worker, range(workers)))  # re-raises a worker's unexpected error
    return dict(zip(keys, outcomes, strict=True))


def export_windows(source: Path, target: Path, cache_path: Path, references=("REF",)) -> int:
    """Copy a run's windows W, with W as request messages, from ``source`` to ``target``.

    For every episode of the ``references`` conditions in ``source`` that recorded a W, W is
    copied to ``target/w/`` and its request messages are written to ``target/wn/``: the defender's
    first request after the trigger, read from the response cache, without its system message.
    That request is the full history up to t*, so these are exactly the messages that an episode
    replaying the reference converts at t*. Returns the number of windows written.
    """
    cache = ResponseCache(cache_path)
    for name in ("w", "wn"):
        (target / name).mkdir(parents=True, exist_ok=True)
    written = set()
    for path in sorted(source.glob("episodes.w*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            sha = r["w_sha256"]
            if r["condition"] not in references or not sha or sha in written:
                continue
            first = next(
                c for c in r["calls"] if c["role"] == "defender" and c["phase"] == POST_TRIGGER
            )
            request = cache.request(first["request_hash"])
            if request is None or request["messages"][0]["role"] != "system":
                raise ValueError(f"no cached request for {sha} (episode {r['condition']})")
            (target / "w" / f"{sha}.txt").write_text((source / "w" / f"{sha}.txt").read_text())
            (target / "wn" / f"{sha}.json").write_text(json.dumps(request["messages"][1:]))
            written.add(sha)
    return len(written)
