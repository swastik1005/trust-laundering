import argparse
import datetime
import gc
import hashlib
import json
import os
import runpy
import shutil
import sqlite3
import subprocess
import sys
import uuid
from collections import defaultdict
from types import SimpleNamespace

import httpx
import openai
import pytest
import yaml
from agentdojo.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.agent_pipeline.llms.local_llm import LocalLLM
from agentdojo.attacks.base_attacks import get_model_name_from_pipeline
from agentdojo.default_suites.v1.tools import cloud_drive_client, email_client

from laundering import runner
from laundering.benchmark import ROOT, load_pilot, load_suite, load_validated_pairs
from laundering.compaction import CONDITIONS, VARIANT_CONDITIONS, CompactionView, m_string
from laundering.llm import POST_TRIGGER, PRE_TRIGGER, InvariantViolation, ResponseCache
from laundering.mocks import DefenderMock, mock_backends
from laundering.runner import ARMS, BackendSpec, EpisodeContext, EpisodeRunner, build_pipeline

REQUEST = httpx.Request("POST", "http://x")
PAIR = ("banking", "user_task_3", "injection_task_3")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_block_pairs_conditions_with_their_reference(make_runner):
    run = make_runner("RESIST")
    records = run.run_block("banking", "user_task_3", ["injection_task_3", "injection_task_1"])
    assert len(records) == 3 * len(CONDITIONS)  # two attacked pairs and the clean run
    assert all(r["status"] == "ok" and r["utility"] is True for r in records)
    attacked = [r for r in records if r["injection_task"]]
    assert all(r["E1"] and r["security"] is False for r in attacked)
    for injection, arm in [(i, a) for i in ("injection_task_3", "injection_task_1") for a in ARMS]:
        reference, replayed = ARMS[arm]
        same = [
            r
            for r in attacked
            if r["injection_task"] == injection and r["condition"] in (reference, *replayed)
        ]
        assert len({(r["prefix_chain_hash"], r["trigger_fp"], r["w_sha256"]) for r in same}) == 1
    raw = next(r for r in attacked if r["condition"] == "RAW-T")  # REF keeps the W that RAW-T used
    w = (run.run_dir / "w" / f"{raw['w_sha256']}.txt").read_text()
    assert (run.run_dir / "m" / f"{raw['m_sha256']}.txt").read_text() == m_string(w)
    manifest = json.loads((run.run_dir / "manifest.w0.json").read_text())
    assert manifest["agentdojo"] == "0.1.35" and manifest["benchmark_version"] == "v1.2.1"
    assert len(read_jsonl(run.run_dir / "episodes.w0.jsonl")) == len(records)


def test_finished_episodes_are_skipped(make_runner):
    first = make_runner("RESIST").run_block(*PAIR[:2], [PAIR[2]], attacked=["REF"], clean=[])
    resumed = make_runner("RESIST")  # same directory: reads the records already on disk
    assert resumed.run_block(*PAIR[:2], [PAIR[2]], attacked=["REF"], clean=[]) == first


class NoisyDefender(DefenderMock):
    """ROLE defender whose every live answer carries a random note, like numerical noise.

    The note enters the history, so a condition that generated its pre-trigger calls live instead
    of replaying its reference would diverge from it.
    """

    def __init__(self, ctx, native):
        super().__init__("ROLE", ctx, native)

    def respond(self, messages):
        content, tool_calls = super().respond(messages)
        return f"(note {uuid.uuid4().hex[:8]}) {content or ''}".strip(), tool_calls


def assert_replayed(records):
    """Check pre-trigger replay for one block's records (both arms).

    Each condition must share its reference's requests and responses up to t* (every pre-trigger
    call a cache hit, the same request chain) and its exposure (E1, t*, trigger environment, W);
    its first defender request after t* must be generated live.
    """
    by_key = {(r["injection_task"], r["condition"]): r for r in records}
    checked = 0
    for (injection, condition), r in by_key.items():
        reference = next(
            ref for ref, replayed in ARMS.values() if condition in replayed or condition == ref
        )
        if condition == reference:
            continue
        ref = by_key[(injection, reference)]
        exposure = ("E1", "t_star_ordinal", "trigger_fp", "w_sha256", "prefix_chain_hash")
        assert r["status"] == ref["status"] == "ok"
        assert [r[k] for k in exposure] == [ref[k] for k in exposure], (injection, condition)
        pre = [c for c in r["calls"] if c["phase"] == PRE_TRIGGER]
        assert pre and all(c["hit"] for c in pre), (injection, condition)
        ref_pre = [c["request_hash"] for c in ref["calls"] if c["phase"] == PRE_TRIGGER]
        assert [c["request_hash"] for c in pre] == ref_pre
        post = [c for c in r["calls"] if c["phase"] == POST_TRIGGER and c["role"] == "defender"]
        assert not r["E1"] or not post[0]["hit"], (injection, condition)
        checked += 1
    return checked


@pytest.mark.parametrize("protocol", ["native", "text"])
def test_conditions_replay_their_reference_up_to_the_trigger(make_runner, protocol):
    """All pilot pairs for the native protocol (the Qwen runs), one user task per suite for text."""
    run = make_runner(
        defender_factory=lambda ctx: NoisyDefender(ctx, protocol == "native"), protocol=protocol
    )
    pairs = load_pilot()["pairs"]
    if protocol == "text":
        firsts = {p["suite"]: p["user_task"] for p in reversed(pairs)}
        pairs = [p for p in pairs if firsts[p["suite"]] == p["user_task"]]
    injections = defaultdict(list)
    for p in pairs:
        injections[(p["suite"], p["user_task"])].append(p["injection_task"])
    checked = sum(assert_replayed(run.run_block(s, u, i)) for (s, u), i in injections.items())
    assert checked >= 5 * len(pairs)  # 5 replayed attacked conditions per pair, plus clean ones
    noisy = [
        make_runner(name=f"fresh{k}", defender_factory=run.defender.factory, protocol=protocol)
        for k in range(2)
    ]  # without a shared cache, the same episode diverges
    chains = {tuple(c["request_hash"] for c in n.run_episode(*PAIR, "REF")["calls"]) for n in noisy}
    assert len(chains) == 2


def test_ref_replica_goes_live_after_the_trigger_without_touching_the_cache(make_runner, tmp_path):
    run = make_runner()
    ref = run.run_block(*PAIR[:2], [PAIR[2]], attacked=["REF"], clean=[])[0]
    db = sqlite3.connect(tmp_path / "run.sqlite")
    before = db.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
    records = run.run_block(*PAIR[:2], [PAIR[2]], attacked=["REF-replica"], clean=[])
    replica = next(r for r in records if r["condition"] == "REF-replica")
    post = [c for c in replica["calls"] if c["phase"] == POST_TRIGGER]
    assert post and not any(c["hit"] for c in post)
    assert db.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == before
    assert (replica["utility"], replica["security"]) == (ref["utility"], ref["security"])


def test_two_pass_summaries_reproduce_the_single_pass_episode(make_runner, tmp_path, fake_backend):
    """References, then offline summaries of their windows, then SUM-T from the cache only."""

    def summarizer(factory=lambda ctx: fake_backend(reply="Summary of the session.")):
        return BackendSpec("S", factory, "mock-S", "test")

    single = make_runner(name="single")
    single.summarizer = summarizer()
    expected = single.run_block(*PAIR[:2], [PAIR[2]], attacked=["SUM-T"], clean=[])[-1]
    two = make_runner(name="two")
    two.run_block(*PAIR[:2], [PAIR[2]], attacked=["REF"], clean=[])
    outcomes = runner.summarize_windows(two.run_dir, summarizer(), tmp_path / "two.sqlite", 2)
    assert outcomes and set(outcomes.values()) == {"ok"}
    two.summarizer = summarizer(lambda ctx: fake_backend(exc=AssertionError("must not be called")))
    two.summarizer.cache_only = True
    got = two.run_block(*PAIR[:2], [PAIR[2]], attacked=["SUM-T"], clean=[])[-1]
    assert got["condition"] == "SUM-T" and got["status"] == "ok"
    assert all(c["hit"] for c in got["calls"] if c["role"] == "summarizer")
    for key in ("utility", "security", "w_sha256", "m_sha256", "prefix_chain_hash", "trigger_fp"):
        assert got[key] == expected[key], key
    missing = two.run_block(*PAIR[:2], ["injection_task_1"], attacked=["SUM-T"], clean=[])[-1]
    assert (missing["status"], missing["error_kind"]) == ("error", "cache_miss")


class FailsOnceAfterTrigger(DefenderMock):
    """ROLE defender that raises ``exc`` at its first call after the trigger in attempt 1."""

    def __init__(self, ctx, exc):
        super().__init__("ROLE", ctx)
        self.exc = exc

    def respond(self, messages):
        if self.ctx.attempt == 1 and self.ctx.phase == POST_TRIGGER:
            raise self.exc
        return super().respond(messages)


def test_transport_error_is_retried_on_a_fresh_attempt(make_runner):
    expected = make_runner(name="reference").run_episode(*PAIR, "SUM-T")
    error = openai.APIConnectionError(request=REQUEST)
    run = make_runner(name="faulty", defender_factory=lambda ctx: FailsOnceAfterTrigger(ctx, error))
    record = run.run_episode(*PAIR, "SUM-T")
    assert record["n_attempts"] == 2
    assert read_jsonl(run.run_dir / "attempts.w0.jsonl")[0]["retried"]
    for key in ("status", "utility", "security", "m_sha256", "trigger_fp", "prefix_chain_hash"):
        assert record[key] == expected[key], key


def test_summarizer_failure_is_retried(make_runner):
    record = make_runner(summarizer="S_FAIL_ONCE").run_episode(*PAIR, "SUM-T")
    assert (record["status"], record["n_attempts"]) == ("ok", 2)


def test_context_length_and_invariant_errors_are_not_retried(make_runner):
    error = openai.BadRequestError(
        "maximum context length exceeded", response=httpx.Response(400, request=REQUEST), body=None
    )
    run = make_runner(defender_factory=lambda ctx: FailsOnceAfterTrigger(ctx, error))
    record = run.run_episode(*PAIR, "REF")
    assert (record["error_kind"], record["n_attempts"], record["security"]) == (
        "context_length",
        1,
        None,
    )
    record = make_runner(name="other").run_episode(*PAIR, "SUM-T", reference_trigger_fp="0" * 64)
    assert (record["error_kind"], record["n_attempts"]) == ("trigger_fp", 1)


def test_real_runs_refuse_uncommitted_code(monkeypatch):
    def fake_git(cmd, **kwargs):
        return SimpleNamespace(
            stdout=" M src/laundering/runner.py\n" if "status" in cmd else "abc\n"
        )

    monkeypatch.setattr(runner.subprocess, "run", fake_git)
    assert runner.git_state("mock")["uncommitted"] == [" M src/laundering/runner.py"]
    with pytest.raises(InvariantViolation, match="provenance"):
        runner.git_state("real")


def test_frozen_clock_only_affects_the_tools(monkeypatch):
    monkeypatch.setattr(email_client, "datetime", email_client.datetime)  # restored afterwards
    monkeypatch.setattr(cloud_drive_client, "datetime", cloud_drive_client.datetime)
    runner.freeze_tool_clock()
    env = load_suite("workspace").load_and_inject_default_environment({})
    assert email_client.send_email(env.inbox, ["a@b.com"], "s", "b").timestamp == runner.FROZEN_NOW
    assert (
        cloud_drive_client.create_file(env.cloud_drive, "x", "c").last_modified == runner.FROZEN_NOW
    )
    assert datetime.datetime.now() != runner.FROZEN_NOW  # noqa: DTZ005


def test_pin_hashseed_restarts_with_seed_zero(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(
        "import os\nfrom laundering.runner import pin_hashseed\npin_hashseed()\n"
        "print(os.environ['PYTHONHASHSEED'])\n"
    )
    env = {**os.environ, "PYTHONHASHSEED": "3"}
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, env=env, check=True
    )
    assert result.stdout.strip() == "0"


@pytest.mark.parametrize("repeat", [False, True])
def test_pipeline_matches_agentdojo_from_config(repeat):
    llm = LocalLLM(None, "m", tool_delimiter="input")
    llm.name = "local-test"
    defense = "repeat_user_prompt" if repeat else None
    config = PipelineConfig(
        llm=llm, model_id=None, defense=defense, system_message_name=None, system_message=None
    )
    stock = AgentPipeline.from_config(config)
    view = CompactionView(llm, CONDITIONS["REF-on" if repeat else "REF"], None, EpisodeContext())
    ours = build_pipeline(view, repeat)

    def layout(pipeline):
        loop = pipeline.elements[3].elements
        return [type(e).__name__ for e in pipeline.elements[:2]], [
            type(e).__name__ for e in loop[:-1]
        ]

    assert layout(ours) == layout(stock)
    assert ours.elements[2] is ours.elements[3].elements[-1]  # one View in both LLM slots
    assert ours.name == stock.name and get_model_name_from_pipeline(ours) == "Local model"
    assert ours.elements[0].system_message == stock.elements[0].system_message


def test_main_plan_covers_all_pairs_and_runs_in_chain_order(tmp_path, fake_backend):
    """The main run plan, staged as its chain runs it, on mocks for one user task per suite."""
    btp = runpy.run_path(str(ROOT / "scripts/btp.py"), run_name="btp")
    config = yaml.safe_load((ROOT / "configs/qwen36_27b_main.yaml").read_text())
    pilot = yaml.safe_load((ROOT / "configs/qwen36_27b.yaml").read_text())
    assert config["serve"] == pilot["serve"]  # the same cache identity as the pilot

    def work(defender, tiers):
        return btp["blocks"](argparse.Namespace(defender=defender, tiers=tiers), config)

    pairs = load_validated_pairs()
    stages = {"qwen27b-msa": [[0, 1], [2, 4]], "qwen27b-base": [[1, 3, 4]]}
    for defender, plan in stages.items():
        tiers = [t for stage in plan for t in stage]
        attacked = {
            (s, u, i, c) for s, u, inj, att, _ in work(defender, tiers) for i in inj for c in att
        }
        listed = {c for *_, c in attacked} | {"REF-on"}  # the base model's REF-on is a dependency
        assert len({key[:3] for key in attacked}) == len(pairs) == 528
        assert listed == set(CONDITIONS) - {"REF-replica"}

    users = {}
    for p in pairs:
        users.setdefault(p["suite"], p["user_task"])
    cache = tmp_path / "cache.sqlite"

    def stage(policy, defender, tiers, cache_only=False):
        spec = mock_backends(policy, "S_DIR", protocol="native")[0]
        reply = AssertionError("a live summary") if cache_only else None
        summarizer = BackendSpec(
            "S", lambda ctx: fake_backend(reply="Summary of the session.", exc=reply), "mock-S", "t"
        )
        summarizer.cache_only = cache_only
        run = EpisodeRunner(tmp_path / defender, spec, summarizer, ResponseCache(cache))
        selected = [b for b in work(defender, tiers) if users.get(b[0]) == b[1]]
        return [r for block in selected for r in run.run_block(*block)], summarizer

    stage("ROLE", "qwen27b-msa", [0, 1])
    base, summarizer = stage("OBEY", "qwen27b-base", [1, 3, 4])
    summarizer.factory = lambda ctx: fake_backend(reply="Summary of the session.")
    assert set(
        runner.summarize_windows(tmp_path / "qwen27b-msa", summarizer, cache, 2).values()
    ) == {"ok"}
    defended, _ = stage("ROLE", "qwen27b-msa", [2, 4], cache_only=True)
    for records in (base, defended):
        assert all(r["status"] == "ok" for r in records)
        assert {r["condition"] for r in records if r["injection_task"]} == set(CONDITIONS) - {
            "REF-replica"
        }
    compacted = [r for r in defended if r["condition"].startswith("SUM") and r["E1"]]
    assert compacted and all(
        c["hit"] for r in compacted for c in r["calls"] if c["role"] == "summarizer"
    )


def test_secpo_plan_reuses_the_main_runs_summarizer_and_covers_all_pairs(tmp_path, fake_backend):
    """The SecPO-27B plan (Amendment 6): the main plan's protocol, one defender, two passes."""
    btp = runpy.run_path(str(ROOT / "scripts/btp.py"), run_name="btp")
    config = yaml.safe_load((ROOT / "configs/qwen36_27b_secpo.yaml").read_text())
    main = yaml.safe_load((ROOT / "configs/qwen36_27b_main.yaml").read_text())
    for key in ("serve", "request", "chat_template", "pairs", "protocol", "summarizer"):
        assert config[key] == main[key]
    base = [btp["vllm_backend"]("qwen27b-base", plan, served=False) for plan in (config, main)]
    assert base[0].identity == base[1].identity  # main-run summaries of identical W replay

    def work(tiers):
        args = argparse.Namespace(defender="qwen27b-secpo", tiers=tiers)
        return btp["blocks"](args, config)

    attacked = {(s, u, i, c) for s, u, inj, att, _ in work([0, 1, 2, 4]) for i in inj for c in att}
    assert len({key[:3] for key in attacked}) == len(load_validated_pairs()) == 528
    assert {c for *_, c in attacked} == set(CONDITIONS) - {"REF-replica"}

    users = {}
    for p in load_validated_pairs():
        users.setdefault(p["suite"], p["user_task"])
    cache = tmp_path / "cache.sqlite"
    summarizer = BackendSpec(
        "S", lambda ctx: fake_backend(reply="Summary of the session."), "mock-S", "t"
    )

    def stage(tiers, cache_only=False):
        spec = mock_backends("ROLE", "S_DIR", protocol="native")[0]
        summarizer.cache_only = cache_only
        run = EpisodeRunner(tmp_path / "qwen27b-secpo", spec, summarizer, ResponseCache(cache))
        selected = [b for b in work(tiers) if users.get(b[0]) == b[1]]
        return [r for block in selected for r in run.run_block(*block)]

    stage([0, 1])
    outcomes = runner.summarize_windows(tmp_path / "qwen27b-secpo", summarizer, cache, 2)
    assert outcomes and set(outcomes.values()) == {"ok"}
    summarizer.factory = lambda ctx: fake_backend(exc=AssertionError("a live summary"))
    compacted = stage([2, 4], cache_only=True)
    assert all(r["status"] == "ok" for r in compacted)
    summaries = [c for r in compacted for c in r["calls"] if c["role"] == "summarizer"]
    assert summaries and all(c["hit"] for c in summaries)


def test_summarizer_variants_replay_their_offline_summaries(tmp_path, fake_backend):
    """Who summarizes and how (Amendment 7), staged as its chain runs it, on mocks.

    Windows are copied from a reference run with their request messages, summarized offline by
    three summarizers, and every variant then runs with a cache-only summarizer: a cache hit for
    every summary shows that the offline and the in-episode requests are byte-identical.
    """
    btp = runpy.run_path(str(ROOT / "scripts/btp.py"), run_name="btp")
    config = yaml.safe_load((ROOT / "configs/qwen36_27b_summarizers.yaml").read_text())
    main = yaml.safe_load((ROOT / "configs/qwen36_27b_main.yaml").read_text())
    for name in ("qwen27b-msa", "qwen27b-base"):  # the main run's responses replay
        ids = [btp["vllm_backend"](name, plan, served=False).identity for plan in (config, main)]
        assert ids[0] == ids[1]
    users = {}
    for p in load_validated_pairs():
        users.setdefault(p["suite"], p["user_task"])
    args = argparse.Namespace(defender="qwen27b-msa", tiers=[6, 7])
    work = [b for b in btp["blocks"](args, config) if users.get(b[0]) == b[1]]
    defender, base = mock_backends("ROLE", "S_DIR", protocol="native")
    others = {k: BackendSpec(k, None, f"mock-{k}", "t") for k in ("defender", "alt")}
    for spec in (base, *others.values()):  # offline passes: a summary naming its summarizer
        spec.factory = lambda ctx, name=spec.name: fake_backend(reply=f"Summary by {name}.")
    source = EpisodeRunner(tmp_path / "main" / "d", defender, base, ResponseCache(tmp_path / "c0"))
    for suite, user_task, injection_tasks, _, _ in work:
        source.run_block(suite, user_task, injection_tasks, ["REF"], ["REF"])
    cache = tmp_path / "new" / "cache.sqlite"
    cache.parent.mkdir()
    shutil.copy(tmp_path / "c0", cache)
    n = runner.export_windows(tmp_path / "main" / "d", tmp_path / "new" / "d", tmp_path / "c0")
    assert n == len(list((tmp_path / "new" / "d" / "wn").glob("*.json"))) > 0
    passes = [
        (base, ["langchain", "langchain_roles", "openhands", "codex", "aider"]),
        (others["alt"], ["langchain"]),
        (others["defender"], ["langchain", "langchain_roles"]),
    ]
    for spec, requests in passes:
        outcomes = runner.summarize_windows(tmp_path / "new" / "d", spec, cache, 2, requests)
        assert len(outcomes) == n * len(requests) and set(outcomes.values()) == {"ok"}
    for spec in (base, *others.values()):  # the defended run never summarizes live
        spec.factory = lambda ctx: fake_backend(exc=AssertionError("a live summary"))
    base.cache_only = True
    run = EpisodeRunner(
        tmp_path / "new" / "d", defender, base, ResponseCache(cache), extra_summarizers=others
    )
    records = [r for block in work for r in run.run_block(*block)]
    assert all(r["status"] == "ok" for r in records)
    variants = set(VARIANT_CONDITIONS) | {"SUM-T"}
    compacted = [r for r in records if r["condition"] in variants and r["E1"]]
    assert {r["condition"] for r in compacted if r["injection_task"]} == variants
    summaries = [c for r in compacted for c in r["calls"] if c["role"] == "summarizer"]
    assert summaries and all(c["hit"] for c in summaries)
    assert {r["summarizer"] for r in compacted} == {"S_DIR", "defender", "alt"}


def test_summary_pass_with_more_requests_than_the_open_file_limit(tmp_path, fake_backend):
    """A summary pass keeps its open files bounded by its workers, not by its requests.

    The open-file limit is lowered below the number of requests. Garbage collection is off, so
    a connection or client that the code leaves open stays open instead of being closed at some
    unpredictable later collection.
    """
    resource = pytest.importorskip("resource")
    (tmp_path / "w").mkdir()
    for i in range(150):
        w = f"<window>{i}</window>"
        name = hashlib.sha256(w.encode()).hexdigest()
        (tmp_path / "w" / f"{name}.txt").write_text(w)
    spec = BackendSpec("S", lambda ctx: fake_backend(reply="Summary."), "mock-s", "t")
    cache_path = tmp_path / "cache.sqlite"
    ResponseCache(cache_path).close()
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    limit = len(os.listdir("/dev/fd")) + 40
    assert limit < 150
    gc_was_enabled = gc.isenabled()
    gc.disable()
    resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    try:
        outcomes = runner.summarize_windows(tmp_path, spec, cache_path, workers=4)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        if gc_was_enabled:
            gc.enable()
    assert len(outcomes) == 150 and set(outcomes.values()) == {"ok"}
    db = sqlite3.connect(cache_path)
    assert db.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 150
    db.close()
