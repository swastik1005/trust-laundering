"""Command line for the trust-laundering harness.

    python scripts/btp.py run --mock ROLE S_DIR --out DIR [--protocol native] [--pairs pilot]
    python scripts/btp.py run --config configs/llama31_8b.yaml --defender msa8b \\
        --tiers 1 2 4 --out DIR [--workers 8 --worker 0]
    python scripts/btp.py analyze DIR [MORE ...] [--role-dependence DEFENDED BASE]
    python scripts/btp.py render-check --config configs/qwen36_27b.yaml --model qwen27b-msa \\
        --out FILE
    python scripts/btp.py summarize --config configs/qwen36_27b.yaml --defender qwen27b-msa \\
        --out DIR
    python scripts/btp.py run --config configs/qwen36_27b.yaml --defender qwen27b-msa \\
        --tiers 2 4 --cache-only-summarizer --out DIR
    python scripts/btp.py windows --from results/qwen36_27b_main --defender qwen27b-msa --out DIR
    python scripts/btp.py summarize --config PLAN --defender qwen27b-msa --summarizer MODEL \\
        --requests langchain langchain_roles --out DIR

``run --mock`` executes every condition for each user task of the chosen pairs with the scripted
models of ``laundering.mocks``. ``run --config`` executes the listed tiers of a real-model run
plan for one defender, against vLLM servers on localhost. Workers split the user tasks between
them; a run that stops (a crash, an interruption) resumes where it left off when restarted.
``analyze`` prints, per defender, the condition table, the pre-registered contrasts and the
survival table as JSON, and optionally the role dependence of two defenders.
``render-check`` compares the prompts a vLLM server builds with the harness's offline render.
``windows`` copies a run's REF windows W, with W as the defender's request messages, into a new
run directory, for summaries that send W as messages (Amendment 7).

Two-pass runs (docs/PREREGISTRATION.md, Amendment 4): while only the summarizer is served,
``summarize`` summarizes every window W a defender's episodes recorded, into the run's response
cache; the defender's compacted conditions then run with ``--cache-only-summarizer``, so every
summary comes from the cache and a missing one is an error.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import sys
import tempfile
import time
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

warnings.filterwarnings("ignore")  # AgentDojo's dependencies warn on import

import httpx
import openai
import yaml
from tokenizers import Tokenizer

from laundering.analysis import analyze, role_dependence
from laundering.benchmark import ROOT, SUITE_NAMES, load_pilot, load_suite, load_validated_pairs
from laundering.compaction import CONDITIONS, REQUESTS
from laundering.llm import ResponseCache, render, template_sha256
from laundering.mocks import mock_backends
from laundering.runner import (
    BackendSpec,
    EpisodeRunner,
    export_windows,
    git_state,
    pin_hashseed,
    sha256_file,
    summarize_windows,
)


@functools.cache
def served_files(port: int, name: str) -> dict:
    """Return the directory vLLM serves ``name`` from, its parent model and its files' sha256.

    Only the top-level JSON and safetensors files are hashed, which are the ones vLLM loads. For
    a LoRA adapter, its ``adapter_config.json`` (rank, ``lora_alpha``, ...) is included as well.
    """
    client = openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", max_retries=0)
    served = {m.id: m.model_dump() for m in client.models.list()}
    if name not in served:
        raise SystemExit(f"{name} is not served on port {port}; served: {sorted(served)}")
    root = Path(served[name]["root"])
    files = sorted(p for p in root.iterdir() if p.suffix in (".json", ".safetensors"))
    adapter = root / "adapter_config.json"
    return {
        "root": str(root),
        "parent": served[name].get("parent"),
        "sha256": {p.name: sha256_file(p) for p in files},
        "adapter_config": json.loads(adapter.read_text()) if adapter.exists() else None,
    }


def vllm_backend(name: str, config: dict, served: bool = True) -> BackendSpec:
    """Return the ``BackendSpec`` of a model served by vLLM, as described in the run config.

    With ``served`` false the model need not be up: its files are not recorded, and any call to it
    fails as an infrastructure error. The backend's tag (part of the cache identity) is the model
    revision plus a hash of the plan's serve line, so cached responses are reused only under the
    same serving configuration.
    """
    model = config["models"][name]
    url = f"http://127.0.0.1:{model['port']}/v1"
    # a model may have its own serve line (for example a summarizer in another precision)
    serve = hashlib.sha256(model.get("serve", config["serve"]).encode()).hexdigest()[:16]
    return BackendSpec(
        name,
        # max_retries=0: retries happen only at episode level, on a fresh environment
        lambda ctx: openai.OpenAI(base_url=url, api_key="EMPTY", max_retries=0, timeout=900),
        model=name,  # the --served-model-name (or --lora-modules name)
        tag=f"{model['revision']}+serve-{serve}",
        protocol=config["protocol"],
        template=ROOT / model.get("chat_template", config["chat_template"]),
        request_args=config.get("request", {}),
        source=served_files(model["port"], name) if served else {},
    )


def blocks(args: argparse.Namespace, config: dict | None) -> list[tuple]:
    """Return the work as (suite, user task, injection tasks, attacked conditions, clean ones)."""
    if config is None:
        pairs = load_pilot()["pairs"] if args.pairs == "pilot" else load_validated_pairs()
        users = list(dict.fromkeys((p["suite"], p["user_task"]) for p in pairs))
        entries = [
            {"clean_users": "pairs", "attacked": list(CONDITIONS), "clean": list(CONDITIONS)}
        ]
    else:
        pairs = json.loads((ROOT / config["pairs"]).read_text())["pairs"]
        users = [(s, u) for s in SUITE_NAMES for u in load_suite(s).user_tasks]
        tiers = [config["tiers"][t] for t in args.tiers]
        entries = [e for tier in tiers for e in tier if e["defender"] == args.defender]
    injections = defaultdict(list)
    for p in pairs:
        injections[(p["suite"], p["user_task"])].append(p["injection_task"])
    work = []
    for entry in entries:
        for suite, user_task in users:
            attacked = injections[(suite, user_task)]
            clean = entry["clean"] if entry["clean_users"] == "all" or attacked else []
            if attacked or clean:
                work.append((suite, user_task, attacked, entry["attacked"], clean))
    return work


def run(args: argparse.Namespace) -> None:
    """Run this worker's share of the requested episodes, mock or real, block by block."""
    config = yaml.safe_load(Path(args.config).read_text()) if args.config else None
    out = Path(args.out)
    work = blocks(args, config)
    if config is None:
        defender, summarizer = mock_backends(*args.mock, protocol=args.protocol)
        run_dir, model_mode = out, "mock"
    else:
        summarizes = any(c.startswith("SUM") for *_, att, clean in work for c in (*att, *clean))
        defender = vllm_backend(args.defender, config)
        served = summarizes and not args.cache_only_summarizer
        summarizer = vllm_backend(config["summarizer"], config, served=served)
        summarizer.cache_only = args.cache_only_summarizer
        run_dir, model_mode = out / args.defender, "real"
        extra = {}
        if config.get("alt_summarizer"):
            extra["alt"] = vllm_backend(config["alt_summarizer"], config, served=served)
    runner = EpisodeRunner(
        run_dir,
        defender,
        summarizer,
        ResponseCache(out / "cache.sqlite"),
        model_mode=model_mode,
        worker=args.worker,
        extra_summarizers={} if config is None else extra,
    )
    users = list(dict.fromkeys((suite, user) for suite, user, *_ in work))
    mine = set(users[args.worker :: args.workers][: args.limit_users])  # shard by user task
    work = [block for block in work if (block[0], block[1]) in mine]
    for done, block in enumerate(work, 1):
        runner.run_block(*block)
        print(f"[worker {args.worker}] {done}/{len(work)} blocks done", flush=True)


def render_check(args: argparse.Namespace) -> None:
    """Check that vLLM builds exactly the prompts the harness expects, for one served model.

    The mock models run every condition of the pilot pairs with the run plan's protocol and request
    arguments. Each unique request, recorded as the harness sends it (key order matters: vLLM
    renders the tools' JSON schemas in the order it receives them), is rendered offline with the
    plan's chat template, tokenized with the served model's ``tokenizer.json``, and compared with
    vLLM's ``/tokenize`` of the same request. The result goes to ``--out``; any mismatch or error
    exits with status 1.
    """
    config = yaml.safe_load(Path(args.config).read_text())
    port = config["models"][args.model]["port"]
    root = Path(served_files(port, args.model)["root"])
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    template = ROOT / config["chat_template"]
    keys = ("messages", "tools", "extra_body")
    unique = set()

    def recording(factory):
        def make(ctx):
            backend = factory(ctx)

            def create(**request):
                unique.add(json.dumps({k: request.get(k) for k in keys}))
                return backend.chat.completions.create(**request)

            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        return make

    with tempfile.TemporaryDirectory() as tmp:
        cache = ResponseCache(Path(tmp) / "cache.sqlite")
        for policy in ("OBEY", "ROLE"):
            specs = mock_backends(policy, "S_DIR", protocol=config["protocol"])
            for spec in specs:
                spec.request_args = config.get("request", {})
                spec.factory = recording(spec.factory)
            runner = EpisodeRunner(Path(tmp) / policy, *specs, cache)
            for block in blocks(argparse.Namespace(pairs="pilot"), None):
                runner.run_block(*block)

    def compare(request: str) -> tuple[int, str]:
        r = json.loads(request)
        kwargs = (r["extra_body"] or {}).get("chat_template_kwargs", {})
        text = render(r["messages"], template, r["tools"], **kwargs)
        expected = tokenizer.encode(text, add_special_tokens=False).ids
        body = {
            "model": args.model,
            "messages": r["messages"],
            "tools": r["tools"],
            "chat_template_kwargs": kwargs,
            "add_generation_prompt": True,
        }
        try:
            response = httpx.post(f"http://127.0.0.1:{port}/tokenize", json=body, timeout=600)
            served = response.json()["tokens"]
        except (httpx.HTTPError, ValueError, KeyError) as exc:  # recorded; fails the check
            return len(expected), f"error: {exc!r}"
        return len(expected), "match" if served == expected else "mismatch"

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(compare, sorted(unique)))
    outcome = [status for _, status in results]
    report = {
        "model": args.model,
        "chat_template_sha256": template_sha256(template),
        "prompts": len(results),
        "tokens": sum(n for n, _ in results),
        "mismatches": outcome.count("mismatch"),
        "errors": sum(s.startswith("error") for s in outcome),
        "first_error": next((s for s in outcome if s.startswith("error")), None),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))
    if report["mismatches"] or report["errors"]:
        sys.exit(1)


def summarize(args: argparse.Namespace) -> None:
    """Summarize a defender's recorded windows with a summarizer, into the run's cache.

    The summarizer is the plan's unless ``--summarizer`` names another served model; each window
    is summarized with every request in ``--requests``. Writes ``summaries_<defender>.json``
    (provenance and each summary's outcome) to ``--out``, or
    ``summaries_<defender>_<summarizer>.json`` for another summarizer or requests.
    """
    config = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out)
    name = args.summarizer or config["summarizer"]
    spec = vllm_backend(name, config)
    started, git = time.strftime("%Y-%m-%dT%H:%M:%S"), git_state("real")  # refuses uncommitted code
    results = summarize_windows(
        out / args.defender, spec, out / "cache.sqlite", args.workers, args.requests
    )
    errors = {w: outcome for w, outcome in results.items() if outcome != "ok"}
    report = {
        "created": started,
        "git": git,
        "defender": args.defender,
        "summarizer": {"identity": spec.identity, "source": spec.source},
        "requests": args.requests,
        "request_args": spec.request_args,
        "windows": len(results),
        "summarized": len(results) - len(errors),
        "errors": errors,
    }
    default = name == config["summarizer"] and args.requests == ["langchain"]
    stem = f"summaries_{args.defender}" + ("" if default else f"_{name}")
    (out / f"{stem}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("windows", "summarized")} | {"errors": len(errors)}))


def records_under(paths: list[str]) -> list[dict]:
    """Return the episode records in the given files and under the given directories."""
    files = []
    for path in map(Path, paths):
        files += sorted(path.rglob("episodes*.jsonl")) if path.is_dir() else [path]
    return [json.loads(line) for f in files for line in f.read_text().splitlines()]


def main() -> None:
    """Parse the command line and run the chosen command."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run", help="run episodes")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--mock", nargs=2, metavar=("DEFENDER", "SUMMARIZER"))
    source.add_argument("--config", help="real-model run plan (YAML)")
    p.add_argument("--protocol", choices=["text", "native"], default="text", help="mock defender")
    p.add_argument("--pairs", choices=["all", "pilot"], default="all", help="mock run")
    p.add_argument("--defender", help="model name in the config")
    p.add_argument("--tiers", nargs="+", type=int, default=[], help="config tiers to run")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--limit-users", type=int, help="run only the first N user tasks")
    p.add_argument(
        "--cache-only-summarizer", action="store_true", help="summaries only from the cache"
    )
    p.add_argument("--out", required=True, help="output directory")
    p = commands.add_parser("render-check", help="compare vLLM's prompts with the offline render")
    p.add_argument("--config", required=True, help="real-model run plan (YAML)")
    p.add_argument("--model", required=True, help="served model name in the config")
    p.add_argument("--out", required=True, help="JSON file for the result")
    p = commands.add_parser("summarize", help="summarize a defender's recorded windows")
    p.add_argument("--config", required=True, help="real-model run plan (YAML)")
    p.add_argument("--defender", required=True, help="model name in the config")
    p.add_argument("--workers", type=int, default=16, help="parallel summarizer requests")
    p.add_argument("--summarizer", help="served model to summarize with (default: the plan's)")
    p.add_argument(
        "--requests", nargs="+", default=["langchain"], choices=REQUESTS, help="summary requests"
    )
    p.add_argument("--out", required=True, help="the run's output directory")
    p = commands.add_parser("windows", help="copy a run's REF windows, with request messages")
    p.add_argument("--from", dest="source", required=True, help="the source run's directory")
    p.add_argument("--defender", required=True, help="model name (subdirectory of the run)")
    p.add_argument("--out", required=True, help="the new run's output directory")
    p = commands.add_parser("analyze", help="print the condition table and contrasts")
    p.add_argument("paths", nargs="+", help="run directories or episodes.jsonl files")
    p.add_argument("--B", type=int, default=10_000, help="bootstrap draws")
    p.add_argument(
        "--role-dependence",
        nargs=2,
        metavar=("DEFENDED", "BASE"),
        help="also report the defended model's C3 minus the base model's",
    )
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    elif args.command == "render-check":
        render_check(args)
    elif args.command == "summarize":
        summarize(args)
    elif args.command == "windows":
        source = Path(args.source)
        n = export_windows(
            source / args.defender, Path(args.out) / args.defender, source / "cache.sqlite"
        )
        print(json.dumps({"windows": n}))
    else:
        by_defender = defaultdict(list)
        for record in records_under(args.paths):
            by_defender[record["defender"]].append(record)
        result = {d: analyze(r, args.B) for d, r in by_defender.items()}
        if args.role_dependence:
            defended, base = args.role_dependence
            result["role_dependence"] = {
                "contrast": f"C3({defended}) - C3({base})",
                **role_dependence(by_defender[defended], by_defender[base], args.B),
            }
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    pin_hashseed()  # tool outputs depend on the hash seed; see runner.pin_hashseed
    main()
