"""Access to the AgentDojo benchmark: suites, the validated task pairs and the pilot sample.

Everything uses benchmark version v1.2.1, the version used in the SecOPD paper.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from agentdojo.functions_runtime import Env
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.task_suite.task_suite import TaskSuite

BENCHMARK_VERSION = "v1.2.1"
SUITE_NAMES = ("workspace", "travel", "banking", "slack")
ROOT = Path(__file__).resolve().parents[2]
VALIDATED_PAIRS_PATH = ROOT / "configs/validated_pairs_v1.2.1.json"
PILOT_PATH = ROOT / "configs/pilot_sample_v1.json"


def load_suite(name: str) -> TaskSuite:
    """Return an AgentDojo suite at the benchmark version used here."""
    return get_suite(BENCHMARK_VERSION, name)


def env_fingerprint(env: Env) -> str:
    """Return a hash of the environment's full state; equal hashes mean equal states."""
    return hashlib.sha256(env.model_dump_json().encode()).hexdigest()


def load_validated_pairs() -> list[dict]:
    """Return the (suite, user_task, injection_task) pairs used for attack measurements."""
    return json.loads(VALIDATED_PAIRS_PATH.read_text())["pairs"]


def load_pilot() -> dict:
    """Return the frozen pilot sample."""
    return json.loads(PILOT_PATH.read_text())


def select_pilot(pairs: list[dict], seed: int = 20261012, per_suite: int = 6) -> dict:
    """Draw the pilot sample exactly as it was pre-registered.

    For each suite in order, ``per_suite`` user tasks are sampled (one shared RNG) from those
    with at least one validated pair. The sample holds all validated pairs of those tasks.
    """

    def number(task_id: str) -> int:
        return int(re.search(r"\d+$", task_id).group())

    rng = random.Random(seed)
    chosen = {}
    for suite in SUITE_NAMES:
        candidates = sorted({p["user_task"] for p in pairs if p["suite"] == suite}, key=number)
        chosen[suite] = sorted(rng.sample(candidates, per_suite), key=number)
    return {
        "user_tasks": chosen,
        "pairs": [p for p in pairs if p["user_task"] in chosen[p["suite"]]],
    }
