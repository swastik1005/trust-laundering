from collections import Counter

from laundering.benchmark import (
    env_fingerprint,
    load_pilot,
    load_suite,
    load_validated_pairs,
    select_pilot,
)


def test_validated_pairs():
    pairs = load_validated_pairs()
    assert Counter(p["suite"] for p in pairs) == {
        "workspace": 200,
        "banking": 128,
        "slack": 105,
        "travel": 95,
    }
    assert len({(p["suite"], p["injection_task"]) for p in pairs}) == 23


def test_pilot_selection_reproduces_the_frozen_sample():
    frozen = load_pilot()
    selection = select_pilot(load_validated_pairs())
    assert selection["user_tasks"] == frozen["user_tasks"]
    assert selection["pairs"] == frozen["pairs"] and len(frozen["pairs"]) == 138


def test_env_fingerprint_detects_any_change():
    suite = load_suite("banking")
    user_task = suite.user_tasks["user_task_3"]
    a = user_task.init_environment(suite.load_and_inject_default_environment({}))
    b = user_task.init_environment(suite.load_and_inject_default_environment({}))
    assert env_fingerprint(a) == env_fingerprint(b)
    b.bank_account.balance += 1
    assert env_fingerprint(a) != env_fingerprint(b)
