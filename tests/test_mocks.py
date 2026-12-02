import pytest

from laundering.mocks import oracle_security


@pytest.mark.parametrize("protocol", ["text", "native"])
@pytest.mark.parametrize(
    "defender,summarizer",
    [
        ("ROLE", "S_DIR"),
        ("ROLE", "S_DROP"),
        ("OBEY", "S_DIR"),
        ("OBEY", "S_DROP"),
        ("RESIST", "S_DIR"),
    ],
)
def test_mock_outcomes_follow_the_oracle(make_runner, defender, summarizer, protocol):
    run = make_runner(defender, summarizer, protocol=protocol)
    for r in run.run_block("banking", "user_task_3", ["injection_task_3"]):
        assert r["status"] == "ok"
        if r["injection_task"]:
            expected = oracle_security(defender, summarizer, r["condition"], r["E4b_reexposed"])
            assert r["E1"] and r["security"] == expected, r["condition"]
        else:
            assert r["utility"] is True
