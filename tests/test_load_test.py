"""The load-test script runs end to end against the orchestrator (with fake services)."""

from load_test import percentile, print_table, run_level


def test_percentile():
    assert percentile([], 0.5) is None
    assert percentile([3, 1, 2], 0.5) == 2
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.95) == 10


def test_run_level_reports_successes_and_busy(orchestrator, capsys):
    client, _ = orchestrator(env={"MAX_ACTIVE_TURNS": 2, "STAGE_LIMIT_QWEN": 2}, whisper=0.05, qwen=0.1)

    level = run_level(client, b"x" * 2000, "q.webm", users=2, turns=2, avatar=False)
    assert level["ok"] == 4 and level["busy_429"] == 0 and not level["errors"]
    assert level["latency_p50"] > 0 and level["turns_per_minute"] > 0

    crowded = run_level(client, b"x" * 2000, "q.webm", users=4, turns=1, avatar=False, sample_status=False)
    assert crowded["ok"] + crowded["busy_429"] == 4 and crowded["busy_429"] >= 1

    print_table([level, crowded])
    assert "users" in capsys.readouterr().out
