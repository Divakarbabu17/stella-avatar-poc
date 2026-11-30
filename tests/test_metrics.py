"""Phase 1: Prometheus metrics at GET /metrics."""

import re
from concurrent.futures import ThreadPoolExecutor

from conftest import post_turn


def metric(text: str, name: str, labels: str = "") -> float:
    pattern = rf"^{re.escape(name)}{re.escape('{' + labels + '}') if labels else ''} (\S+)$"
    match = re.search(pattern, text, re.MULTILINE)
    assert match, f"{name}{{{labels}}} not found in /metrics"
    return float(match.group(1))


def test_metrics_count_turns_stages_and_load(orchestrator):
    client, _ = orchestrator(env={"MAX_ACTIVE_TURNS": 3, "STAGE_LIMIT_QWEN": 2}, whisper=0.05, qwen=0.05)
    assert post_turn(client).status_code == 200

    response = client.get("/metrics")
    text = response.text

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert metric(text, "stella_turns_total", 'outcome="ok"') == 1
    assert metric(text, "stella_turn_seconds_count") == 1
    assert metric(text, "stella_stage_seconds_count", 'stage="whisper"') == 1
    assert metric(text, "stella_queue_wait_seconds_count", 'stage="qwen"') == 1
    assert metric(text, "stella_max_active_turns") == 3
    assert metric(text, "stella_active_turns") == 0
    assert metric(text, "stella_stage_limit", 'stage="qwen"') == 2


def test_metrics_count_rejections_and_failures(orchestrator):
    client, fakes = orchestrator(env={"MAX_ACTIVE_TURNS": 1}, whisper=0.4)
    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = sorted(r.status_code for r in pool.map(lambda _: post_turn(client), range(2)))
    assert codes == [200, 429]

    fakes["whisper"].transcribe = lambda path: ("", 0.0)  # no speech
    assert post_turn(client).status_code == 422

    text = client.get("/metrics").text
    assert metric(text, "stella_busy_rejections_total") == 1
    assert metric(text, "stella_turns_total", 'outcome="no_speech"') == 1


def test_avatar_render_results_are_counted(orchestrator):
    client, _ = orchestrator(env={"MUSETALK_ENABLED": "true"})
    assert post_turn(client, avatar="true").json()["avatar"]["status"] == "ready"

    assert metric(client.get("/metrics").text, "stella_avatar_renders_total", 'status="ready"') == 1
