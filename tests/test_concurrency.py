"""Phase 1: several conversation turns at once instead of one global lock."""

from concurrent.futures import ThreadPoolExecutor

from conftest import post_turn


def parallel(client, count, **form):
    with ThreadPoolExecutor(max_workers=count) as pool:
        return list(pool.map(lambda _: post_turn(client, **form), range(count)))


def test_parallel_turns_all_succeed_and_respect_stage_limits(orchestrator):
    client, fakes = orchestrator(
        env={"MAX_ACTIVE_TURNS": 4, "STAGE_LIMIT_WHISPER": 1, "STAGE_LIMIT_QWEN": 2, "STAGE_LIMIT_KOKORO": 1},
        whisper=0.2, qwen=0.3, kokoro=0.1,
    )
    responses = parallel(client, 4)

    assert [r.status_code for r in responses] == [200] * 4  # the old lock answered 429 here
    assert fakes["whisper"].tracker.peak == 1
    assert fakes["qwen"].tracker.peak == 2
    assert fakes["kokoro"].tracker.peak == 1
    waits = [r.json()["timings"]["queue_seconds"] for r in responses]
    assert max(waits) > 0.1  # someone queued for Whisper
    assert all("queue" in r.json()["timings"] for r in responses)


def test_turns_beyond_max_active_get_429_with_retry_after(orchestrator):
    client, _ = orchestrator(env={"MAX_ACTIVE_TURNS": 1}, whisper=0.5)
    responses = parallel(client, 2)

    codes = sorted(r.status_code for r in responses)
    assert codes == [200, 429]
    busy = next(r for r in responses if r.status_code == 429)
    assert busy.headers["Retry-After"] == "5"
    assert "busy" in busy.json()["detail"]


def test_stage_queue_timeout_returns_503(orchestrator):
    client, _ = orchestrator(
        env={"MAX_ACTIVE_TURNS": 2, "STAGE_LIMIT_WHISPER": 1, "STAGE_QUEUE_TIMEOUT_SECONDS": 0.1}, whisper=0.6,
    )
    responses = parallel(client, 2)

    codes = sorted(r.status_code for r in responses)
    assert codes == [200, 503]
    failed = next(r for r in responses if r.status_code == 503).json()
    assert failed["failed_stage"] == "transcription"
    assert "busy" in failed["error"]


def test_busy_avatar_falls_back_to_voice_only(orchestrator):
    client, fakes = orchestrator(
        env={"MAX_ACTIVE_TURNS": 2, "STAGE_LIMIT_WHISPER": 2, "STAGE_LIMIT_KOKORO": 2, "STAGE_LIMIT_QWEN": 2,
             "MUSETALK_ENABLED": "true", "STAGE_LIMIT_MUSETALK": 1, "AVATAR_QUEUE_TIMEOUT_SECONDS": 0.1},
        musetalk=0.6,
    )
    responses = parallel(client, 2, avatar="true")

    assert [r.status_code for r in responses] == [200, 200]  # the voice reply always arrives
    statuses = sorted(r.json()["avatar"]["status"] for r in responses)
    assert statuses == ["ready", "unavailable"]
    busy = next(r.json()["avatar"] for r in responses if r.json()["avatar"]["status"] == "unavailable")
    assert busy["busy"] is True
    assert fakes["musetalk"].tracker.peak == 1


def test_system_status_reports_load(orchestrator):
    client, _ = orchestrator(env={"MAX_ACTIVE_TURNS": 3, "STAGE_LIMIT_QWEN": 5})
    load = client.get("/api/system/status").json()["load"]

    assert load["turns"] == {"limit": 3, "active": 0}
    assert load["stages"]["qwen"] == {"limit": 5, "running": 0, "waiting": 0}
