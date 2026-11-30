"""Phase 1 load test: N simulated users talk to Stella at the same time.

Each simulated user sends the same recorded question as a full conversation turn
(Whisper -> Qwen3 -> Kokoro -> MuseTalk), several times in a row. The test runs
once per concurrency level (default 1, 2, 4, 8 users) and reports per level:
successful turns, "busy" refusals (429), errors, latency percentiles, time spent
in queues and throughput. While it runs it samples /api/system/status, so the
report also shows peak GPU memory (whole GPU and per service) and vLLM's queue.

Needs only httpx (installed with the orchestrator). Run it ON the GPU server (or
through the SSH tunnel), against the real stack:

    python tests/load_test.py --audio samples/question.wav
    python tests/load_test.py --audio samples/question.wav --users 1,2,4,8 --turns 3 --avatar
    python tests/load_test.py --url https://ai1:8000 --insecure --user alice --audio ...   (password: STELLA_PASSWORD)

--audio: a short spoken question (2-5 s; any format the browser could send: wav,
webm, m4a, ogg). The full results are written to output/load_test_<time>.json.
"""

import argparse
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx


def percentile(values: list[float], share: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(share * (len(ordered) - 1))))
    return ordered[index]


def one_turn(client: httpx.Client, audio: bytes, filename: str, avatar: bool) -> dict:
    started_at = time.perf_counter()
    try:
        response = client.post(
            "/api/conversation/turn",
            files={"file": (filename, audio, "application/octet-stream")},
            data={"history": "[]", "avatar": "true" if avatar else "false"},
        )
    except httpx.HTTPError as error:
        return {"status": 0, "error": str(error), "client_seconds": time.perf_counter() - started_at}
    record = {"status": response.status_code, "client_seconds": time.perf_counter() - started_at}
    try:
        body = response.json()
    except ValueError:
        return {**record, "error": response.text[:200]}
    timings = body.get("timings") or {}
    record.update(
        server_seconds=timings.get("total_seconds"),
        queue_seconds=timings.get("queue_seconds"),
        queue=timings.get("queue"),
        transcription_seconds=timings.get("transcription_seconds"),
        generation_seconds=timings.get("generation_seconds"),
        synthesis_seconds=timings.get("synthesis_seconds"),
        avatar_status=(body.get("avatar") or {}).get("status"),
        musetalk_render_seconds=((body.get("avatar") or {}).get("timings") or {}).get("musetalk_render_seconds"),
        audio_duration_seconds=body.get("audio_duration_seconds"),
    )
    if response.status_code != 200:
        record["error"] = body.get("error") or body.get("detail")
    return record


class StatusSampler(threading.Thread):
    """Polls /api/system/status and keeps the peaks (GPU memory, vLLM queue, active turns)."""

    def __init__(self, client: httpx.Client, interval: float = 2.0):
        super().__init__(daemon=True)
        self.client, self.interval = client, interval
        self.stop_event = threading.Event()
        self.peaks: dict[str, float] = {}

    def _peak(self, key: str, value) -> None:
        if isinstance(value, (int, float)):
            self.peaks[key] = max(self.peaks.get(key, value), value)

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                data = self.client.get("/api/system/status", timeout=15).json()
            except (httpx.HTTPError, ValueError):
                data = {}
            gpu = data.get("gpu") or {}
            if gpu.get("available"):
                self._peak("gpu_memory_used_mb", gpu["gpus"][0].get("memory_used_mb"))
                self._peak("gpu_utilization_percent", gpu["gpus"][0].get("utilization_percent"))
            for name, info in (data.get("services") or {}).items():
                self._peak(f"{name}_gpu_memory_reserved_mb", info.get("gpu_memory_reserved_mb"))
                engine = info.get("engine") or {}
                self._peak("vllm_requests_running", engine.get("requests_running"))
                self._peak("vllm_requests_waiting", engine.get("requests_waiting"))
                self._peak("vllm_kv_cache_usage", engine.get("kv_cache_usage"))
            load = data.get("load") or {}
            self._peak("active_turns", (load.get("turns") or {}).get("active"))
            for stage, values in (load.get("stages") or {}).items():
                self._peak(f"{stage}_waiting", values.get("waiting"))
            self.stop_event.wait(self.interval)


def run_level(client: httpx.Client, audio: bytes, filename: str, users: int, turns: int, avatar: bool,
              sample_status: bool = True) -> dict:
    sampler = StatusSampler(client) if sample_status else None
    if sampler:
        sampler.start()
    started_at = time.perf_counter()

    def user(_):
        return [one_turn(client, audio, filename, avatar) for _ in range(turns)]

    with ThreadPoolExecutor(max_workers=users) as pool:
        records = [record for batch in pool.map(user, range(users)) for record in batch]
    wall = time.perf_counter() - started_at
    if sampler:
        sampler.stop_event.set()
        sampler.join(timeout=20)

    ok = [r for r in records if r["status"] == 200]
    latencies = [r["client_seconds"] for r in ok]
    queues = [r["queue_seconds"] for r in ok if isinstance(r.get("queue_seconds"), (int, float))]
    renders = [r["musetalk_render_seconds"] for r in ok if isinstance(r.get("musetalk_render_seconds"), (int, float))]
    speech = [r["audio_duration_seconds"] for r in ok if isinstance(r.get("audio_duration_seconds"), (int, float))]
    errors: dict[str, int] = {}
    for r in records:
        if r["status"] not in (200, 429):
            key = f"{r['status']}: {str(r.get('error'))[:80]}"
            errors[key] = errors.get(key, 0) + 1
    avatar_statuses: dict[str, int] = {}
    for r in ok:
        if r.get("avatar_status"):
            avatar_statuses[r["avatar_status"]] = avatar_statuses.get(r["avatar_status"], 0) + 1
    return {
        "users": users,
        "turns_per_user": turns,
        "turns": len(records),
        "ok": len(ok),
        "busy_429": sum(r["status"] == 429 for r in records),
        "errors": errors,
        "wall_seconds": round(wall, 2),
        "turns_per_minute": round(len(ok) / wall * 60, 2) if wall > 0 else None,
        "latency_p50": percentile(latencies, 0.5),
        "latency_p95": percentile(latencies, 0.95),
        "latency_max": max(latencies) if latencies else None,
        "queue_mean": statistics.fmean(queues) if queues else None,
        "queue_max": max(queues) if queues else None,
        # MuseTalk render seconds per second of reply audio (the Phase 1 avatar baseline).
        "musetalk_seconds_per_speech_second": (sum(renders) / sum(speech)) if renders and speech else None,
        "avatar": avatar_statuses,
        "peaks": sampler.peaks if sampler else {},
        "records": records,
    }


def fmt(value, unit="s") -> str:
    return f"{value:.2f} {unit}".strip() if isinstance(value, (int, float)) else "-"


def print_table(levels: list[dict]) -> None:
    header = f"{'users':>5} {'ok':>5} {'429':>4} {'err':>4} {'p50':>9} {'p95':>9} {'max':>9} {'queue avg':>10} {'turns/min':>9} {'GPU peak':>10}"
    print(header)
    print("-" * len(header))
    for level in levels:
        peak = level["peaks"].get("gpu_memory_used_mb")
        print(f"{level['users']:>5} {level['ok']:>5} {level['busy_429']:>4} {sum(level['errors'].values()):>4} "
              f"{fmt(level['latency_p50']):>9} {fmt(level['latency_p95']):>9} {fmt(level['latency_max']):>9} "
              f"{fmt(level['queue_mean']):>10} {fmt(level['turns_per_minute'], ''):>9} "
              f"{(f'{peak / 1024:.1f} GB' if peak else '-'):>10}")
    for level in levels:
        for error, count in level["errors"].items():
            print(f"  {level['users']} users: {count} x {error}")
        if level["musetalk_seconds_per_speech_second"]:
            print(f"  {level['users']} users: MuseTalk {level['musetalk_seconds_per_speech_second']:.2f} s render "
                  f"per second of speech; avatar results {level['avatar']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--audio", type=Path, required=True, help="Recorded spoken question (2-5 s)")
    parser.add_argument("--users", default="1,2,4,8", help="Comma-separated concurrency levels")
    parser.add_argument("--turns", type=int, default=3, help="Turns per simulated user per level")
    parser.add_argument("--avatar", action="store_true", help="Request MuseTalk video for every turn")
    parser.add_argument("--pause", type=float, default=5.0, help="Seconds between levels")
    parser.add_argument("--user", help="Sign-in user name (password from STELLA_PASSWORD)")
    parser.add_argument("--insecure", action="store_true", help="Accept a self-signed HTTPS certificate")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--output", type=Path, help="JSON results (default output/load_test_<time>.json)")
    args = parser.parse_args()

    audio = args.audio.read_bytes()
    levels = [int(part) for part in args.users.split(",") if part.strip()]
    auth = None
    if args.user:
        password = os.environ.get("STELLA_PASSWORD")
        if not password:
            sys.exit("Set STELLA_PASSWORD for --user.")
        auth = (args.user, password)

    client = httpx.Client(base_url=args.url, timeout=httpx.Timeout(args.timeout, connect=10.0), auth=auth,
                          verify=not args.insecure, limits=httpx.Limits(max_connections=max(levels) + 4))
    health = client.get("/health").json()
    print(f"Orchestrator {args.url}: {health.get('status')}; services "
          + ", ".join(f"{k}={v.get('status')}" for k, v in (health.get("services") or {}).items())
          + f"; avatar={(health.get('avatar') or {}).get('status')}")

    results = []
    for index, users in enumerate(levels):
        if index:
            time.sleep(args.pause)
        print(f"Running {users} user(s) x {args.turns} turn(s)...", flush=True)
        results.append(run_level(client, audio, args.audio.name, users, args.turns, args.avatar))
    print()
    print_table(results)

    output = args.output or Path("output") / f"load_test_{time.strftime('%Y%m%d_%H%M%S')}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"url": args.url, "audio": str(args.audio), "avatar": args.avatar,
                                  "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "levels": results}, indent=2))
    print(f"\nFull results: {output}")


if __name__ == "__main__":
    main()
