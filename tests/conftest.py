"""Shared fixtures for the orchestrator tests (no Docker, no models, no GPU).

The real orchestrator app runs in-process (FastAPI TestClient); its service clients
are replaced by fakes that sleep for a configurable time and record how many calls
overlap, so concurrency limits can be checked exactly.

Run from the repo root:  python -m pytest tests
"""

import io
import threading
import time
import wave

import pytest
from fastapi.testclient import TestClient


def make_wav(seconds: float = 0.5, rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(b"\x00\x00" * int(seconds * rate))
    return buffer.getvalue()


class Tracker:
    """Counts calls in flight and remembers the peak."""

    def __init__(self):
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.calls = 0

    def __enter__(self):
        with self._lock:
            self.active += 1
            self.calls += 1
            self.peak = max(self.peak, self.active)

    def __exit__(self, *exc):
        with self._lock:
            self.active -= 1


class FakeService:
    def __init__(self, name: str, delay: float = 0.0):
        self.name = name
        self.delay = delay
        self.tracker = Tracker()
        self.voices: list = []

    def health(self):
        return {"service": self.name, "status": "ready"}

    def ensure_ready(self):
        return None

    def gpu(self):
        return None

    def close(self):
        return None

    def _work(self):
        with self.tracker:
            time.sleep(self.delay)

    # Whisper
    def transcribe(self, audio_path):
        self._work()
        return "hello stella", self.delay

    # Qwen3
    def generate(self, prompt, system_prompt=None, max_new_tokens=None, history=None):
        self._work()
        return f"reply to {prompt}", 5, self.delay

    def generate_with_metrics(self, prompt, system_prompt=None, max_new_tokens=None, history=None):
        response, tokens, seconds = self.generate(prompt, system_prompt, max_new_tokens, history)
        return {"response": response, "generated_tokens": tokens, "generation_seconds": seconds,
                "time_to_first_token_seconds": None, "tokens_per_second": None,
                "decode_tokens_per_second": None, "finish_reason": "stop", "backend": "fake"}

    # Kokoro
    def synthesize_wav(self, text, voice=None, speed=None):
        self._work()
        self.voices.append((voice, speed))
        return make_wav(), 0.5, self.delay


class FakeMuseTalk(FakeService):
    enabled = True

    def generate(self, wav, avatar_id):  # MuseTalkClient.generate signature
        self._work()
        return b"fake-mp4", {"timings": {"render_seconds": self.delay, "total_seconds": self.delay}}


@pytest.fixture
def orchestrator(monkeypatch, tmp_path):
    """Factory: orchestrator(env={...}, whisper=0.1, qwen=0.1, kokoro=0.1, musetalk=0.1) -> (client, fakes)."""
    opened = []

    def start(env: dict | None = None, whisper=0.0, qwen=0.0, kokoro=0.0, musetalk=0.0):
        monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
        avatars = tmp_path / "avatars"
        avatars.mkdir(exist_ok=True)
        monkeypatch.setenv("AVATARS_DIR", str(avatars))
        for key, value in (env or {}).items():
            monkeypatch.setenv(key, str(value))
        from app.orchestrator.main import app

        client = TestClient(app)
        client.__enter__()  # runs the lifespan (creates real clients, replaced below)
        opened.append(client)
        state = app.state
        fakes = {
            "whisper": FakeService("whisper", whisper),
            "qwen": FakeService("qwen", qwen),
            "kokoro": FakeService("kokoro", kokoro),
            "musetalk": FakeMuseTalk("musetalk", musetalk),
        }
        for name, fake in fakes.items():
            getattr(state, name).close()
            setattr(state, name, fake)
        return client, fakes

    yield start
    for client in opened:
        client.__exit__(None, None, None)


def post_turn(client, **form):
    data = {"history": "[]", "avatar": "false", **{k: str(v) for k, v in form.items()}}
    return client.post("/api/conversation/turn", files={"file": ("rec.webm", b"x" * 2000, "audio/webm")}, data=data)
