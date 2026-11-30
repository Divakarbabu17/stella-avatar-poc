"""Concurrency limits for conversation turns (Phase 1: several users at once).

Replaces the old global turn lock. Two levels:

    TurnGate   how many turns the orchestrator accepts at once (MAX_ACTIVE_TURNS).
               A turn beyond that is refused at once with HTTP 429 + Retry-After,
               so the server never builds an unbounded backlog.
    Stage      how many calls may run at once against one model service
               (STAGE_LIMIT_WHISPER / _QWEN / _KOKORO / _MUSETALK). An admitted turn
               waits here for a free slot, up to a timeout, instead of failing.

Waiting is first come, mostly first served (threading.Semaphore does not guarantee
strict FIFO order). The services keep their own internal locks; these limits only
decide how much work the orchestrator sends them at the same time, and make the
queue visible (System status panel, /metrics, per-turn timings).
"""

import threading
import time
from contextlib import contextmanager

from ..services import ServiceUnavailableError


class StageBusy(ServiceUnavailableError):
    """No slot became free within the queue timeout."""


class Stage:
    def __init__(self, name: str, limit: int, on_wait=None):
        if limit < 1:
            raise ValueError(f"Concurrency limit for {name} must be at least 1, not {limit}.")
        self.name = name
        self.limit = limit
        self._semaphore = threading.BoundedSemaphore(limit)
        self._lock = threading.Lock()
        self._running = 0
        self._waiting = 0
        self._on_wait = on_wait  # callback(stage_name, seconds) for metrics

    @contextmanager
    def slot(self, timeout: float):
        """Hold one slot for the duration of the block; yields the seconds spent waiting.

        Raises StageBusy if no slot is free within `timeout` seconds (0 = do not wait).
        """
        with self._lock:
            self._waiting += 1
        started_at = time.perf_counter()
        acquired = self._semaphore.acquire(timeout=timeout) if timeout > 0 else self._semaphore.acquire(blocking=False)
        waited = time.perf_counter() - started_at
        with self._lock:
            self._waiting -= 1
            if acquired:
                self._running += 1
        if self._on_wait:
            self._on_wait(self.name, waited)
        if not acquired:
            raise StageBusy(f"{self.name} is busy: no free slot within {timeout:.0f} s.")
        try:
            yield waited
        finally:
            with self._lock:
                self._running -= 1
            self._semaphore.release()

    def snapshot(self) -> dict:
        with self._lock:
            return {"limit": self.limit, "running": self._running, "waiting": self._waiting}


class TurnGate:
    """Admission for whole turns: enter() never waits."""

    def __init__(self, limit: int):
        self._stage = Stage("turns", limit)

    @contextmanager
    def enter(self):
        """Raises StageBusy at once when MAX_ACTIVE_TURNS turns are already active."""
        with self._stage.slot(0):
            yield

    def snapshot(self) -> dict:
        snap = self._stage.snapshot()
        return {"limit": snap["limit"], "active": snap["running"]}


class StageLimiter:
    """One Stage per model service, plus the turn gate."""

    def __init__(self, limits: dict[str, int], max_active_turns: int, queue_timeout: float, on_wait=None):
        self.stages = {name: Stage(name, limit, on_wait) for name, limit in limits.items()}
        self.turns = TurnGate(max_active_turns)
        self.queue_timeout = queue_timeout

    def proxy(self, client, stage: str, methods: tuple[str, ...], waits: dict[str, float]):
        return StageProxy(client, self.stages[stage], self.queue_timeout, methods, waits)

    def snapshot(self) -> dict:
        return {"turns": self.turns.snapshot(), "stages": {name: s.snapshot() for name, s in self.stages.items()}}


class StageProxy:
    """Wraps a service client: the listed methods run inside a stage slot.

    Every other attribute passes straight through, so the proxy can be handed to
    app.services.voice.process_voice in place of the client. Time spent waiting
    for a slot is added to `waits[stage]`.
    """

    def __init__(self, client, stage: Stage, timeout: float, methods: tuple[str, ...], waits: dict[str, float]):
        self._client = client
        self._stage = stage
        self._timeout = timeout
        self._methods = methods
        self._waits = waits

    def __getattr__(self, name):
        value = getattr(self._client, name)
        if name not in self._methods:
            return value

        def limited(*args, **kwargs):
            with self._stage.slot(self._timeout) as waited:
                self._waits[self._stage.name] = self._waits.get(self._stage.name, 0.0) + waited
                return value(*args, **kwargs)

        return limited
