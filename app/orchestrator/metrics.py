"""Prometheus metrics for the orchestrator: GET /metrics (text exposition format).

    stella_turns_total{outcome}                 conversation turns: ok, no_speech,
                                                failed_transcription/_generation/_synthesis
    stella_busy_rejections_total                turns refused with HTTP 429 (MAX_ACTIVE_TURNS)
    stella_turn_seconds                         server time per successful turn
    stella_stage_seconds{stage}                 model time per call, as measured by the service
    stella_queue_wait_seconds{stage}            time spent waiting for a stage slot
    stella_avatar_renders_total{status}         ready, unavailable, busy, failed
    stella_active_turns / stella_max_active_turns
    stella_stage_running{stage} / _waiting / _limit   current slots per model service

Own registry (not the global default), so tests can create several apps.
Scrape it from Prometheus on the Compose network: http://orchestrator:8000/metrics.
"""

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily

STAGE_BUCKETS = (0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30, 60, 120)
TURN_BUCKETS = (0.5, 1, 2, 3, 5, 8, 13, 20, 30, 45, 60, 90, 120, 180)
QUEUE_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120)


class _LoadCollector:
    """Current load, read from the limiter at scrape time."""

    def __init__(self, snapshot):
        self._snapshot = snapshot

    def collect(self):
        load = self._snapshot()
        yield GaugeMetricFamily("stella_active_turns", "Conversation turns in progress.", value=load["turns"]["active"])
        yield GaugeMetricFamily("stella_max_active_turns", "MAX_ACTIVE_TURNS.", value=load["turns"]["limit"])
        for key, help_text in (("running", "Calls running per model service."),
                               ("waiting", "Calls waiting for a slot per model service."),
                               ("limit", "Concurrency limit per model service (STAGE_LIMIT_*).")):
            family = GaugeMetricFamily(f"stella_stage_{key}", help_text, labels=["stage"])
            for stage, values in load["stages"].items():
                family.add_metric([stage], values[key])
            yield family


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        r = self.registry
        self.turns = Counter("stella_turns", "Conversation turns by outcome.", ["outcome"], registry=r)
        self.busy = Counter("stella_busy_rejections", "Turns refused because MAX_ACTIVE_TURNS were active.", registry=r)
        self.turn_seconds = Histogram("stella_turn_seconds", "Server time per successful conversation turn.",
                                      buckets=TURN_BUCKETS, registry=r)
        self.stage_seconds = Histogram("stella_stage_seconds", "Model time per call, measured by the service.",
                                       ["stage"], buckets=STAGE_BUCKETS, registry=r)
        self.queue_seconds = Histogram("stella_queue_wait_seconds", "Time waiting for a free slot per model service.",
                                       ["stage"], buckets=QUEUE_BUCKETS, registry=r)
        self.avatar = Counter("stella_avatar_renders", "Avatar render attempts by result.", ["status"], registry=r)

    def watch(self, snapshot) -> None:
        """Expose the limiter's current load (call once, with limiter.snapshot)."""
        self.registry.register(_LoadCollector(snapshot))

    def observe_wait(self, stage: str, seconds: float) -> None:
        self.queue_seconds.labels(stage).observe(seconds)

    def observe_stage(self, stage: str, seconds) -> None:
        if isinstance(seconds, (int, float)) and seconds >= 0:
            self.stage_seconds.labels(stage).observe(seconds)

    def observe_avatar(self, result: dict | None) -> None:
        if not result or result.get("status") in (None, "off", "disabled"):
            return
        self.avatar.labels("busy" if result.get("busy") else result["status"]).inc()

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
