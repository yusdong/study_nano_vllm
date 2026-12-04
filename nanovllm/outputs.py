"""Per-request outputs and latency metrics (TTFT / TPOT / ITL / E2E).

Metric definitions (all timestamps are ``time.perf_counter()`` seconds):

* ``TTFT`` (time to first token)  : ``first_token_time - arrival_time``
* ``TPOT`` (time per output token): ``(last_token_time - first_token_time) / (num_completion_tokens - 1)``
* ``ITL``  (inter-token latency)  : per-step gaps between consecutive output tokens
* ``E2E``  (end-to-end latency)   : ``finish_time - arrival_time``
* ``queue_time``                  : ``first_scheduled_time - arrival_time``
"""

from dataclasses import dataclass, field
from itertools import pairwise
from statistics import mean, median


@dataclass(slots=True)
class RequestMetrics:
    """Timing information for a single request.

    Note that ``TTFT`` includes the queueing delay of the request: with offline
    batched inference (all requests submitted at once), requests scheduled in
    later prefill steps naturally observe a large TTFT. Use ``queue_time`` to
    tell queueing apart from computation.
    """

    arrival_time: float
    num_prompt_tokens: int = 0
    first_scheduled_time: float | None = None
    first_token_time: float | None = None
    last_token_time: float | None = None
    finish_time: float | None = None
    num_preemptions: int = 0
    token_timestamps: list[float] = field(default_factory=list)

    def record_token(self, timestamp: float, finished: bool = False) -> None:
        self.token_timestamps.append(timestamp)
        if self.first_token_time is None:
            self.first_token_time = timestamp
        self.last_token_time = timestamp
        if finished:
            self.finish_time = timestamp

    @property
    def num_completion_tokens(self) -> int:
        return len(self.token_timestamps)

    @property
    def queue_time(self) -> float | None:
        if self.first_scheduled_time is None:
            return None
        return self.first_scheduled_time - self.arrival_time

    @property
    def ttft(self) -> float | None:
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.arrival_time

    @property
    def tpot(self) -> float | None:
        if self.num_completion_tokens < 2:
            return None
        return (self.last_token_time - self.first_token_time) / (self.num_completion_tokens - 1)

    @property
    def itl(self) -> list[float]:
        return [b - a for a, b in pairwise(self.token_timestamps)]

    @property
    def e2e_latency(self) -> float | None:
        end = self.finish_time if self.finish_time is not None else self.last_token_time
        if end is None:
            return None
        return end - self.arrival_time


@dataclass(slots=True)
class StepOutput:
    """Incremental output of a single engine step for one request.

    ``metrics`` is a live reference to the sequence's :class:`RequestMetrics`
    object; it stops mutating once the request is finished. For requests that
    are still running, the object keeps being updated by subsequent steps.
    """

    request_id: int
    new_token_ids: list[int]
    num_completion_tokens: int
    finished: bool
    metrics: RequestMetrics


def _percentile(sorted_values: list[float], p: float) -> float:
    """Linear-interpolated percentile (same method as ``numpy.percentile``)."""
    if not sorted_values:
        return float("nan")
    k = (len(sorted_values) - 1) * p
    f = int(k)
    if f == k:
        return sorted_values[f]
    return sorted_values[f] + (k - f) * (sorted_values[f + 1] - sorted_values[f])


@dataclass(slots=True)
class Percentiles:
    num_samples: int
    mean: float
    median: float
    p90: float
    p99: float
    min: float
    max: float

    @classmethod
    def from_values(cls, values: list[float]) -> "Percentiles":
        assert values, "cannot compute percentiles of an empty list"
        values = sorted(values)
        return cls(
            num_samples=len(values),
            mean=mean(values),
            median=median(values),
            p90=_percentile(values, 0.90),
            p99=_percentile(values, 0.99),
            min=values[0],
            max=values[-1],
        )


@dataclass(slots=True)
class BenchmarkStats:
    """Aggregated latency statistics; every latency is in **milliseconds**.

    ``duration`` (seconds) is the wall-clock time of the benchmark loop, e.g.
    from the first request arrival to the last token of the last request.
    """

    duration_ms: float
    num_requests: int
    num_prompt_tokens: int
    num_output_tokens: int
    num_preemptions: int
    request_throughput: float      # requests / s
    output_token_throughput: float # output tokens / s
    total_token_throughput: float  # (prompt + output) tokens / s
    ttft: Percentiles | None
    tpot: Percentiles | None
    itl: Percentiles | None
    e2e_latency: Percentiles | None
    queue_time: Percentiles | None

    @classmethod
    def from_metrics(cls, metrics: list[RequestMetrics], duration: float) -> "BenchmarkStats":
        def percentile_of(getter) -> Percentiles | None:
            values = [v * 1000 for v in map(getter, metrics) if v is not None]
            return Percentiles.from_values(values) if values else None

        itl_values = [t * 1000 for m in metrics for t in m.itl]
        num_prompt_tokens = sum(m.num_prompt_tokens for m in metrics)
        num_output_tokens = sum(m.num_completion_tokens for m in metrics)
        duration_ms = duration * 1000
        return cls(
            duration_ms=duration_ms,
            num_requests=len(metrics),
            num_prompt_tokens=num_prompt_tokens,
            num_output_tokens=num_output_tokens,
            num_preemptions=sum(m.num_preemptions for m in metrics),
            request_throughput=len(metrics) / duration,
            output_token_throughput=num_output_tokens / duration,
            total_token_throughput=(num_prompt_tokens + num_output_tokens) / duration,
            ttft=percentile_of(lambda m: m.ttft),
            tpot=percentile_of(lambda m: m.tpot),
            itl=Percentiles.from_values(itl_values) if itl_values else None,
            e2e_latency=percentile_of(lambda m: m.e2e_latency),
            queue_time=percentile_of(lambda m: m.queue_time),
        )

    def summary(self) -> str:
        lines = [
            "=" * 78,
            f"{'Requests':<26}{self.num_requests}",
            f"{'Duration (s)':<26}{self.duration_ms / 1000:.2f}",
            f"{'Prompt tokens':<26}{self.num_prompt_tokens:,}",
            f"{'Output tokens':<26}{self.num_output_tokens:,}",
            f"{'Preemptions':<26}{self.num_preemptions}",
            f"{'Request throughput':<26}{self.request_throughput:.2f} req/s",
            f"{'Output token throughput':<26}{self.output_token_throughput:.2f} tok/s",
            f"{'Total token throughput':<26}{self.total_token_throughput:.2f} tok/s",
            "-" * 78,
            f"{'Latency (ms)':<12}{'N':>6}{'Mean':>12}{'Median':>12}{'P90':>12}{'P99':>12}{'Max':>12}",
        ]
        for name, p in (("TTFT", self.ttft), ("TPOT", self.tpot), ("ITL", self.itl), ("E2E", self.e2e_latency), ("Queue", self.queue_time)):
            if p is None:
                lines.append(f"{name:<12}{'0':>6}{'n/a':>12}")
            else:
                lines.append(f"{name:<12}{p.num_samples:>6}{p.mean:>12.2f}{p.median:>12.2f}{p.p90:>12.2f}{p.p99:>12.2f}{p.max:>12.2f}")
        lines.append("=" * 78)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        def as_dict(p: Percentiles | None) -> dict | None:
            if p is None:
                return None
            return {
                "num_samples": p.num_samples,
                "mean": round(p.mean, 3),
                "median": round(p.median, 3),
                "p90": round(p.p90, 3),
                "p99": round(p.p99, 3),
                "min": round(p.min, 3),
                "max": round(p.max, 3),
            }

        return {
            "duration_ms": round(self.duration_ms, 3),
            "num_requests": self.num_requests,
            "num_prompt_tokens": self.num_prompt_tokens,
            "num_output_tokens": self.num_output_tokens,
            "num_preemptions": self.num_preemptions,
            "request_throughput": round(self.request_throughput, 3),
            "output_token_throughput": round(self.output_token_throughput, 3),
            "total_token_throughput": round(self.total_token_throughput, 3),
            "ttft_ms": as_dict(self.ttft),
            "tpot_ms": as_dict(self.tpot),
            "itl_ms": as_dict(self.itl),
            "e2e_latency_ms": as_dict(self.e2e_latency),
            "queue_time_ms": as_dict(self.queue_time),
        }
