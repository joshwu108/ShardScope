"""Chrome-trace reader for the per-rank traces the DDP experiment exports.

Status: IMPLEMENTED (2026-12-03) against the capture contract in
:mod:`shardscope.capture`. One trace is one rank; events are normalized onto
``step_index`` within that rank, never onto cross-rank wall-clock time (PRD
v2.0 section 8).

Device time is reported as the length of the *union* of event intervals,
and overlap as the length of an *intersection*. Kernels, copies and NCCL
collectives run concurrently on different streams, so adding their durations
would overstate busy time (PRD v2.0 section 4).

Each step's device window comes from the ``gpu_user_annotation`` events
Kineto mirrors onto the device timeline for the ``ss.step`` marker, matched
to the host annotation by Kineto's ``External id`` when present, by order
otherwise. When no device annotation exists the host window is used and the
step says so (``device_source == "host_fallback"``), because host and device
timelines are offset by however far the CPU runs ahead.

A trace with no device events at all reports every device-side quantity as
``NOT_OBSERVED`` rather than as zero.
"""

from __future__ import annotations

import gzip
import json
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shardscope.ddp_capture import MARKERS
from shardscope.env import NOT_OBSERVED

__all__ = [
    "NOT_OBSERVED",
    "ChromeTrace",
    "Interval",
    "StepBreakdown",
    "StepWindow",
    "TraceAnalysis",
    "analyze_trace",
    "intersection_duration",
    "load_chrome_trace",
    "merge_intervals",
    "step_windows",
    "union_duration",
]

#: Categories Kineto uses for host-side ``record_function`` labels. Older
#: builds filed them under ``cpu_op``; current ones under ``user_annotation``.
HOST_ANNOTATION_CATEGORIES = frozenset({"user_annotation", "cpu_op"})
DEVICE_ANNOTATION_CATEGORY = "gpu_user_annotation"
DEVICE_EVENT_CATEGORIES = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})

_DEVICE_FIELDS = (
    "gpu_busy_ms",
    "gpu_idle_ms",
    "compute_kernel_ms",
    "nccl_kernel_ms",
    "nccl_compute_overlap_ms",
    "nccl_exposed_ms",
    "memcpy_ms",
)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open ``[start, end)`` span in trace microseconds."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Union of the intervals as sorted, non-overlapping spans."""
    merged: list[Interval] = []
    for interval in sorted(intervals):
        if merged and interval.start <= merged[-1].end:
            last = merged[-1]
            merged[-1] = Interval(last.start, max(last.end, interval.end))
        else:
            merged.append(interval)
    return tuple(merged)


def union_duration(intervals: Iterable[Interval]) -> float:
    """Total time covered by at least one interval."""
    return sum(interval.duration for interval in merge_intervals(intervals))


def intersection_duration(first: Iterable[Interval], second: Iterable[Interval]) -> float:
    """Total time covered by both unions at once."""
    a = merge_intervals(first)
    b = merge_intervals(second)
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        start = max(a[i].start, b[j].start)
        end = min(a[i].end, b[j].end)
        if end > start:
            total += end - start
        if a[i].end < b[j].end:
            i += 1
        else:
            j += 1
    return total


def _clip(intervals: Iterable[Interval], window: Interval) -> tuple[Interval, ...]:
    clipped = []
    for interval in intervals:
        start = max(interval.start, window.start)
        end = min(interval.end, window.end)
        if end > start:
            clipped.append(Interval(start, end))
    return tuple(clipped)


@dataclass(frozen=True)
class ChromeTrace:
    """A loaded trace file: its path and every raw event."""

    path: Path
    events: tuple[dict[str, Any], ...]


def load_chrome_trace(path: str | Path) -> ChromeTrace:
    """Read a ``.json`` or ``.json.gz`` Chrome trace."""
    target = Path(path)
    opener = gzip.open if target.suffix == ".gz" else open
    with opener(target, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    events = payload.get("traceEvents") if isinstance(payload, Mapping) else payload
    if not isinstance(events, list):
        raise ValueError(f"{target} is not a Chrome trace: no traceEvents list")
    return ChromeTrace(path=target, events=tuple(e for e in events if isinstance(e, dict)))


def _complete_events(events: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Events with a start and a duration (``ph == "X"``); flows are dropped."""
    kept = []
    for event in events:
        if event.get("ph") != "X":
            continue
        ts, dur = event.get("ts"), event.get("dur")
        if isinstance(ts, (int, float)) and isinstance(dur, (int, float)):
            kept.append(event)
    return kept


def _interval(event: Mapping[str, Any]) -> Interval:
    return Interval(float(event["ts"]), float(event["ts"]) + float(event["dur"]))


def _external_id(event: Mapping[str, Any]) -> Any:
    args = event.get("args")
    return args.get("External id") if isinstance(args, Mapping) else None


@dataclass(frozen=True)
class StepWindow:
    """One ``ss.step`` occurrence on the host and on the device timeline."""

    step_index: int
    host: Interval
    device: Interval
    #: ``gpu_user_annotation`` when the device span came from the trace,
    #: ``host_fallback`` when the host span had to stand in for it.
    device_source: str


def step_windows(
    events: Iterable[Mapping[str, Any]], marker: str = MARKERS.step
) -> tuple[StepWindow, ...]:
    """Locate every step in order, pairing host and device annotations."""
    complete = _complete_events(events)
    host = sorted(
        (
            e
            for e in complete
            if e.get("name") == marker and e.get("cat") in HOST_ANNOTATION_CATEGORIES
        ),
        key=lambda e: e["ts"],
    )
    if not host:
        raise ValueError(
            f"trace has no {marker!r} host annotation; it was not captured under the "
            "shardscope.capture contract"
        )
    device = sorted(
        (
            e
            for e in complete
            if e.get("name") == marker and e.get("cat") == DEVICE_ANNOTATION_CATEGORY
        ),
        key=lambda e: e["ts"],
    )

    by_external: dict[Any, list[Interval]] = {}
    for event in device:
        key = _external_id(event)
        if key is not None:
            by_external.setdefault(key, []).append(_interval(event))

    windows = []
    for index, host_event in enumerate(host):
        host_span = _interval(host_event)
        key = _external_id(host_event)
        if key is not None and key in by_external:
            spans = by_external[key]
            span = Interval(min(s.start for s in spans), max(s.end for s in spans))
            source = DEVICE_ANNOTATION_CATEGORY
        elif not by_external and len(device) == len(host):
            span = _interval(device[index])
            source = DEVICE_ANNOTATION_CATEGORY
        else:
            span = host_span
            source = "host_fallback"
        windows.append(StepWindow(index, host_span, span, source))
    return tuple(windows)


@dataclass(frozen=True)
class StepBreakdown:
    """Where one step's time went, per the union/intersection rules above.

    Device fields are floats in milliseconds, or ``NOT_OBSERVED`` when the
    trace holds no device events at all. ``host_markers_ms`` maps each phase
    marker to its host-side duration, or ``None`` if that marker is absent
    from this step.
    """

    step_index: int
    device_source: str
    span_ms: float
    host_span_ms: float
    gpu_busy_ms: float | str
    gpu_idle_ms: float | str
    compute_kernel_ms: float | str
    nccl_kernel_ms: float | str
    nccl_compute_overlap_ms: float | str
    nccl_exposed_ms: float | str
    memcpy_ms: float | str
    host_markers_ms: dict[str, float | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "device_source": self.device_source,
            "span_ms": self.span_ms,
            "host_span_ms": self.host_span_ms,
            **{name: getattr(self, name) for name in _DEVICE_FIELDS},
            "host_markers_ms": dict(self.host_markers_ms),
        }


def _is_nccl(event: Mapping[str, Any]) -> bool:
    return event.get("cat") == "kernel" and "nccl" in str(event.get("name", "")).lower()


def _host_marker_durations(
    complete: Sequence[Mapping[str, Any]], window: Interval
) -> dict[str, float | None]:
    durations: dict[str, float | None] = {}
    for marker in MARKERS.phases():
        total = 0.0
        seen = False
        for event in complete:
            if event.get("name") != marker or event.get("cat") not in HOST_ANNOTATION_CATEGORIES:
                continue
            span = _interval(event)
            if span.start >= window.start and span.end <= window.end:
                total += span.duration
                seen = True
        durations[marker] = total / 1000.0 if seen else None
    return durations


def _breakdown(
    complete: Sequence[Mapping[str, Any]], window: StepWindow, device_observed: bool
) -> StepBreakdown:
    host_markers = _host_marker_durations(complete, window.host)
    if not device_observed:
        return StepBreakdown(
            step_index=window.step_index,
            device_source=window.device_source,
            span_ms=window.device.duration / 1000.0,
            host_span_ms=window.host.duration / 1000.0,
            host_markers_ms=host_markers,
            **{name: NOT_OBSERVED for name in _DEVICE_FIELDS},
        )

    device_events = [e for e in complete if e.get("cat") in DEVICE_EVENT_CATEGORIES]
    all_spans = _clip((_interval(e) for e in device_events), window.device)
    compute = _clip(
        (_interval(e) for e in device_events if e.get("cat") == "kernel" and not _is_nccl(e)),
        window.device,
    )
    nccl = _clip((_interval(e) for e in device_events if _is_nccl(e)), window.device)
    memcpy = _clip(
        (_interval(e) for e in device_events if e.get("cat") == "gpu_memcpy"), window.device
    )
    busy = union_duration(all_spans)
    nccl_total = union_duration(nccl)
    overlap = intersection_duration(nccl, compute)
    span = window.device.duration
    return StepBreakdown(
        step_index=window.step_index,
        device_source=window.device_source,
        span_ms=span / 1000.0,
        host_span_ms=window.host.duration / 1000.0,
        gpu_busy_ms=busy / 1000.0,
        gpu_idle_ms=max(0.0, span - busy) / 1000.0,
        compute_kernel_ms=union_duration(compute) / 1000.0,
        nccl_kernel_ms=nccl_total / 1000.0,
        nccl_compute_overlap_ms=overlap / 1000.0,
        nccl_exposed_ms=(nccl_total - overlap) / 1000.0,
        memcpy_ms=union_duration(memcpy) / 1000.0,
        host_markers_ms=host_markers,
    )


@dataclass(frozen=True)
class TraceAnalysis:
    """Per-step breakdowns for one rank's trace."""

    path: Path
    device_events_observed: bool
    steps: tuple[StepBreakdown, ...]

    @property
    def step_count(self) -> int:
        return len(self.steps)

    def median(self, name: str) -> float | str:
        """Median of a step field, or ``NOT_OBSERVED`` when it is unobservable."""
        if name in _DEVICE_FIELDS and not self.device_events_observed:
            return NOT_OBSERVED
        return statistics.median(float(getattr(step, name)) for step in self.steps)

    def median_host_marker(self, marker: str) -> float | None:
        values = [s.host_markers_ms.get(marker) for s in self.steps]
        present = [v for v in values if v is not None]
        return statistics.median(present) if present else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "device_events_observed": self.device_events_observed,
            "step_count": self.step_count,
            "device_source": self.steps[0].device_source if self.steps else None,
            "medians_ms": {
                "span_ms": self.median("span_ms"),
                "host_span_ms": self.median("host_span_ms"),
                **{name: self.median(name) for name in _DEVICE_FIELDS},
            },
            "median_host_markers_ms": {m: self.median_host_marker(m) for m in MARKERS.phases()},
            "steps": [step.to_dict() for step in self.steps],
        }


def analyze_trace(path: str | Path) -> TraceAnalysis:
    """Load one rank's trace and break every ``ss.step`` down."""
    trace = load_chrome_trace(path)
    complete = _complete_events(trace.events)
    windows = step_windows(complete)
    device_observed = any(e.get("cat") in DEVICE_EVENT_CATEGORIES for e in complete)
    steps = tuple(_breakdown(complete, window, device_observed) for window in windows)
    return TraceAnalysis(path=trace.path, device_events_observed=device_observed, steps=steps)
