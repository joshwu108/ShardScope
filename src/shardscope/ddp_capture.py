"""Trace capture contract: schedule, activity set and marker names.

Status: IMPLEMENTED for the Modal DDP experiment (2026-12-03). The values
below are the GATE 2.1-2.4 decisions recorded in
planning/modal-ddp-experiment.md, delegated to the agent by the student in
that session and subject to the student's review before commit (this file is
listed under ``gpu_review_required``). ``tests/test_capture.py`` pins them.

* GATE 2.1 schedule: wait 5, warmup 5, active 5, repeat 1 -- fifteen
  profiled steps, taken *after* the same warmup the benchmark uses.
* GATE 2.2 activities: CPU and CUDA. No shapes, memory or stacks -- each
  adds overhead and trace size, and this experiment asks the trace only
  where time goes, not why an operator is slow.
* GATE 2.3 markers: ``ss.step`` wraps a whole training step; the phase
  markers wrap the loader wait, the host-to-device copy, forward, backward
  and the optimizer step. Rules and the trace parser key off these names.
* GATE 2.4 layout: one gzipped Chrome trace per rank,
  ``traces/rank{r}.pt.trace.json.gz`` inside the run directory.

Profiled runs are diagnostics (requirement SS-04): nothing captured under
this profiler is a throughput figure. The unprofiled benchmark path never
calls :func:`build_profiler`.

torch is imported lazily so the contract itself can be read on any host.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "MARKERS",
    "PROFILE_MEMORY",
    "RECORD_SHAPES",
    "SCHEDULE",
    "WITH_STACK",
    "Markers",
    "Schedule",
    "build_profiler",
    "profiled_step_count",
    "trace_filename",
]


@dataclass(frozen=True)
class Schedule:
    """``torch.profiler.schedule`` arguments (GATE 2.1)."""

    wait: int
    warmup: int
    active: int
    repeat: int


@dataclass(frozen=True)
class Markers:
    """``record_function`` label names (GATE 2.3)."""

    step: str
    data_wait: str
    h2d_copy: str
    forward: str
    backward: str
    optimizer_step: str

    def phases(self) -> tuple[str, ...]:
        """The phase markers, i.e. every marker except the enclosing step."""
        return (self.data_wait, self.h2d_copy, self.forward, self.backward, self.optimizer_step)


SCHEDULE = Schedule(wait=5, warmup=5, active=5, repeat=1)
MARKERS = Markers(
    step="ss.step",
    data_wait="ss.data_wait",
    h2d_copy="ss.h2d_copy",
    forward="ss.forward",
    backward="ss.backward",
    optimizer_step="ss.optimizer_step",
)
RECORD_SHAPES = False
PROFILE_MEMORY = False
WITH_STACK = False


def profiled_step_count(schedule: Schedule = SCHEDULE) -> int:
    """Steps the profiled window must run for the schedule to complete."""
    return (schedule.wait + schedule.warmup + schedule.active) * schedule.repeat


def trace_filename(rank: int) -> str:
    """Per-rank trace file name (GATE 2.4)."""
    return f"rank{rank}.pt.trace.json.gz"


def build_profiler(*, trace_dir: str | Path, rank: int) -> Any:
    """A ``torch.profiler.profile`` configured by this contract.

    The trace is exported when the schedule's active phase completes; the
    caller must call ``prof.step()`` once per training step for
    :func:`profiled_step_count` steps.
    """
    import torch
    from torch.profiler import ProfilerActivity, profile, schedule

    target = Path(trace_dir)
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    def export(prof: Any) -> None:
        target.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(target / trace_filename(rank)))

    return profile(
        activities=activities,
        schedule=schedule(
            wait=SCHEDULE.wait,
            warmup=SCHEDULE.warmup,
            active=SCHEDULE.active,
            repeat=SCHEDULE.repeat,
        ),
        on_trace_ready=export,
        record_shapes=RECORD_SHAPES,
        profile_memory=PROFILE_MEMORY,
        with_stack=WITH_STACK,
    )
