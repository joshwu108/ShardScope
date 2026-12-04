"""Throughput, speedup and efficiency arithmetic for distributed runs.

Formulas (planning/modal-ddp-experiment.md, section 1-2; weak scaling):

* ``examples/s = measured_steps * per_gpu_batch * world_size / wall_seconds``
  where ``wall_seconds`` is the longest per-rank interval of one measured
  window (so a slow rank lengthens the window, as it does in training).
* ``speedup(N) = median rate at N GPUs / median rate at 1 GPU``
* ``efficiency(N) = speedup(N) / N``
* ``relative_change = (after - before) / before``

A quantity that cannot be computed -- no single-GPU reference, no candidate
run -- is ``None``, never ``0`` (PRD v2.0 section 8). Every function here is
pure and stdlib-only so the analysis is reproducible without torch.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "ScalingRow",
    "ValueStats",
    "examples_per_second",
    "relative_change",
    "scaling_efficiency",
    "scaling_table",
    "speedup",
    "summarize_values",
]


@dataclass(frozen=True)
class ValueStats:
    """Descriptive statistics over repeated measurements of one quantity."""

    n: int
    median: float
    mean: float
    min: float
    max: float
    #: Sample standard deviation; ``None`` with fewer than two values.
    stdev: float | None
    #: Coefficient of variation (stdev / mean); ``None`` when stdev is.
    cv: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_values(values: Sequence[float]) -> ValueStats:
    """Summarize repeated measurements. Refuses empty or non-finite input."""
    data = [float(value) for value in values]
    if not data:
        raise ValueError("refusing to summarize an empty list of measurements")
    if any(not math.isfinite(value) for value in data):
        raise ValueError(f"measurements must be finite numbers, got {data}")
    mean = statistics.fmean(data)
    stdev = statistics.stdev(data) if len(data) >= 2 else None
    cv = stdev / mean if stdev is not None and mean != 0 else None
    return ValueStats(
        n=len(data),
        median=statistics.median(data),
        mean=mean,
        min=min(data),
        max=max(data),
        stdev=stdev,
        cv=cv,
    )


def examples_per_second(
    *, measured_steps: int, per_gpu_batch: int, world_size: int, wall_seconds: float
) -> float:
    """End-to-end throughput of one measured window across all ranks."""
    for name, value in (
        ("measured_steps", measured_steps),
        ("per_gpu_batch", per_gpu_batch),
        ("world_size", world_size),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if not wall_seconds > 0:
        raise ValueError(f"wall_seconds must be positive, got {wall_seconds}")
    return measured_steps * per_gpu_batch * world_size / wall_seconds


def speedup(*, baseline: float | None, candidate: float | None) -> float | None:
    """``candidate / baseline``; ``None`` if either side is unavailable."""
    if baseline is None or candidate is None:
        return None
    if baseline <= 0:
        raise ValueError(f"baseline rate must be positive, got {baseline}")
    return candidate / baseline


def scaling_efficiency(
    *, single: float | None, multi: float | None, world_size: int
) -> float | None:
    """Speedup over the single-GPU rate divided by the GPU count."""
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    ratio = speedup(baseline=single, candidate=multi)
    return None if ratio is None else ratio / world_size


def relative_change(*, before: float | None, after: float | None) -> float | None:
    """Signed fractional change from ``before`` to ``after``."""
    if before is None or after is None:
        return None
    if before == 0:
        raise ValueError("relative change from a zero baseline is undefined")
    return (after - before) / before


@dataclass(frozen=True)
class ScalingRow:
    """One GPU count of a weak-scaling table."""

    world_size: int
    rate: ValueStats
    speedup: float | None
    efficiency: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_size": self.world_size,
            "rate": self.rate.to_dict(),
            "speedup": self.speedup,
            "efficiency": self.efficiency,
        }


def scaling_table(rates_by_world_size: Mapping[int, Sequence[float]]) -> tuple[ScalingRow, ...]:
    """Median-based speedup and efficiency per GPU count, against the 1-GPU row.

    Without a single-GPU row every speedup and efficiency is ``None``; the
    rates themselves are still reported.
    """
    stats = {
        world_size: summarize_values(rates)
        for world_size, rates in rates_by_world_size.items()
        if len(rates) > 0
    }
    single = stats[1].median if 1 in stats else None
    return tuple(
        ScalingRow(
            world_size=world_size,
            rate=stats[world_size],
            speedup=speedup(baseline=single, candidate=stats[world_size].median),
            efficiency=scaling_efficiency(
                single=single, multi=stats[world_size].median, world_size=world_size
            ),
        )
        for world_size in sorted(stats)
    )
