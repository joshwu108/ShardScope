"""Throughput, speedup and efficiency arithmetic for the DDP experiment.

Every function here is pure. A missing input yields ``None``, never ``0``
(PRD v2.0 section 8 "Guardrails"): a zero speedup is a measurement, an
absent one is not.
"""

import math

import pytest

from shardscope.ddp_metrics import (
    ScalingRow,
    examples_per_second,
    relative_change,
    scaling_efficiency,
    scaling_table,
    speedup,
    summarize_values,
)


def test_examples_per_second_uses_global_batch_and_wall_time():
    # 100 steps x 64 per GPU x 4 GPUs = 25_600 examples in 10 s.
    assert examples_per_second(
        measured_steps=100, per_gpu_batch=64, world_size=4, wall_seconds=10.0
    ) == pytest.approx(2560.0)


def test_examples_per_second_rejects_non_positive_wall_time():
    with pytest.raises(ValueError, match="wall_seconds"):
        examples_per_second(measured_steps=1, per_gpu_batch=1, world_size=1, wall_seconds=0.0)


def test_speedup_is_candidate_over_baseline():
    assert speedup(baseline=1000.0, candidate=1500.0) == pytest.approx(1.5)


def test_speedup_is_none_when_either_side_missing():
    assert speedup(baseline=None, candidate=1500.0) is None
    assert speedup(baseline=1000.0, candidate=None) is None


def test_scaling_efficiency_divides_speedup_by_world_size():
    assert scaling_efficiency(single=1000.0, multi=3600.0, world_size=4) == pytest.approx(0.9)


def test_scaling_efficiency_is_none_without_single_gpu_reference():
    assert scaling_efficiency(single=None, multi=3600.0, world_size=4) is None


def test_relative_change_is_signed_fraction_of_before():
    assert relative_change(before=100.0, after=122.0) == pytest.approx(0.22)
    assert relative_change(before=100.0, after=90.0) == pytest.approx(-0.10)
    assert relative_change(before=None, after=90.0) is None


def test_summarize_values_reports_spread_and_count():
    stats = summarize_values([1000.0, 1100.0, 900.0])
    assert stats.n == 3
    assert stats.median == pytest.approx(1000.0)
    assert stats.min == pytest.approx(900.0)
    assert stats.max == pytest.approx(1100.0)
    assert stats.mean == pytest.approx(1000.0)
    assert stats.stdev == pytest.approx(100.0)
    assert stats.cv == pytest.approx(0.1)


def test_summarize_single_value_has_no_spread():
    stats = summarize_values([1234.5])
    assert stats.n == 1
    assert stats.median == pytest.approx(1234.5)
    assert stats.stdev is None
    assert stats.cv is None


def test_summarize_values_refuses_empty_and_non_finite():
    with pytest.raises(ValueError):
        summarize_values([])
    with pytest.raises(ValueError):
        summarize_values([1.0, math.nan])


def test_scaling_table_computes_speedup_and_efficiency_against_one_gpu():
    rows = scaling_table({1: [1000.0, 1020.0], 2: [1900.0], 4: [3500.0, 3700.0, 3600.0]})
    assert [row.world_size for row in rows] == [1, 2, 4]
    one, two, four = rows
    assert isinstance(one, ScalingRow)
    assert one.speedup == pytest.approx(1.0)
    assert one.efficiency == pytest.approx(1.0)
    assert two.speedup == pytest.approx(1900.0 / 1010.0)
    assert four.rate.median == pytest.approx(3600.0)
    assert four.efficiency == pytest.approx(3600.0 / 1010.0 / 4)


def test_scaling_table_marks_speedup_unavailable_without_single_gpu_row():
    (two,) = scaling_table({2: [1900.0]})
    assert two.speedup is None
    assert two.efficiency is None
    assert two.rate.median == pytest.approx(1900.0)
