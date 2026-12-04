"""The capture contract: schedule, activity set and marker names.

These are the GATE 2.1-2.3 values recorded for the Modal DDP experiment on
2026-12-03 (planning/modal-ddp-experiment.md). Pinning them in a test means
a change to what a trace *means* shows up as a failing test, not a silent
difference between two runs.
"""

import pytest

from shardscope import ddp_capture as capture


def test_schedule_is_the_recorded_one():
    assert (
        capture.SCHEDULE.wait,
        capture.SCHEDULE.warmup,
        capture.SCHEDULE.active,
        capture.SCHEDULE.repeat,
    ) == (5, 5, 5, 1)
    assert capture.profiled_step_count() == 15


def test_marker_names_are_namespaced_and_stable():
    assert capture.MARKERS.step == "ss.step"
    assert set(capture.MARKERS.phases()) == {
        "ss.data_wait",
        "ss.h2d_copy",
        "ss.forward",
        "ss.backward",
        "ss.optimizer_step",
    }


def test_trace_filename_is_per_rank_gzipped_chrome_trace():
    assert capture.trace_filename(rank=3) == "rank3.pt.trace.json.gz"


def test_build_profiler_exports_to_the_trace_directory(tmp_path):
    torch = pytest.importorskip("torch")
    trace_dir = tmp_path / "traces"
    with capture.build_profiler(trace_dir=trace_dir, rank=0) as prof:
        for _ in range(capture.profiled_step_count()):
            with torch.profiler.record_function(capture.MARKERS.step):
                torch.ones(4).sum()
            prof.step()
    assert (trace_dir / capture.trace_filename(0)).is_file()
