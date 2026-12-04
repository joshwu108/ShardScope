"""Chrome-trace parsing for the DDP experiment (``shardscope.ddp_trace``).

The fixtures below are hand-written ``traceEvents`` in the shape
``torch.profiler.profile.export_chrome_trace`` writes: complete events
(``ph == "X"``) with microsecond ``ts``/``dur`` and a ``cat`` of
``cpu_op``/``user_annotation`` on the host side and ``kernel``/
``gpu_memcpy``/``gpu_user_annotation`` on the device side.

Durations of overlapping device events are never summed: busy time is the
length of their *union*, and overlap is the length of an *intersection*
(PRD v2.0 section 4, "Important measurement invariant").
"""

import gzip
import json

import pytest

from shardscope.ddp_trace import (
    NOT_OBSERVED,
    Interval,
    analyze_trace,
    intersection_duration,
    load_chrome_trace,
    merge_intervals,
    step_windows,
    union_duration,
)


def test_merge_intervals_unions_overlaps_and_sorts():
    merged = merge_intervals([Interval(5, 9), Interval(0, 2), Interval(1, 3), Interval(9, 10)])
    assert merged == (Interval(0, 3), Interval(5, 10))


def test_union_duration_does_not_double_count():
    assert union_duration([Interval(0, 10), Interval(5, 15)]) == pytest.approx(15)
    assert union_duration([]) == 0.0


def test_intersection_duration_measures_overlap_between_two_unions():
    compute = [Interval(0, 10), Interval(20, 30)]
    nccl = [Interval(5, 25)]
    assert intersection_duration(compute, nccl) == pytest.approx(10)
    assert intersection_duration(compute, []) == 0.0


def _event(name, cat, ts, dur, *, pid=1, tid=1, args=None):
    event = {"ph": "X", "name": name, "cat": cat, "ts": ts, "dur": dur, "pid": pid, "tid": tid}
    if args is not None:
        event["args"] = args
    return event


def _two_step_trace(*, with_gpu_annotations=True):
    """Two ``ss.step`` windows. GPU work lags the CPU by 1000 us."""
    events = [
        # CPU side: step 0 at 0..5000 us, step 1 at 5000..10000 us.
        _event("ss.step", "user_annotation", 0, 5000),
        _event("ss.data_wait", "user_annotation", 0, 1000),
        _event("ss.h2d_copy", "user_annotation", 1000, 500),
        _event("ss.forward", "user_annotation", 1500, 1500),
        _event("ss.backward", "user_annotation", 3000, 1500),
        _event("ss.optimizer_step", "user_annotation", 4500, 500),
        _event("ss.step", "user_annotation", 5000, 5000),
        _event("ss.data_wait", "user_annotation", 5000, 200),
        _event("ss.h2d_copy", "user_annotation", 5200, 300),
        _event("ss.forward", "user_annotation", 5500, 1500),
        _event("ss.backward", "user_annotation", 7000, 2000),
        _event("ss.optimizer_step", "user_annotation", 9000, 1000),
        # Device side, step 0 window 1000..6000: two compute kernels, one
        # memcpy, one NCCL kernel that overlaps the second compute kernel.
        _event("Memcpy HtoD", "gpu_memcpy", 1000, 500, pid=7, tid=7),
        _event("conv_kernel", "kernel", 1500, 2000, pid=7, tid=7),
        _event("gemm_kernel", "kernel", 4000, 1000, pid=7, tid=7),
        _event("ncclDevKernel_AllReduce", "kernel", 4500, 1000, pid=7, tid=9),
        # Step 1 window 6000..11000: one kernel, nothing else.
        _event("conv_kernel", "kernel", 6500, 3000, pid=7, tid=7),
        # Flow events and metadata must be ignored, not crash the parser.
        {"ph": "s", "name": "ac2g", "cat": "ac2g", "ts": 1500, "pid": 1, "tid": 1, "id": 1},
        {"ph": "M", "name": "process_name", "pid": 7, "args": {"name": "python"}},
    ]
    if with_gpu_annotations:
        events += [
            _event("ss.step", "gpu_user_annotation", 1000, 5000, pid=7, tid=7),
            _event("ss.step", "gpu_user_annotation", 6000, 5000, pid=7, tid=7),
        ]
    return {"schemaVersion": 1, "traceEvents": events}


def test_load_chrome_trace_reads_plain_and_gzipped_json(tmp_path):
    payload = _two_step_trace()
    plain = tmp_path / "rank0.pt.trace.json"
    plain.write_text(json.dumps(payload), encoding="utf-8")
    zipped = tmp_path / "rank1.pt.trace.json.gz"
    with gzip.open(zipped, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    assert len(load_chrome_trace(plain).events) == len(payload["traceEvents"])
    assert len(load_chrome_trace(zipped).events) == len(payload["traceEvents"])


def test_step_windows_prefer_device_annotations_and_keep_cpu_window():
    trace_events = _two_step_trace()["traceEvents"]
    windows = step_windows(trace_events)
    assert [w.step_index for w in windows] == [0, 1]
    assert windows[0].device == Interval(1000, 6000)
    assert windows[0].host == Interval(0, 5000)
    assert windows[0].device_source == "gpu_user_annotation"


def test_step_windows_fall_back_to_host_window_and_say_so():
    trace_events = _two_step_trace(with_gpu_annotations=False)["traceEvents"]
    windows = step_windows(trace_events)
    assert windows[0].device == windows[0].host == Interval(0, 5000)
    assert windows[0].device_source == "host_fallback"


def test_analyze_trace_reports_union_based_device_breakdown(tmp_path):
    path = tmp_path / "rank0.pt.trace.json"
    path.write_text(json.dumps(_two_step_trace()), encoding="utf-8")

    analysis = analyze_trace(path)
    step0, step1 = analysis.steps

    assert step0.span_ms == pytest.approx(5.0)
    # Union of memcpy(1000-1500) + conv(1500-3500) + gemm(4000-5000) +
    # nccl(4500-5500) = 500 + 2000 + 1500 = 4000 us.
    assert step0.gpu_busy_ms == pytest.approx(4.0)
    assert step0.gpu_idle_ms == pytest.approx(1.0)
    assert step0.compute_kernel_ms == pytest.approx(3.0)
    assert step0.nccl_kernel_ms == pytest.approx(1.0)
    # NCCL 4500-5500 overlaps gemm 4000-5000 for 500 us.
    assert step0.nccl_compute_overlap_ms == pytest.approx(0.5)
    assert step0.nccl_exposed_ms == pytest.approx(0.5)
    assert step0.memcpy_ms == pytest.approx(0.5)
    assert step0.host_markers_ms["ss.data_wait"] == pytest.approx(1.0)
    assert step0.host_markers_ms["ss.optimizer_step"] == pytest.approx(0.5)

    # Step 1 has no NCCL and no memcpy: those are 0 ms (observed as absent
    # within an observable class), not NOT_OBSERVED.
    assert step1.nccl_kernel_ms == 0.0
    assert step1.gpu_busy_ms == pytest.approx(3.0)

    assert analysis.step_count == 2
    assert analysis.median("gpu_busy_ms") == pytest.approx(3.5)
    assert analysis.median("span_ms") == pytest.approx(5.0)


def test_analyze_trace_with_no_device_events_marks_device_classes_not_observed(tmp_path):
    payload = _two_step_trace(with_gpu_annotations=False)
    payload["traceEvents"] = [
        e for e in payload["traceEvents"] if e.get("cat") in ("user_annotation",)
    ]
    path = tmp_path / "cpu_only.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    analysis = analyze_trace(path)
    assert analysis.device_events_observed is False
    assert analysis.steps[0].gpu_busy_ms == NOT_OBSERVED
    assert analysis.steps[0].nccl_kernel_ms == NOT_OBSERVED
    assert analysis.median("gpu_busy_ms") == NOT_OBSERVED
    assert analysis.steps[0].host_markers_ms["ss.forward"] == pytest.approx(1.5)


def test_analyze_trace_without_step_markers_is_an_error(tmp_path):
    path = tmp_path / "bare.json"
    path.write_text(json.dumps({"traceEvents": [_event("x", "kernel", 0, 1)]}), encoding="utf-8")
    with pytest.raises(ValueError, match="ss.step"):
        analyze_trace(path)
