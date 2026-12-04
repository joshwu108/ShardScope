"""The reproducible analysis script over raw run directories."""

import json

import pytest

import analyze_ddp


def _write_run(
    root, run_id, *, variant, world_size, rates, mode="bench", profiled=False, gpu="A100-80GB"
):
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    windows = [
        {
            "window": i,
            "measured_steps": 100,
            "per_gpu_batch": 64,
            "world_size": world_size,
            "rank_wall_seconds": [100 * 64 * world_size / r] * world_size,
            "wall_seconds": 100 * 64 * world_size / r,
            "examples_per_second": r,
        }
        for i, r in enumerate(rates)
    ]
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "variant": variant,
                "mode": mode,
                "world_size": world_size,
                "profiled": profiled,
                "config": {"per_gpu_batch": 64, "measured_steps": 100, "warmup_steps": 20},
                "environment": {"device_names": [f"NVIDIA {gpu}"] * world_size},
                "windows": windows,
                "status": "ok",
            }
        ),
        encoding="utf-8",
    )
    return run_dir


def test_analysis_groups_windows_by_variant_and_world_size(tmp_path):
    _write_run(tmp_path, "a1", variant="baseline", world_size=1, rates=[1000.0, 1010.0])
    _write_run(tmp_path, "a2", variant="baseline", world_size=1, rates=[990.0])
    _write_run(tmp_path, "b", variant="baseline", world_size=4, rates=[3600.0, 3700.0])
    _write_run(tmp_path, "c", variant="async_h2d", world_size=4, rates=[3900.0])

    analysis = analyze_ddp.analyze_runs(tmp_path)

    baseline = analysis["variants"]["baseline"]["NVIDIA A100-80GB"]
    assert baseline["1"]["n_windows"] == 3
    assert baseline["1"]["rate"]["median"] == pytest.approx(1000.0)
    assert baseline["4"]["speedup"] == pytest.approx(3650.0 / 1000.0)
    assert baseline["4"]["efficiency"] == pytest.approx(3650.0 / 1000.0 / 4)
    assert baseline["1"]["run_ids"] == ["a1", "a2"]

    candidate = analysis["variants"]["async_h2d"]["NVIDIA A100-80GB"]
    assert candidate["4"]["speedup"] is None, "no 1-GPU candidate run -> unavailable, not 0"

    comparison = analysis["comparisons"]["async_h2d_vs_baseline"]["NVIDIA A100-80GB"]["4"]
    assert comparison["relative_change"] == pytest.approx((3900.0 - 3650.0) / 3650.0)
    assert comparison["baseline_windows"] == [3600.0, 3700.0]
    assert comparison["candidate_windows"] == [3900.0]


def test_profiled_runs_are_excluded_from_throughput_tables(tmp_path):
    _write_run(
        tmp_path, "p", variant="baseline", world_size=1, rates=[5.0], mode="profile", profiled=True
    )
    _write_run(tmp_path, "b", variant="baseline", world_size=1, rates=[1000.0])
    analysis = analyze_ddp.analyze_runs(tmp_path)
    assert analysis["variants"]["baseline"]["NVIDIA A100-80GB"]["1"]["run_ids"] == ["b"]
    assert "p" in analysis["excluded_runs"]["profiled"]


def test_failed_runs_are_listed_not_dropped_silently(tmp_path):
    run_dir = tmp_path / "broken"
    run_dir.mkdir()
    (run_dir / "launcher.log").write_text("NCCL error\n", encoding="utf-8")
    analysis = analyze_ddp.analyze_runs(tmp_path)
    assert analysis["excluded_runs"]["no_result_json"] == ["broken"]
    assert analysis["variants"] == {}


def test_markdown_table_marks_unavailable_cells(tmp_path):
    _write_run(tmp_path, "b2", variant="baseline", world_size=2, rates=[1900.0])
    analysis = analyze_ddp.analyze_runs(tmp_path)
    table = analyze_ddp.render_markdown(analysis)
    assert "| baseline | NVIDIA A100-80GB | 2 |" in table
    assert "n/a" in table
    assert "0.00" not in table


def test_different_gpu_models_are_never_compared_in_one_scaling_table(tmp_path):
    _write_run(tmp_path, "a", variant="baseline", world_size=1, rates=[1000.0], gpu="A100-40GB")
    _write_run(tmp_path, "b", variant="baseline", world_size=4, rates=[4100.0], gpu="A100-80GB")
    analysis = analyze_ddp.analyze_runs(tmp_path)
    by_gpu = analysis["variants"]["baseline"]
    assert set(by_gpu) == {"NVIDIA A100-40GB", "NVIDIA A100-80GB"}
    assert by_gpu["NVIDIA A100-80GB"]["4"]["speedup"] is None
    assert by_gpu["NVIDIA A100-40GB"]["1"]["speedup"] == pytest.approx(1.0)


def _write_run_with_losses(root, run_id, *, variant, world_size, warmup, window0):
    run_dir = _write_run(root, run_id, variant=variant, world_size=world_size, rates=[1000.0])
    payload = json.loads((run_dir / "result.json").read_text())
    payload["warmup_losses_rank0"] = warmup
    payload["window_losses_rank0"] = [window0]
    (run_dir / "result.json").write_text(json.dumps(payload))


def test_preservation_compares_loss_trajectories_against_baseline_noise(tmp_path):
    _write_run_with_losses(
        tmp_path, "b1", variant="baseline", world_size=2, warmup=[7.0, 6.9], window0=[6.8, 6.7]
    )
    _write_run_with_losses(
        tmp_path, "b2", variant="baseline", world_size=2, warmup=[7.0, 6.9], window0=[6.81, 6.7]
    )
    _write_run_with_losses(
        tmp_path, "c1", variant="async_h2d", world_size=2, warmup=[7.0, 6.95], window0=[6.8, 6.7]
    )
    analysis = analyze_ddp.analyze_runs(tmp_path)
    cell = analysis["preservation"]["async_h2d_vs_baseline"]["NVIDIA A100-80GB"]["2"]
    assert cell["steps_compared"] == 4
    assert cell["max_abs_diff"] == pytest.approx(0.05)
    assert cell["baseline_launch_to_launch_max_abs_diff"] == pytest.approx(0.01)
    assert cell["baseline_run_id"] == "b1" and cell["candidate_run_id"] == "c1"


def test_preservation_is_unavailable_without_a_matching_baseline(tmp_path):
    _write_run_with_losses(
        tmp_path, "c1", variant="async_h2d", world_size=4, warmup=[7.0], window0=[6.8]
    )
    analysis = analyze_ddp.analyze_runs(tmp_path)
    assert analysis["preservation"] == {}


def test_smoke_runs_are_excluded_from_throughput_tables(tmp_path):
    _write_run(tmp_path, "s", variant="baseline", world_size=2, rates=[1997.0], mode="smoke")
    _write_run(tmp_path, "b", variant="baseline", world_size=2, rates=[1744.0])
    analysis = analyze_ddp.analyze_runs(tmp_path)
    assert analysis["variants"]["baseline"]["NVIDIA A100-80GB"]["2"]["run_ids"] == ["b"]
    assert analysis["excluded_runs"]["smoke"] == ["s"]


def test_sweeps_are_compared_pairwise_within_one_container(tmp_path):
    for variant, ws, rates in (
        ("baseline", 1, [1130.0, 1136.0]),
        ("async_h2d", 1, [1170.0, 1150.0]),
        ("baseline", 4, [4000.0, 4100.0]),
        ("async_h2d", 4, [4200.0, 4220.0]),
    ):
        _write_run(
            tmp_path,
            f"t-bench-{variant}-ws{ws}-sweep-abc123",
            variant=variant,
            world_size=ws,
            rates=rates,
        )
    # A non-sweep run on the same GPU model must not leak into the paired table.
    _write_run(
        tmp_path, "solo-bench-baseline-ws1-ffffff", variant="baseline", world_size=1, rates=[900.0]
    )

    analysis = analyze_ddp.analyze_runs(tmp_path)
    sweep = analysis["sweeps"]["abc123"]
    assert sweep["gpu_model"] == "NVIDIA A100-80GB"
    assert sweep["variants"]["baseline"]["1"]["rate"]["median"] == pytest.approx(1133.0)
    assert sweep["variants"]["baseline"]["4"]["speedup"] == pytest.approx(4050.0 / 1133.0)
    assert sweep["variants"]["async_h2d"]["4"]["efficiency"] == pytest.approx(4210.0 / 1160.0 / 4)
    paired = sweep["comparisons"]["async_h2d_vs_baseline"]["4"]
    assert paired["relative_change"] == pytest.approx((4210.0 - 4050.0) / 4050.0)
    assert paired["baseline_windows"] == [4000.0, 4100.0]
    assert "ffffff" not in analysis["sweeps"]


def test_preservation_prefers_pairs_from_the_same_sweep_container(tmp_path):
    _write_run_with_losses(
        tmp_path,
        "a-bench-baseline-ws2-solo",
        variant="baseline",
        world_size=2,
        warmup=[7.0],
        window0=[6.0],
    )
    _write_run_with_losses(
        tmp_path,
        "b-bench-baseline-ws2-sweep-t1",
        variant="baseline",
        world_size=2,
        warmup=[7.0],
        window0=[6.5],
    )
    _write_run_with_losses(
        tmp_path,
        "b-bench-async_h2d-ws2-sweep-t1",
        variant="async_h2d",
        world_size=2,
        warmup=[7.0],
        window0=[6.4],
    )
    cell = analyze_ddp.analyze_runs(tmp_path)["preservation"]["async_h2d_vs_baseline"][
        "NVIDIA A100-80GB"
    ]["2"]
    assert cell["baseline_run_id"] == "b-bench-baseline-ws2-sweep-t1"
    assert cell["max_abs_diff"] == pytest.approx(0.1)
    assert cell["paired_in_one_container"] is True
