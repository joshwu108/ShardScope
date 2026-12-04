"""Local, GPU-free checks on the Modal launcher's pure helpers.

The launcher itself only runs on Modal; these tests pin the pieces that
decide what gets launched and what it is estimated to cost.
"""

import pytest

import modal_app


def test_torchrun_argv_launches_one_process_per_gpu_standalone():
    argv = modal_app.torchrun_argv(gpu_count=4, train_args=["--variant", "baseline"])
    assert argv[:1] == ["torchrun"]
    assert "--standalone" in argv
    assert "--nproc-per-node=4" in argv
    assert argv[-2:] == ["--variant", "baseline"]
    assert any(arg.endswith("train_ddp_resnet50.py") for arg in argv)


def test_gpu_spec_pins_the_exact_a100_model():
    assert modal_app.gpu_spec(1) == "A100-80GB"
    assert modal_app.gpu_spec(4) == "A100-80GB:4"
    assert modal_app.gpu_spec(2, model="A100-40GB") == "A100-40GB:2"
    with pytest.raises(ValueError):
        modal_app.gpu_spec(3)
    with pytest.raises(ValueError):
        modal_app.gpu_spec(1, model="H100")


def test_allocated_gpu_model_is_compared_against_the_request():
    smi = (
        "index, name, memory.total [MiB]\n"
        "0, NVIDIA A100-SXM4-80GB, 81920 MiB\n"
        "1, NVIDIA A100-SXM4-80GB, 81920 MiB\n"
    )
    assert modal_app.allocated_gpu_names(smi) == ["NVIDIA A100-SXM4-80GB"] * 2
    assert modal_app.gpu_matches_request(["NVIDIA A100-SXM4-80GB"], "A100-80GB:1") is True
    assert modal_app.gpu_matches_request(["NVIDIA A100-SXM4-80GB"], "A100-40GB") is False
    assert modal_app.gpu_matches_request([], "A100-40GB") is None


def test_cost_estimate_includes_gpu_cpu_and_memory():
    estimate = modal_app.estimate_cost_usd(
        gpu_count=4, seconds=600, cpu_cores=16, memory_gib=32, rates=modal_app.RATES_2026_12_03
    )
    gpu = 4 * 600 / 3600 * modal_app.RATES_2026_12_03.a100_40gb_per_hour
    cpu = 16 * 600 / 3600 * modal_app.RATES_2026_12_03.cpu_core_per_hour
    mem = 32 * 600 / 3600 * modal_app.RATES_2026_12_03.memory_gib_per_hour
    assert estimate == pytest.approx(gpu + cpu + mem)


def test_timeouts_are_bounded_per_mode():
    assert modal_app.run_timeout_seconds("smoke") == 600
    assert modal_app.run_timeout_seconds("bench") == 900
    assert modal_app.run_timeout_seconds("profile") == 900
    with pytest.raises(ValueError):
        modal_app.run_timeout_seconds("forever")


def test_ledger_row_records_estimate_and_outcome(tmp_path):
    ledger = tmp_path / "ledger.csv"
    modal_app.append_ledger(
        ledger,
        run_id="r1",
        gpu_count=2,
        mode="bench",
        variant="baseline",
        container_seconds=300.0,
        estimated_usd=0.5,
        returncode=0,
    )
    modal_app.append_ledger(
        ledger,
        run_id="r2",
        gpu_count=4,
        mode="profile",
        variant="baseline",
        container_seconds=None,
        estimated_usd=0.7,
        returncode=1,
    )
    text = ledger.read_text(encoding="utf-8")
    header, *rows = text.strip().splitlines()
    assert header.startswith("logged_at_utc,run_id,gpu_count,mode,variant")
    assert len(rows) == 2
    assert "r2" in rows[1] and ",1" in rows[1]
    assert modal_app.ledger_total_usd(ledger) == pytest.approx(1.2)


def test_hardware_report_returns_text_and_names_even_without_nvidia_smi(monkeypatch):
    monkeypatch.setenv("PATH", "")  # no nvidia-smi anywhere
    report, names = modal_app._hardware_report()
    assert isinstance(report, str) and "nvidia-smi" in report
    assert names == []


def test_visible_devices_selects_the_first_n_gpus_of_the_container():
    assert modal_app.visible_devices(1) == "0"
    assert modal_app.visible_devices(2) == "0,1"
    assert modal_app.visible_devices(4) == "0,1,2,3"


def test_sweep_plan_pairs_every_variant_with_every_world_size_under_one_token():
    plan = modal_app.sweep_plan(
        variants=("baseline", "async_h2d"), mode="bench", world_sizes=(1, 2, 4)
    )
    assert [(c["variant"], c["world_size"]) for c in plan] == [
        ("baseline", 1),
        ("async_h2d", 1),
        ("baseline", 2),
        ("async_h2d", 2),
        ("baseline", 4),
        ("async_h2d", 4),
    ]
    tokens = {c["run_id"].rsplit("-", 1)[-1] for c in plan}
    assert len(tokens) == 1, "one sweep, one token, so the runs can be tied together"
    assert len({c["run_id"] for c in plan}) == 6
    assert "async_h2d-ws4" in plan[-1]["run_id"]


def test_sweep_timeout_bounds_every_run_and_the_container():
    assert modal_app.SWEEP_RUN_TIMEOUT_SECONDS == 300
    assert modal_app.sweep_timeout_seconds(6) == 6 * 300 + 120
