"""Pure parts of the DDP workload: configuration, data partition, records.

Nothing here touches a GPU or a process group. A passing suite proves the
*plumbing* is right; it says nothing about multi-GPU performance, which only
``benchmarks/modal_app.py`` running on real hardware can show.
"""

import pytest
import torch

import train_ddp_resnet50 as train_ddp


def test_config_round_trips_through_argv_and_dict():
    config = train_ddp.DdpConfig.from_argv(
        ["--variant", "baseline", "--mode", "bench", "--out-dir", "/tmp/x", "--seed", "3"]
    )
    assert config.variant == "baseline"
    assert config.mode == "bench"
    assert config.seed == 3
    assert config.per_gpu_batch == 64
    assert config.warmup_steps == 20
    assert config.measured_steps == 100
    assert config.windows == 3
    assert config.to_dict()["model"] == "resnet50"


def test_config_rejects_unknown_variant_and_mode():
    with pytest.raises(SystemExit):
        train_ddp.DdpConfig.from_argv(["--variant", "magic", "--out-dir", "/tmp/x"])
    with pytest.raises(SystemExit):
        train_ddp.DdpConfig.from_argv(["--mode", "fast", "--out-dir", "/tmp/x"])


def test_variants_change_exactly_one_setting_from_baseline():
    base = train_ddp.VARIANTS["baseline"]
    for name, variant in train_ddp.VARIANTS.items():
        if name == "baseline":
            continue
        differing = [
            f for f in base.__dataclass_fields__ if getattr(base, f) != getattr(variant, f)
        ]
        assert differing, name
        # comm_buckets legitimately moves two DDP knobs together; everything
        # else must be a single switch.
        assert len(differing) == (2 if name == "comm_buckets" else 1), (name, differing)


def test_global_batch_is_per_gpu_times_world_size():
    config = train_ddp.DdpConfig.from_argv(["--out-dir", "/tmp/x"])
    assert train_ddp.global_batch(config, world_size=4) == 256


def test_synthetic_dataset_is_seeded_and_shaped_like_imagenet():
    a = train_ddp.SyntheticImageDataset(size=8, seed=1, image_size=32, num_classes=10)
    b = train_ddp.SyntheticImageDataset(size=8, seed=1, image_size=32, num_classes=10)
    c = train_ddp.SyntheticImageDataset(size=8, seed=2, image_size=32, num_classes=10)
    image, label = a[3]
    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32
    assert label.dtype == torch.int64 and 0 <= int(label) < 10
    assert torch.equal(a[3][0], b[3][0])
    assert not torch.equal(a[3][0], c[3][0])
    assert len(a) == 8


def test_rank_partition_covers_dataset_once_and_disjointly():
    dataset = train_ddp.SyntheticImageDataset(size=16, seed=0, image_size=8, num_classes=4)
    seen = []
    for rank in range(4):
        sampler = train_ddp.make_sampler(dataset, rank=rank, world_size=4, seed=0)
        indices = list(sampler)
        assert len(indices) == 4
        seen.extend(indices)
    assert sorted(seen) == list(range(16))


def test_sampler_order_is_identical_across_processes_for_same_rank():
    dataset = train_ddp.SyntheticImageDataset(size=16, seed=0, image_size=8, num_classes=4)
    first = list(train_ddp.make_sampler(dataset, rank=1, world_size=2, seed=0))
    second = list(train_ddp.make_sampler(dataset, rank=1, world_size=2, seed=0))
    assert first == second


def test_window_record_serializes_with_throughput_from_max_rank_time():
    record = train_ddp.WindowRecord(
        window=0,
        measured_steps=100,
        per_gpu_batch=64,
        world_size=2,
        rank_wall_seconds=(10.0, 10.5),
    )
    payload = record.to_dict()
    assert payload["wall_seconds"] == pytest.approx(10.5)
    assert payload["examples_per_second"] == pytest.approx(100 * 64 * 2 / 10.5)


def test_run_ids_are_unique_and_carry_variant_and_world_size():
    first = train_ddp.new_run_id(variant="baseline", world_size=4, mode="bench")
    second = train_ddp.new_run_id(variant="baseline", world_size=4, mode="bench")
    assert first != second
    assert "baseline" in first and "ws4" in first and "bench" in first
    assert "/" not in first and " " not in first


def test_main_refuses_without_torchrun_environment(monkeypatch, capsys, tmp_path):
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(name, raising=False)
    code = train_ddp.main(["--out-dir", str(tmp_path)])
    assert code == 2
    assert "torchrun" in capsys.readouterr().err


def test_main_refuses_without_cuda(monkeypatch, capsys, tmp_path):
    if torch.cuda.is_available():
        pytest.skip("this host has CUDA; the refusal path is for hosts without it")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29511")
    code = train_ddp.main(["--out-dir", str(tmp_path)])
    assert code == 2
    assert "CUDA" in capsys.readouterr().err
    assert not any(tmp_path.iterdir()), "a refused run must not leave artifacts behind"


def test_loss_trajectory_comparison_reports_max_abs_difference():
    report = train_ddp.compare_loss_trajectories([1.0, 0.9, 0.8], [1.0, 0.95, 0.8])
    assert report["steps_compared"] == 3
    assert report["max_abs_diff"] == pytest.approx(0.05)
    assert train_ddp.compare_loss_trajectories([1.0], [])["steps_compared"] == 0
    assert train_ddp.compare_loss_trajectories([1.0], [])["max_abs_diff"] is None
