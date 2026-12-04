"""One-process-per-GPU DDP training workload for the Modal experiment.

Status: IMPLEMENTED 2026-12-03 for planning/modal-ddp-experiment.md.
Listed under ``gpu_review_required``: the student reviews it before it is
committed, and nothing here is presented as the student's own GPU work.

Workload (GATE 1.1/1.2, recorded for this experiment): torchvision
ResNet-50 with random initialization, 1000 classes, 3x224x224 inputs, bf16
autocast, SGD with momentum, per-GPU batch 64. Inputs are **synthetic**: a
seeded in-memory pool of uint8 images converted and normalized per sample by
``DataLoader`` workers, so a loader -> host-to-device -> compute -> allreduce
pipeline exists to observe. Nothing about model quality follows from it.

Launch with torchrun; the script refuses to run otherwise::

    torchrun --standalone --nproc-per-node=4 examples/train_ddp_resnet50.py \
        --variant baseline --mode bench --out-dir runs/<run_id>

Modes (requirement SS-04 keeps them apart):

* ``bench``  -- warm, UNPROFILED throughput windows. ``torch.profiler`` is
  never enabled. The ``record_function`` labels stay in the code path so the
  profiled and unprofiled runs execute the same Python; outside a profiler
  session they are inert.
* ``profile`` -- the same warmup, then one bounded capture under the
  :mod:`shardscope.capture` contract. Produces traces, no throughput.
* ``smoke``  -- ``bench`` with whatever small counts the launcher passes,
  plus the same correctness checks; exists to verify hardware, process
  group, artifacts and teardown before paid measured runs.

Timing contract (GATE 7.1 as recorded): each measured window is bracketed
on every rank by ``torch.cuda.synchronize()`` + ``dist.barrier()``; the
window's wall time is the longest per-rank interval; throughput is
``steps * per_gpu_batch * world_size / wall``. Per-step CUDA-event
durations are recorded for diagnostics only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import secrets
import sys
import time
import traceback
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

MODEL_NAME = "resnet50"
IMAGE_SIZE = 224
NUM_CLASSES = 1000
DATASET_SIZE = 2048
MODES = ("smoke", "bench", "profile")

#: ImageNet channel statistics, used only to make the per-sample transform
#: cost realistic. The pixels themselves are random.
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

_TORCHRUN_VARS = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")


@dataclass(frozen=True)
class VariantSettings:
    """The knobs a pre-registered candidate may change (plan section 3)."""

    num_workers: int = 4
    pin_memory: bool = True
    non_blocking: bool = False
    channels_last: bool = False
    bucket_cap_mb: int | None = None
    gradient_as_bucket_view: bool = False


_BASELINE = VariantSettings()
VARIANTS: dict[str, VariantSettings] = {
    "baseline": _BASELINE,
    "async_h2d": replace(_BASELINE, non_blocking=True),
    "workers8": replace(_BASELINE, num_workers=8),
    "comm_buckets": replace(_BASELINE, bucket_cap_mb=100, gradient_as_bucket_view=True),
    "channels_last": replace(_BASELINE, channels_last=True),
}


@dataclass(frozen=True)
class DdpConfig:
    """Everything that decides what a run does; written into its artifacts."""

    variant: str
    mode: str
    out_dir: Path
    run_id: str | None = None
    seed: int = 0
    per_gpu_batch: int = 64
    warmup_steps: int = 20
    measured_steps: int = 100
    windows: int = 3
    dataset_size: int = DATASET_SIZE
    learning_rate: float = 0.01
    momentum: float = 0.9
    model: str = MODEL_NAME
    precision: str = "bf16-autocast"
    image_size: int = IMAGE_SIZE
    num_classes: int = NUM_CLASSES

    @property
    def settings(self) -> VariantSettings:
        return VARIANTS[self.variant]

    @staticmethod
    def from_argv(argv: Sequence[str] | None) -> DdpConfig:
        args = build_parser().parse_args(argv)
        return DdpConfig(
            variant=args.variant,
            mode=args.mode,
            out_dir=Path(args.out_dir),
            run_id=args.run_id,
            seed=args.seed,
            per_gpu_batch=args.per_gpu_batch,
            warmup_steps=args.warmup_steps,
            measured_steps=args.measured_steps,
            windows=args.windows,
            dataset_size=args.dataset_size,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["out_dir"] = str(self.out_dir)
        payload["settings"] = asdict(self.settings)
        return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="baseline")
    parser.add_argument("--mode", choices=MODES, default="bench")
    parser.add_argument("--out-dir", required=True, help="run directory to write")
    parser.add_argument("--run-id", default=None, help="caller-assigned run id (recorded)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-gpu-batch", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--measured-steps", type=int, default=100)
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--dataset-size", type=int, default=DATASET_SIZE)
    return parser


def global_batch(config: DdpConfig, *, world_size: int) -> int:
    """Weak scaling: the global batch grows with the GPU count."""
    return config.per_gpu_batch * world_size


class SyntheticImageDataset(Dataset):
    """A seeded pool of random uint8 images, normalized per sample on access.

    Synthetic by design (SS-01). Same seed, same pixels, on any host.
    """

    def __init__(self, *, size: int, seed: int, image_size: int, num_classes: int) -> None:
        if size <= 0:
            raise ValueError(f"size must be positive, got {size}")
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.randint(
            0, 256, (size, 3, image_size, image_size), dtype=torch.uint8, generator=generator
        )
        self.labels = torch.randint(0, num_classes, (size,), dtype=torch.int64, generator=generator)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index].to(torch.float32).div(255.0).sub(_MEAN).div(_STD)
        return image, self.labels[index]


def make_sampler(dataset: Dataset, *, rank: int, world_size: int, seed: int) -> DistributedSampler:
    """Each rank sees a disjoint shard; the order depends only on seed and epoch."""
    return DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed, drop_last=False
    )


def make_loader(
    dataset: Dataset, sampler: DistributedSampler, *, batch_size: int, settings: VariantSettings
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=settings.num_workers,
        pin_memory=settings.pin_memory,
        drop_last=True,
        persistent_workers=settings.num_workers > 0,
    )


def _endless_batches(loader: DataLoader, sampler: DistributedSampler) -> Iterator[Any]:
    epoch = 0
    while True:
        sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


@dataclass(frozen=True)
class WindowRecord:
    """One measured window, as seen by every rank."""

    window: int
    measured_steps: int
    per_gpu_batch: int
    world_size: int
    rank_wall_seconds: tuple[float, ...]

    @property
    def wall_seconds(self) -> float:
        return max(self.rank_wall_seconds)

    @property
    def examples_per_second(self) -> float:
        from shardscope.ddp_metrics import examples_per_second

        return examples_per_second(
            measured_steps=self.measured_steps,
            per_gpu_batch=self.per_gpu_batch,
            world_size=self.world_size,
            wall_seconds=self.wall_seconds,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "rank_wall_seconds": list(self.rank_wall_seconds),
            "wall_seconds": self.wall_seconds,
            "examples_per_second": self.examples_per_second,
        }


def new_run_id(*, variant: str, world_size: int, mode: str) -> str:
    """Unique, sortable, filesystem-safe run id."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{mode}-{variant}-ws{world_size}-{secrets.token_hex(3)}"


def compare_loss_trajectories(baseline: Sequence[float], candidate: Sequence[float]) -> dict:
    """Max absolute per-step loss difference over the common prefix."""
    n = min(len(baseline), len(candidate))
    if n == 0:
        return {"steps_compared": 0, "max_abs_diff": None}
    return {
        "steps_compared": n,
        "max_abs_diff": max(
            abs(float(a) - float(b)) for a, b in zip(baseline[:n], candidate[:n], strict=True)
        ),
    }


def _torchrun_env() -> dict[str, str] | None:
    values = {name: os.environ.get(name) for name in _TORCHRUN_VARS}
    return None if any(v is None for v in values.values()) else values  # type: ignore[return-value]


def main(argv: Sequence[str] | None = None) -> int:
    config = DdpConfig.from_argv(argv)
    env = _torchrun_env()
    if env is None:
        print(
            "error: examples/train_ddp_resnet50.py must be launched with torchrun "
            f"(missing {', '.join(n for n in _TORCHRUN_VARS if n not in os.environ)}). "
            "Use: torchrun --standalone --nproc-per-node=N examples/train_ddp_resnet50.py ...",
            file=sys.stderr,
        )
        return 2
    if not torch.cuda.is_available():
        print(
            "error: this workload needs CUDA; no CUDA device is visible. DDP/NCCL results "
            "are only reported from hosts that ran them (PRD v2.0 section 8).",
            file=sys.stderr,
        )
        return 2
    return _run_worker(
        config,
        rank=int(env["RANK"]),
        world_size=int(env["WORLD_SIZE"]),
        local_rank=int(env["LOCAL_RANK"]),
    )


# --------------------------------------------------------------------------
# Everything below runs only inside a torchrun worker on a CUDA host.
# --------------------------------------------------------------------------


class _RankLog:
    def __init__(self, out_dir: Path, rank: int) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.path = out_dir / f"rank{rank}.log"
        self.rank = rank

    def __call__(self, message: str) -> None:
        stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        line = f"{stamp} rank{self.rank} {message}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _run_worker(config: DdpConfig, *, rank: int, world_size: int, local_rank: int) -> int:
    import torch.distributed as dist

    log = _RankLog(config.out_dir, rank)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    log(f"init_process_group nccl device={device} world_size={world_size}")
    dist.init_process_group(backend="nccl", device_id=device)
    try:
        _train(config, rank=rank, world_size=world_size, device=device, log=log)
        return 0
    except Exception:
        text = traceback.format_exc()
        log("FAILED\n" + text)
        (config.out_dir / f"rank{rank}_error.txt").write_text(text, encoding="utf-8")
        raise
    finally:
        try:
            dist.destroy_process_group()
            log("destroy_process_group done")
        except Exception as exc:  # pragma: no cover - teardown diagnostics only
            log(f"destroy_process_group failed: {exc!r}")


def _device_record(device: torch.device) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(device)
    return {
        "name": props.name,
        "total_memory_bytes": int(props.total_memory),
        "multi_processor_count": int(props.multi_processor_count),
        "compute_capability": f"{props.major}.{props.minor}",
    }


def _params_in_sync(ddp_model: nn.Module, device: torch.device) -> bool:
    """Every rank holds the same parameters: the DDP correctness check."""
    import torch.distributed as dist

    checksum = torch.zeros((), dtype=torch.float64, device=device)
    for param in ddp_model.parameters():
        checksum += param.detach().double().sum()
    gathered = [torch.zeros_like(checksum) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, checksum)
    return all(torch.equal(g, gathered[0]) for g in gathered)


def _train(config: DdpConfig, *, rank: int, world_size: int, device: torch.device, log) -> None:
    import torch.distributed as dist
    import torchvision
    from torch.autograd.profiler import record_function
    from torch.nn.parallel import DistributedDataParallel

    from shardscope.ddp_capture import MARKERS, build_profiler, profiled_step_count
    from shardscope.env import capture_environment

    settings = config.settings
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    torch.backends.cudnn.benchmark = True

    dataset = SyntheticImageDataset(
        size=config.dataset_size,
        seed=config.seed,
        image_size=config.image_size,
        num_classes=config.num_classes,
    )
    sampler = make_sampler(dataset, rank=rank, world_size=world_size, seed=config.seed)
    loader = make_loader(dataset, sampler, batch_size=config.per_gpu_batch, settings=settings)
    batches = _endless_batches(loader, sampler)

    model = torchvision.models.resnet50(weights=None).to(device)
    if settings.channels_last:
        model = model.to(memory_format=torch.channels_last)
    ddp = DistributedDataParallel(
        model,
        device_ids=[device.index],
        bucket_cap_mb=settings.bucket_cap_mb,
        gradient_as_bucket_view=settings.gradient_as_bucket_view,
    )
    optimizer = torch.optim.SGD(ddp.parameters(), lr=config.learning_rate, momentum=config.momentum)
    loss_fn = nn.CrossEntropyLoss()

    def step() -> torch.Tensor:
        with record_function(MARKERS.step):
            with record_function(MARKERS.data_wait):
                images, labels = next(batches)
            with record_function(MARKERS.h2d_copy):
                images = images.to(device, non_blocking=settings.non_blocking)
                labels = labels.to(device, non_blocking=settings.non_blocking)
                if settings.channels_last:
                    images = images.contiguous(memory_format=torch.channels_last)
            with (
                record_function(MARKERS.forward),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                logits = ddp(images)
                loss = loss_fn(logits, labels)
            with record_function(MARKERS.backward):
                loss.backward()
            with record_function(MARKERS.optimizer_step):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        return loss.detach()

    def fence() -> None:
        torch.cuda.synchronize(device)
        dist.barrier()

    log(f"warmup {config.warmup_steps} steps, variant={config.variant} settings={asdict(settings)}")
    warmup_losses = [step() for _ in range(config.warmup_steps)]
    fence()
    warmup_losses = [float(v.item()) for v in warmup_losses]
    log(f"warmup done; first/last loss {warmup_losses[:1]} {warmup_losses[-1:]}")

    windows: list[WindowRecord] = []
    window_losses: list[list[float]] = []
    step_rows: list[dict[str, Any]] = []
    profiled = config.mode == "profile"

    if profiled:
        trace_dir = config.out_dir / "traces"
        count = profiled_step_count()
        log(f"profiling {count} steps under shardscope.capture contract")
        with build_profiler(trace_dir=trace_dir, rank=rank) as prof:
            for _ in range(count):
                step()
                prof.step()
        fence()
        if rank == 0:
            table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
            (config.out_dir / "rank0_key_averages.txt").write_text(table, encoding="utf-8")
        log("profiling done")
    else:
        for window in range(config.windows):
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(config.measured_steps)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(config.measured_steps)]
            losses = []
            fence()
            t0 = time.perf_counter()
            for i in range(config.measured_steps):
                starts[i].record()
                losses.append(step())
                ends[i].record()
            fence()
            local = time.perf_counter() - t0
            gathered = [
                torch.zeros(1, dtype=torch.float64, device=device) for _ in range(world_size)
            ]
            dist.all_gather(gathered, torch.tensor([local], dtype=torch.float64, device=device))
            record = WindowRecord(
                window=window,
                measured_steps=config.measured_steps,
                per_gpu_batch=config.per_gpu_batch,
                world_size=world_size,
                rank_wall_seconds=tuple(float(g.item()) for g in gathered),
            )
            windows.append(record)
            window_losses.append([float(v.item()) for v in losses])
            for i in range(config.measured_steps):
                step_rows.append(
                    {
                        "window": window,
                        "step": i,
                        "device_step_ms": starts[i].elapsed_time(ends[i]),
                        "loss": window_losses[-1][i],
                    }
                )
            log(
                f"window {window}: local {local:.3f}s, max-rank {record.wall_seconds:.3f}s, "
                f"{record.examples_per_second:.1f} examples/s"
            )

    in_sync = _params_in_sync(ddp, device)
    log(f"ddp params in sync across ranks: {in_sync}")

    environment = capture_environment().with_extra(
        profiled=profiled,
        source="examples/train_ddp_resnet50.py",
        rank=rank,
        world_size=world_size,
        device=_device_record(device),
        torchvision_version=torchvision.__version__,
        cudnn_benchmark=True,
        global_batch=global_batch(config, world_size=world_size),
    )
    rank_payload = {
        "run_id": config.run_id,
        "rank": rank,
        "world_size": world_size,
        "profiled": profiled,
        "environment": environment.to_dict(),
        "windows_local_wall_seconds": [w.rank_wall_seconds[rank] for w in windows],
        "ddp_params_in_sync": in_sync,
        "peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }
    (config.out_dir / f"rank{rank}.json").write_text(
        json.dumps(rank_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if step_rows:
        with (config.out_dir / f"rank{rank}_steps.csv").open(
            "w", newline="", encoding="utf-8"
        ) as fh:
            writer = csv.DictWriter(fh, fieldnames=list(step_rows[0]))
            writer.writeheader()
            writer.writerows(step_rows)

    if rank == 0:
        result = {
            "run_id": config.run_id,
            "variant": config.variant,
            "mode": config.mode,
            "world_size": world_size,
            "profiled": profiled,
            "scaling_methodology": (
                "weak: per-GPU batch fixed, global batch = per_gpu_batch * world_size"
            ),
            "timing_contract": (
                "each window bracketed on every rank by cuda.synchronize + dist.barrier; "
                "wall_seconds = max over ranks; examples/s = steps*per_gpu_batch*world_size/wall"
            ),
            "config": config.to_dict(),
            "environment": environment.to_dict(),
            "windows": [w.to_dict() for w in windows],
            "warmup_losses_rank0": warmup_losses,
            "window_losses_rank0": window_losses,
            "ddp_params_in_sync": in_sync,
            "status": "ok",
        }
        (config.out_dir / "result.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        log("wrote result.json")


if __name__ == "__main__":
    raise SystemExit(main())
