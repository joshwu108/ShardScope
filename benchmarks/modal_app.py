"""Modal launcher for the ShardScope DDP experiment.

One ephemeral Modal Function runs ``torchrun`` inside a single container
with 1, 2 or 4 A100-40GB GPUs, writes every artifact to a Modal Volume and
returns the rank-0 result. Nothing is deployed; each invocation is an
ephemeral app that stops when it finishes.

    modal run benchmarks/modal_app.py --gpus 2 --mode smoke
    modal run benchmarks/modal_app.py --gpus 4 --mode bench --variant baseline --launches 2
    modal run benchmarks/modal_app.py --gpus 4 --mode profile
    modal volume get shardscope-ddp-runs /runs runs/modal/   # fetch the evidence

Budget controls (planning/modal-ddp-experiment.md section 4): a hard
per-call ``timeout``, fixed step counts chosen before any run, and
``runs/modal/ledger.csv`` where every launch is logged with its container
time and an estimated cost at the rates recorded below. The estimate is a
local calculation, not a provider-enforced cap.

The torch/torchvision pins match the local virtualenv so the code under test
locally is the code that runs remotely.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

APP_NAME = "shardscope-ddp"
VOLUME_NAME = "shardscope-ddp-runs"
VOLUME_MOUNT = "/vol"
REMOTE_RUNS_ROOT = f"{VOLUME_MOUNT}/runs"
REMOTE_TRAIN_SCRIPT = "/root/examples/train_ddp_resnet50.py"
#: Default GPU model. The experiment started on "A100-40GB", but the 4-GPU
#: containers were allocated A100-SXM4-80GB cards regardless of that pin
#: (recorded in those runs' hardware.txt), so the cells are pinned to the
#: 80 GB part instead and every run records requested vs allocated.
GPU_MODEL = "A100-80GB"
GPU_MODELS = ("A100-40GB", "A100-80GB")
GPU_COUNTS = (1, 2, 4)
TORCH_PIN = "torch==2.14.1"
TORCHVISION_PIN = "torchvision==0.29.2"
NUMPY_PIN = "numpy==2.5.5"

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_LEDGER = REPO_ROOT / "runs" / "modal" / "ledger.csv"


#: ``modal billing rates`` on 2026-12-03 showed A100 40GB at $2.10/hr; the
#: public pricing page showed $0.000608/s (~$2.19/hr). The higher number is
#: used so the estimate errs high.
@dataclass(frozen=True)
class Rates:
    a100_40gb_per_hour: float = 2.19
    cpu_core_per_hour: float = 0.0473
    memory_gib_per_hour: float = 0.008


RATES_2026_12_03 = Rates()

#: Resources per GPU count: 4 loader workers + 1 trainer per rank, plus
#: headroom for the workers8 candidate (Modal's limit is request + 16 cores).
CPU_CORES = {1: 6, 2: 10, 4: 16}
MEMORY_MIB = {1: 16384, 2: 24576, 4: 32768}
TIMEOUTS = {"smoke": 600, "bench": 900, "profile": 900}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(TORCH_PIN, TORCHVISION_PIN, NUMPY_PIN)
    .add_local_python_source("shardscope")
    .add_local_dir(REPO_ROOT / "examples", remote_path="/root/examples")
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)


def gpu_spec(gpu_count: int, model: str = GPU_MODEL) -> str:
    """The exact GPU request string; an explicit memory size, never bare 'A100'."""
    if gpu_count not in GPU_COUNTS:
        raise ValueError(f"gpu_count must be one of {GPU_COUNTS}, got {gpu_count}")
    if model not in GPU_MODELS:
        raise ValueError(f"model must be one of {GPU_MODELS}, got {model!r}")
    return model if gpu_count == 1 else f"{model}:{gpu_count}"


def allocated_gpu_names(nvidia_smi_csv: str) -> list[str]:
    """GPU names from ``nvidia-smi --query-gpu=index,name,... --format=csv``."""
    names = []
    for line in nvidia_smi_csv.splitlines()[1:]:
        cells = [c.strip() for c in line.split(",")]
        if len(cells) >= 2 and cells[0].isdigit():
            names.append(cells[1])
    return names


def gpu_matches_request(names: list[str], request: str) -> bool | None:
    """Whether every allocated GPU carries the requested memory size.

    ``None`` when nothing was observed: an unverified allocation is not a
    verified one.
    """
    if not names:
        return None
    size = request.split(":")[0].rsplit("-", 1)[-1]  # "A100-80GB:4" -> "80GB"
    return all(size in name.replace(" ", "") for name in names)


def torchrun_argv(
    gpu_count: int, train_args: list[str], script: str = REMOTE_TRAIN_SCRIPT
) -> list[str]:
    return [
        "torchrun",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={gpu_count}",
        script,
        *train_args,
    ]


def run_timeout_seconds(mode: str) -> int:
    if mode not in TIMEOUTS:
        raise ValueError(f"mode must be one of {sorted(TIMEOUTS)}, got {mode!r}")
    return TIMEOUTS[mode]


def visible_devices(world_size: int) -> str:
    """``CUDA_VISIBLE_DEVICES`` for the first ``world_size`` GPUs of a container."""
    if world_size not in GPU_COUNTS:
        raise ValueError(f"world_size must be one of {GPU_COUNTS}, got {world_size}")
    return ",".join(str(i) for i in range(world_size))


#: A sweep runs several torchrun invocations in one container. Each gets its
#: own subprocess timeout so one hang cannot consume the whole container.
SWEEP_RUN_TIMEOUT_SECONDS = 300


def sweep_timeout_seconds(run_count: int) -> int:
    return run_count * SWEEP_RUN_TIMEOUT_SECONDS + 120


def sweep_plan(
    *, variants: tuple[str, ...], mode: str, world_sizes: tuple[int, ...]
) -> list[dict[str, Any]]:
    """Every (world size, variant) cell of one sweep, sharing a token.

    A sweep runs all its cells inside *one* container, so baseline and
    candidate at every world size share identical hardware -- the only way a
    scaling table or a before/after comparison is defensible when the
    provider may hand out different A100 SKUs per allocation.
    """
    import secrets

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    token = secrets.token_hex(3)
    return [
        {
            "variant": variant,
            "world_size": ws,
            "run_id": f"{stamp}-{mode}-{variant}-ws{ws}-sweep-{token}",
        }
        for ws in world_sizes
        for variant in variants
    ]


def estimate_cost_usd(
    *, gpu_count: int, seconds: float, cpu_cores: float, memory_gib: float, rates: Rates
) -> float:
    hours = seconds / 3600.0
    return hours * (
        gpu_count * rates.a100_40gb_per_hour
        + cpu_cores * rates.cpu_core_per_hour
        + memory_gib * rates.memory_gib_per_hour
    )


_LEDGER_COLUMNS = (
    "logged_at_utc",
    "run_id",
    "gpu_count",
    "mode",
    "variant",
    "container_seconds",
    "estimated_usd",
    "returncode",
)


def append_ledger(
    path: Path,
    *,
    run_id: str,
    gpu_count: int,
    mode: str,
    variant: str,
    container_seconds: float | None,
    estimated_usd: float,
    returncode: int | None,
) -> None:
    """Append one launch. A failed launch is a row too; it still cost money."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_LEDGER_COLUMNS))
        if new:
            writer.writeheader()
        writer.writerow(
            {
                "logged_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "run_id": run_id,
                "gpu_count": gpu_count,
                "mode": mode,
                "variant": variant,
                "container_seconds": ""
                if container_seconds is None
                else f"{container_seconds:.1f}",
                "estimated_usd": f"{estimated_usd:.4f}",
                "returncode": "" if returncode is None else returncode,
            }
        )


def ledger_total_usd(path: Path) -> float:
    with path.open(encoding="utf-8", newline="") as handle:
        return sum(float(row["estimated_usd"]) for row in csv.DictReader(handle))


_SMI_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max",
    "--format=csv",
]


def _hardware_report() -> tuple[str, list[str]]:
    """Return the nvidia-smi evidence text and the allocated GPU names."""
    import subprocess

    chunks = []
    names: list[str] = []
    for argv in (_SMI_QUERY, ["nvidia-smi", "topo", "-m"], ["nvidia-smi", "nvlink", "--status"]):
        try:
            out = subprocess.run(argv, capture_output=True, text=True, timeout=60)
            chunks.append(f"$ {' '.join(argv)}\n{out.stdout}{out.stderr}")
            if argv is _SMI_QUERY:
                names = allocated_gpu_names(out.stdout)
        except Exception as exc:  # the report is evidence, not a gate
            chunks.append(f"$ {' '.join(argv)}\nunavailable: {exc!r}")
    return "\n".join(chunks), names


def _run_torchrun(
    *,
    run_id: str,
    world_size: int,
    mode: str,
    variant: str,
    extra_args: list[str],
    gpu_request: str,
    container_gpu_count: int,
    sweep_id: str | None,
    timeout_seconds: int | None = None,
) -> dict:
    """Run torchrun once for ``world_size`` ranks and persist the evidence."""
    import json
    import os
    import subprocess
    import time

    run_dir = Path(REMOTE_RUNS_ROOT) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    report, gpu_names = _hardware_report()
    (run_dir / "hardware.txt").write_text(report, encoding="utf-8")

    argv = torchrun_argv(
        world_size,
        [
            "--variant",
            variant,
            "--mode",
            mode,
            "--out-dir",
            str(run_dir),
            "--run-id",
            run_id,
            *extra_args,
        ],
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": visible_devices(world_size)}
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    try:
        completed = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            timeout=timeout_seconds,
        )
        returncode, output = completed.returncode, completed.stdout
    except subprocess.TimeoutExpired as exc:
        partial = (
            exc.stdout.decode("utf-8", "replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        returncode, output = -9, partial + f"\n[launcher] killed after {timeout_seconds}s timeout\n"
    elapsed = time.perf_counter() - t0
    (run_dir / "launcher.log").write_text(output, encoding="utf-8")

    result_path = run_dir / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    meta = {
        "run_id": run_id,
        "sweep_id": sweep_id,
        "gpu_requested": gpu_request,
        "gpu_allocated": gpu_names,
        "gpu_matches_request": gpu_matches_request(gpu_names, gpu_request),
        "container_gpu_count": container_gpu_count,
        "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
        "gpu_count": world_size,
        "mode": mode,
        "variant": variant,
        "argv": argv,
        "returncode": returncode,
        "run_timeout_seconds": timeout_seconds,
        "torchrun_seconds": elapsed,
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "image_pins": [TORCH_PIN, TORCHVISION_PIN, NUMPY_PIN],
        "result_json_present": result is not None,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    volume.commit()
    return {"meta": meta, "result": result, "log_tail": output[-4000:]}


@app.function(volumes={VOLUME_MOUNT: volume}, timeout=TIMEOUTS["bench"])
def launch(
    run_id: str,
    gpu_count: int,
    mode: str,
    variant: str,
    extra_args: list[str],
    gpu_request: str = GPU_MODEL,
) -> dict:
    """Run torchrun once inside this container using every GPU it has."""
    return _run_torchrun(
        run_id=run_id,
        world_size=gpu_count,
        mode=mode,
        variant=variant,
        extra_args=extra_args,
        gpu_request=gpu_request,
        container_gpu_count=gpu_count,
        sweep_id=None,
    )


@app.function(volumes={VOLUME_MOUNT: volume}, timeout=sweep_timeout_seconds(6))
def launch_sweep(
    plan: list[dict[str, Any]],
    container_gpu_count: int,
    mode: str,
    extra_args: list[str],
    gpu_request: str,
) -> list[dict]:
    """Run every cell of ``plan`` back to back on this one container."""
    sweep_id = plan[0]["run_id"].rsplit("-", 1)[-1]
    return [
        _run_torchrun(
            run_id=cell["run_id"],
            world_size=cell["world_size"],
            mode=mode,
            variant=cell["variant"],
            extra_args=extra_args,
            gpu_request=gpu_request,
            container_gpu_count=container_gpu_count,
            sweep_id=sweep_id,
            timeout_seconds=SWEEP_RUN_TIMEOUT_SECONDS,
        )
        for cell in plan
    ]


def _print_outcome(outcome: dict[str, Any]) -> None:
    meta = outcome["meta"]
    print(
        f"  {meta['run_id']}: returncode={meta['returncode']} "
        f"torchrun_seconds={meta['torchrun_seconds']:.1f} allocated={meta['gpu_allocated']} "
        f"matches_request={meta['gpu_matches_request']} "
        f"visible={meta['cuda_visible_devices']}"
    )
    result = outcome["result"]
    if result is None:
        print("  no result.json; launcher log tail:\n" + outcome["log_tail"])
        return
    for window in result["windows"]:
        print(
            f"    window {window['window']}: {window['examples_per_second']:.1f} examples/s "
            f"(wall {window['wall_seconds']:.3f}s)"
        )
    print(f"    ddp_params_in_sync={result['ddp_params_in_sync']} profiled={result['profiled']}")


def _run_sweeps(
    gpus: int, mode: str, variants: tuple[str, ...], launches: int, gpu_model: str, extra: list[str]
) -> None:
    """Every variant at world sizes 1, 2 and ``gpus``, inside one ``gpus``-GPU container."""
    world_sizes = tuple(ws for ws in GPU_COUNTS if ws <= gpus)
    run_count = len(world_sizes) * len(variants)
    timeout = sweep_timeout_seconds(run_count)
    request = gpu_spec(gpus, gpu_model)
    cpu, mem = CPU_CORES[gpus], MEMORY_MIB[gpus]
    worst_case = estimate_cost_usd(
        gpu_count=gpus,
        seconds=timeout,
        cpu_cores=cpu,
        memory_gib=mem / 1024,
        rates=RATES_2026_12_03,
    )
    print(
        f"plan: {launches} sweep(s) of {variants} x world sizes {world_sizes} inside one "
        f"{request} container, mode={mode}, container timeout={timeout}s, per-run timeout "
        f"{SWEEP_RUN_TIMEOUT_SECONDS}s; worst case per sweep ${worst_case:.2f}"
    )
    fn = launch_sweep.with_options(gpu=request, cpu=cpu, memory=mem, timeout=timeout)
    for index in range(launches):
        plan = sweep_plan(variants=variants, mode=mode, world_sizes=world_sizes)
        sweep_id = plan[0]["run_id"].rsplit("-", 1)[-1]
        print(f"[{index + 1}/{launches}] launching sweep {sweep_id} ({run_count} runs)")
        outcomes: list[dict[str, Any]] | None = None
        try:
            outcomes = fn.remote(plan, gpus, mode, extra, request)
        finally:
            seconds = (
                None if outcomes is None else sum(o["meta"]["torchrun_seconds"] for o in outcomes)
            )
            billed = (seconds or timeout) + 90
            append_ledger(
                LOCAL_LEDGER,
                run_id=f"sweep-{sweep_id}",
                gpu_count=gpus,
                mode=mode,
                variant="+".join(variants),
                container_seconds=None if seconds is None else billed,
                estimated_usd=estimate_cost_usd(
                    gpu_count=gpus,
                    seconds=billed,
                    cpu_cores=cpu,
                    memory_gib=mem / 1024,
                    rates=RATES_2026_12_03,
                ),
                returncode=None
                if outcomes is None
                else max(o["meta"]["returncode"] for o in outcomes),
            )
        for outcome in outcomes:
            _print_outcome(outcome)
    print(f"ledger total so far: ${ledger_total_usd(LOCAL_LEDGER):.2f} ({LOCAL_LEDGER})")
    print(f"fetch evidence: modal volume get {VOLUME_NAME} /runs runs/modal/")


@app.local_entrypoint()
def main(
    gpus: int = 1,
    mode: str = "smoke",
    variant: str = "baseline",
    launches: int = 1,
    warmup_steps: int = 20,
    measured_steps: int = 100,
    windows: int = 3,
    gpu_model: str = GPU_MODEL,
    sweep: bool = False,
    sweep_variants: str = "baseline,async_h2d",
) -> None:
    sys.path.insert(0, str(REPO_ROOT / "examples"))
    import train_ddp_resnet50 as train_ddp

    if variant not in train_ddp.VARIANTS:
        raise SystemExit(f"unknown variant {variant!r}; known: {sorted(train_ddp.VARIANTS)}")
    extra = [
        "--warmup-steps",
        str(warmup_steps),
        "--measured-steps",
        str(measured_steps),
        "--windows",
        str(windows),
    ]
    if sweep:
        variants = tuple(v.strip() for v in sweep_variants.split(",") if v.strip())
        unknown = sorted(set(variants) - set(train_ddp.VARIANTS))
        if unknown:
            raise SystemExit(f"unknown sweep variants {unknown}")
        _run_sweeps(gpus, mode, variants, launches, gpu_model, extra)
        return
    timeout = run_timeout_seconds(mode)
    request = gpu_spec(gpus, gpu_model)
    cpu, mem = CPU_CORES[gpus], MEMORY_MIB[gpus]
    worst_case = estimate_cost_usd(
        gpu_count=gpus,
        seconds=timeout,
        cpu_cores=cpu,
        memory_gib=mem / 1024,
        rates=RATES_2026_12_03,
    )
    print(
        f"plan: {launches} launch(es) of {request} mode={mode} variant={variant} "
        f"timeout={timeout}s cpu={cpu} mem={mem}MiB; worst case per launch ${worst_case:.2f}"
    )
    fn = launch.with_options(gpu=request, cpu=cpu, memory=mem, timeout=timeout)
    for index in range(launches):
        run_id = train_ddp.new_run_id(variant=variant, world_size=gpus, mode=mode)
        print(f"[{index + 1}/{launches}] launching {run_id}")
        outcome: dict[str, Any] | None = None
        try:
            outcome = fn.remote(run_id, gpus, mode, variant, extra, request)
        finally:
            seconds = None if outcome is None else outcome["meta"]["torchrun_seconds"]
            # Container time exceeds torchrun time by image pull/startup; add
            # a fixed 90 s allowance so the ledger errs high.
            billed = (seconds or timeout) + 90
            append_ledger(
                LOCAL_LEDGER,
                run_id=run_id,
                gpu_count=gpus,
                mode=mode,
                variant=variant,
                container_seconds=None if seconds is None else billed,
                estimated_usd=estimate_cost_usd(
                    gpu_count=gpus,
                    seconds=billed,
                    cpu_cores=cpu,
                    memory_gib=mem / 1024,
                    rates=RATES_2026_12_03,
                ),
                returncode=None if outcome is None else outcome["meta"]["returncode"],
            )
        meta = outcome["meta"]
        print(
            f"  returncode={meta['returncode']} torchrun_seconds={meta['torchrun_seconds']:.1f} "
            f"allocated={meta['gpu_allocated']} matches_request={meta['gpu_matches_request']}"
        )
        result = outcome["result"]
        if result is None:
            print("  no result.json; launcher log tail:\n" + outcome["log_tail"])
            continue
        for window in result["windows"]:
            print(
                f"  window {window['window']}: {window['examples_per_second']:.1f} examples/s "
                f"(wall {window['wall_seconds']:.3f}s, ranks {window['rank_wall_seconds']})"
            )
        print(f"  ddp_params_in_sync={result['ddp_params_in_sync']} profiled={result['profiled']}")
    print(f"ledger total so far: ${ledger_total_usd(LOCAL_LEDGER):.2f} ({LOCAL_LEDGER})")
    print(f"fetch evidence: modal volume get {VOLUME_NAME} /runs runs/modal/")
