"""Reproducible analysis of the raw DDP run directories.

    python benchmarks/analyze_ddp.py --runs-root runs/modal/runs --out-dir runs/modal/analysis

Reads every ``<run_id>/result.json`` under the root, groups unprofiled
windows by variant and GPU count, and computes the weak-scaling table and
baseline-versus-candidate differences with :mod:`shardscope.ddp_metrics`.
Profiled runs are analyzed separately with :mod:`shardscope.ddp_trace` and never
enter the throughput tables (requirement SS-04). Runs without a
``result.json`` are listed as excluded, not dropped.

Formulas are documented in ``shardscope/ddp_metrics.py``; nothing here
invents a number: a cell that cannot be computed is ``null`` in the JSON and
``n/a`` in the Markdown.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from shardscope.ddp_metrics import relative_change, scaling_table, speedup, summarize_values
from shardscope.ddp_trace import analyze_trace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from train_ddp_resnet50 import compare_loss_trajectories  # noqa: E402  (examples/ is a script dir)

RESULT_JSON = "result.json"


def _load_results(root: Path) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    results = []
    excluded: dict[str, list[str]] = {
        "no_result_json": [],
        "profiled": [],
        "smoke": [],
        "failed": [],
    }
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        path = run_dir / RESULT_JSON
        if not path.is_file():
            excluded["no_result_json"].append(run_dir.name)
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_dir"] = run_dir
        results.append(payload)
    return results, excluded


def _profile_summary(run_dir: Path) -> dict[str, Any]:
    traces = (
        sorted((run_dir / "traces").glob("rank*.pt.trace.json*"))
        if (run_dir / "traces").is_dir()
        else []
    )
    ranks: dict[str, Any] = {}
    for trace in traces:
        try:
            analysis = analyze_trace(trace)
        except ValueError as exc:
            ranks[trace.name] = {"error": str(exc)}
            continue
        payload = analysis.to_dict()
        payload.pop("steps")
        ranks[trace.name] = payload
    return {"trace_files": [t.name for t in traces], "ranks": ranks}


def _gpu_model(result: dict[str, Any]) -> str:
    """The allocated GPU model recorded by rank 0, or ``unknown``.

    Cells are grouped by this, never by the request string: the request is
    what was asked for, the device name is what ran.
    """
    names = (result.get("environment") or {}).get("device_names") or []
    return str(names[0]) if names else "unknown"


def analyze_runs(root: Path) -> dict[str, Any]:
    results, excluded = _load_results(root)
    # variant -> gpu model -> world size -> window rates / run ids
    rates: dict[str, dict[str, dict[int, list[float]]]] = {}
    run_ids: dict[str, dict[str, dict[int, list[str]]]] = {}
    profiles: dict[str, Any] = {}

    for result in results:
        run_id = result.get("run_id") or result["_dir"].name
        if result.get("profiled") or result.get("mode") == "profile":
            excluded["profiled"].append(run_id)
            profiles[run_id] = {
                "variant": result.get("variant"),
                "world_size": result.get("world_size"),
                "gpu_model": _gpu_model(result),
                **_profile_summary(result["_dir"]),
            }
            continue
        if result.get("mode") == "smoke":
            # A smoke run verifies the pipeline with tiny step counts; its
            # one short window is not a throughput measurement.
            excluded["smoke"].append(run_id)
            continue
        if result.get("status") != "ok":
            excluded["failed"].append(run_id)
            continue
        variant, world_size = result["variant"], int(result["world_size"])
        gpu = _gpu_model(result)
        rates.setdefault(variant, {}).setdefault(gpu, {}).setdefault(world_size, []).extend(
            float(w["examples_per_second"]) for w in result["windows"]
        )
        run_ids.setdefault(variant, {}).setdefault(gpu, {}).setdefault(world_size, []).append(
            run_id
        )

    # rank-0 loss trajectories (warmup + first window), keyed like the rates,
    # for the training-behaviour preservation check.
    trajectories: dict[str, dict[str, dict[int, list[tuple[str, list[float]]]]]] = {}
    for result in results:
        if result.get("profiled") or result.get("mode") == "smoke" or result.get("status") != "ok":
            continue
        windows = result.get("window_losses_rank0") or []
        trajectory = list(result.get("warmup_losses_rank0") or []) + (
            list(windows[0]) if windows else []
        )
        if not trajectory:
            continue
        key = (result["variant"], _gpu_model(result), int(result["world_size"]))
        trajectories.setdefault(key[0], {}).setdefault(key[1], {}).setdefault(key[2], []).append(
            (result.get("run_id") or result["_dir"].name, trajectory)
        )

    variants: dict[str, Any] = {}
    for variant, by_gpu in rates.items():
        variants[variant] = {}
        for gpu, by_world in by_gpu.items():
            variants[variant][gpu] = {
                str(row.world_size): {
                    **row.to_dict(),
                    "n_windows": row.rate.n,
                    "windows": list(by_world[row.world_size]),
                    "run_ids": sorted(run_ids[variant][gpu][row.world_size]),
                }
                for row in scaling_table(by_world)
            }

    comparisons: dict[str, Any] = {}
    baseline = rates.get("baseline", {})
    for variant, by_gpu in rates.items():
        if variant == "baseline":
            continue
        comparisons[f"{variant}_vs_baseline"] = {
            gpu: _compare_cells(baseline[gpu], by_world)
            for gpu, by_world in by_gpu.items()
            if gpu in baseline
        }

    sweeps = _sweep_tables(results)

    preservation: dict[str, Any] = {}
    for variant, by_gpu in trajectories.items():
        if variant == "baseline":
            continue
        cells = _preservation_cells(trajectories.get("baseline", {}), by_gpu)
        if cells:
            preservation[f"{variant}_vs_baseline"] = cells

    return {
        "runs_root": str(root),
        "sweeps": sweeps,
        "preservation": preservation,
        "scaling_methodology": (
            "weak scaling: per-GPU batch fixed; speedup = median rate(N) / median rate(1)"
        ),
        "variants": variants,
        "comparisons": comparisons,
        "profiles": profiles,
        "excluded_runs": excluded,
    }


def _compare_cells(
    baseline: dict[int, list[float]], candidate: dict[int, list[float]]
) -> dict[str, Any]:
    cells = {}
    for world_size in sorted(set(candidate) & set(baseline)):
        before = summarize_values(baseline[world_size]).median
        after = summarize_values(candidate[world_size]).median
        cells[str(world_size)] = {
            "baseline_median": before,
            "candidate_median": after,
            "speedup": speedup(baseline=before, candidate=after),
            "relative_change": relative_change(before=before, after=after),
            "baseline_windows": list(baseline[world_size]),
            "candidate_windows": list(candidate[world_size]),
            "baseline_range": [min(baseline[world_size]), max(baseline[world_size])],
            "candidate_range": [min(candidate[world_size]), max(candidate[world_size])],
        }
    return cells


def _sweep_token(run_id: str) -> str | None:
    """``...-sweep-<token>`` run ids belong to one same-container sweep."""
    head, sep, token = run_id.rpartition("-sweep-")
    return token if sep else None


def _sweep_tables(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-sweep scaling tables and paired comparisons.

    Every run of a sweep executed inside the same container, so these are
    the only cells where baseline, candidate and every GPU count share
    identical hardware. Single-container launches are reported separately.
    """
    grouped: dict[str, dict[str, dict[int, list[float]]]] = {}
    gpu_models: dict[str, set[str]] = {}
    for result in results:
        if result.get("profiled") or result.get("mode") != "bench" or result.get("status") != "ok":
            continue
        token = _sweep_token(result.get("run_id") or result["_dir"].name)
        if token is None:
            continue
        variant, world_size = result["variant"], int(result["world_size"])
        grouped.setdefault(token, {}).setdefault(variant, {}).setdefault(world_size, []).extend(
            float(w["examples_per_second"]) for w in result["windows"]
        )
        gpu_models.setdefault(token, set()).add(_gpu_model(result))

    sweeps: dict[str, Any] = {}
    for token, by_variant in grouped.items():
        variants = {
            variant: {
                str(row.world_size): {**row.to_dict(), "windows": list(by_world[row.world_size])}
                for row in scaling_table(by_world)
            }
            for variant, by_world in by_variant.items()
        }
        baseline = by_variant.get("baseline", {})
        comparisons = {
            f"{variant}_vs_baseline": _compare_cells(baseline, by_world)
            for variant, by_world in by_variant.items()
            if variant != "baseline" and baseline
        }
        models = sorted(gpu_models[token])
        sweeps[token] = {
            "gpu_model": models[0] if len(models) == 1 else models,
            "variants": variants,
            "comparisons": comparisons,
        }
    return sweeps


def _pick_pair(
    base_runs: list[tuple[str, list[float]]], runs: list[tuple[str, list[float]]]
) -> tuple[tuple[str, list[float]], tuple[str, list[float]], bool]:
    """Prefer a baseline/candidate pair that ran in the same sweep container."""
    by_token = {_sweep_token(run_id): (run_id, traj) for run_id, traj in base_runs}
    for run_id, traj in runs:
        token = _sweep_token(run_id)
        if token is not None and token in by_token:
            return by_token[token], (run_id, traj), True
    return base_runs[0], runs[0], False


def _preservation_cells(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Loss-trajectory differences, with baseline launch-to-launch noise beside them.

    Trajectories are compared launch-wise: the first baseline launch against
    the first candidate launch at the same GPU model and world size (same
    seed, same data order). bf16 and NCCL reduction order make bitwise
    equality unavailable, so the baseline's own launch-to-launch difference is
    reported as the yardstick rather than a threshold chosen afterwards.
    """
    cells: dict[str, Any] = {}
    for gpu, by_world in candidate.items():
        for world_size, runs in by_world.items():
            base_runs = baseline.get(gpu, {}).get(world_size)
            if not base_runs:
                continue
            base_runs = sorted(base_runs)
            runs = sorted(runs)
            base_pick, cand_pick, paired = _pick_pair(base_runs, runs)
            diff = compare_loss_trajectories(base_pick[1], cand_pick[1])
            noise = (
                compare_loss_trajectories(base_runs[0][1], base_runs[1][1])["max_abs_diff"]
                if len(base_runs) >= 2
                else None
            )
            cells.setdefault(gpu, {})[str(world_size)] = {
                "baseline_run_id": base_pick[0],
                "candidate_run_id": cand_pick[0],
                "paired_in_one_container": paired,
                "steps_compared": diff["steps_compared"],
                "max_abs_diff": diff["max_abs_diff"],
                "baseline_launch_to_launch_max_abs_diff": noise,
                "baseline_final_loss": base_pick[1][-1],
                "candidate_final_loss": cand_pick[1][-1],
            }
    return cells


def _fmt(value: Any, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(analysis: dict[str, Any]) -> str:
    lines = [
        "| variant | GPU model | GPUs | windows | median ex/s | min | max | speedup | efficiency |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for variant, by_gpu in analysis["variants"].items():
        for gpu, cells in by_gpu.items():
            for world_size, cell in cells.items():
                rate = cell["rate"]
                lines.append(
                    f"| {variant} | {gpu} | {world_size} | {cell['n_windows']} | "
                    f"{_fmt(rate['median'])} | {_fmt(rate['min'])} | {_fmt(rate['max'])} | "
                    f"{_fmt(cell['speedup'], 3)} | {_fmt(cell['efficiency'], 3)} |"
                )
    for name, by_gpu in analysis["comparisons"].items():
        for gpu, cells in by_gpu.items():
            lines += [
                "",
                f"**{name}** on {gpu}",
                "",
                "| GPUs | baseline median | candidate median | change |",
                "| --- | --- | --- | --- |",
            ]
            for world_size, cell in cells.items():
                change = cell["relative_change"]
                change_text = "n/a" if change is None else f"{change * 100:+.1f}%"
                before, after = _fmt(cell["baseline_median"]), _fmt(cell["candidate_median"])
                lines.append(f"| {world_size} | {before} | {after} | {change_text} |")
    for token, sweep in analysis.get("sweeps", {}).items():
        lines += [
            "",
            f"**Same-container sweep {token}** on {sweep['gpu_model']} "
            "(every cell below ran on one container)",
            "",
            "| variant | GPUs | windows | median ex/s | min | max | speedup | efficiency |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for variant, cells in sweep["variants"].items():
            for world_size, cell in cells.items():
                rate = cell["rate"]
                lines.append(
                    f"| {variant} | {world_size} | {rate['n']} | {_fmt(rate['median'])} | "
                    f"{_fmt(rate['min'])} | {_fmt(rate['max'])} | {_fmt(cell['speedup'], 3)} | "
                    f"{_fmt(cell['efficiency'], 3)} |"
                )
        for name, cells in sweep["comparisons"].items():
            lines += [
                "",
                f"paired {name}:",
                "",
                "| GPUs | baseline median | candidate median | change |",
                "| --- | --- | --- | --- |",
            ]
            for world_size, cell in cells.items():
                change = cell["relative_change"]
                change_text = "n/a" if change is None else f"{change * 100:+.1f}%"
                before, after = _fmt(cell["baseline_median"]), _fmt(cell["candidate_median"])
                lines.append(f"| {world_size} | {before} | {after} | {change_text} |")
    excluded = analysis["excluded_runs"]
    lines += [
        "",
        f"Excluded: profiled {excluded['profiled']}, smoke {excluded['smoke']}, "
        f"failed {excluded['failed']}, no result.json {excluded['no_result_json']}",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.runs_root.is_dir():
        print(f"error: no such runs root: {args.runs_root}", file=sys.stderr)
        return 2
    analysis = analyze_runs(args.runs_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.out_dir / "summary.md").write_text(render_markdown(analysis), encoding="utf-8")
    print(render_markdown(analysis))
    print(f"wrote {args.out_dir}/summary.json and summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
