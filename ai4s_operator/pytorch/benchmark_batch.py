#!/usr/bin/env python3
"""Batch golden generation, graded accuracy, and gated performance; one process per case."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import uuid

from accuracy_grading import grade_cfg, is_pass, load_policy
from discover_operators import imports_jax
from fixed_graph import check_fixed_graph_options, load_fixed_graph_table
from graph_configuration import parse_repeats

SCRIPT_DIR = Path(__file__).resolve().parent
DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16", "fp64": "float64"}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def select_operators(operator_dir, operator_list=None):
    """Select non-JAX operators, preserving an explicit list's line order."""
    if operator_list is None:
        return sorted(p for p in operator_dir.glob("*.py") if not imports_jax(p))

    try:
        lines = operator_list.read_text().splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read operator list {operator_list}: {exc}") from exc

    operators, seen = [], set()
    for line_number, raw in enumerate(lines, 1):
        entry = raw.strip()
        if not entry or entry.startswith("#"):
            continue
        name = Path(entry)
        if name.name != entry:
            raise ValueError(
                f"{operator_list}:{line_number}: use a filename relative to --operator-dir, not a path: {entry}")
        if not name.suffix:
            name = name.with_suffix(".py")
        elif name.suffix != ".py":
            raise ValueError(f"{operator_list}:{line_number}: operator must be a .py file: {entry}")
        path = operator_dir / name
        if not path.is_file():
            raise ValueError(f"{operator_list}:{line_number}: operator file does not exist: {path}")
        resolved = path.resolve()
        if resolved in seen:
            raise ValueError(f"{operator_list}:{line_number}: duplicate operator: {name.name}")
        if imports_jax(path):
            raise ValueError(f"{operator_list}:{line_number}: JAX operator is not valid for PyTorch: {name.name}")
        seen.add(resolved)
        operators.append(path)
    if not operators:
        raise ValueError(f"operator list contains no operators: {operator_list}")
    return operators


def golden_ready(directory, op, with_backward, seed, target_dtype="float64"):
    meta = read_json(directory / "meta.json")
    if not meta or meta.get("schema_version") != 2 or meta.get("status") != "success":
        return False
    checks = {"op": op.stem, "reference_device": "cpu", "reference_dtype": "float64",
              "target_dtype": target_dtype,
              "with_backward": with_backward, "seed": seed,
              "source_sha256": hashlib.sha256(op.read_bytes()).hexdigest()}
    files = ["case.pt", "outputs.pt"] + (["gradients.pt"] if with_backward else [])
    return all(meta.get(k) == v for k, v in checks.items()) and all((directory / f).is_file() for f in files)


def accuracy_matches(path, golden, op, args, policy):
    """Whether an existing accuracy result belongs to the requested case/configuration."""
    result, meta = read_json(path), read_json(golden / "meta.json")
    if not result or not meta or result.get("status") != "success":
        return False
    expected = {"op": op.stem, "dtype": DTYPES[args.dtype], "device": args.device,
                "mode": "validate", "with_backward": args.with_backward,
                "case_id": meta.get("case_id"), "policy_version": policy["version"],
                "transcendental_factor": args.transcendental_factor}
    if any(result.get(k) != v for k, v in expected.items()):
        return False
    return True


def accuracy_ready(path, golden, op, args, policy):
    if not accuracy_matches(path, golden, op, args, policy):
        return False
    result = read_json(path)
    return is_pass(policy, result.get("accuracy_grade"), args.accept_grade)


def _split_timing(accuracy_path, performance_path, execution):
    """Write the perf JSON from the timing block of a graded run (single-pass mode)."""
    try:
        data = json.loads(Path(accuracy_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    timing = data.get("timing")
    if (data.get("status") != "success" or not isinstance(timing, dict)
            or timing.get("execution_mode") != execution or not timing.get("metrics")):
        return False
    perf = {k: v for k, v in data.items() if k not in ("timing", "outputs", "gradient_evaluation")}
    perf.update(timing)
    perf["mode"] = "performance"
    perf["metrics"] = timing["metrics"]
    perf["status"] = "success"
    temporary = performance_path.with_name(performance_path.name + "." + uuid.uuid4().hex + ".tmp")
    write_json(temporary, perf)
    temporary.replace(performance_path)
    return True


def run_child(command, output, log, mode, op, args):
    """Stage JSON results atomically so a failed retry cannot expose a stale success."""
    if args.dry_run:
        import shlex
        print(shlex.join(command + ["--output", str(output)]))
        return {"op": op.stem, "mode": mode, "status": "dry_run"}
    log.parent.mkdir(parents=True, exist_ok=True)
    temporary = output if mode == "golden" else output.with_name(output.name + "." + uuid.uuid4().hex + ".tmp")
    command = command + ["--output", str(temporary)]
    reason = None
    with log.open("w") as stream:
        try:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                     timeout=args.timeout, check=False)
            code = process.returncode
        except subprocess.TimeoutExpired:
            code, reason = 124, "operator process exceeded --timeout"
        except OSError as exc:
            code, reason = 1, str(exc)
    result_file = output / ("meta.json" if code == 0 else "error.json") if mode == "golden" else temporary
    result = read_json(result_file)
    missing_payload = not isinstance(result, dict)
    # A killed process or missing PyTorch may not have produced its own error JSON.
    if not isinstance(result, dict) or (code not in (0, 2, 3)):
        payload = result if isinstance(result, dict) else {}
        result = {"op": op.stem, "operator": op.stem, "mode": mode,
                  "dtype": "float64" if mode == "golden" else DTYPES[args.dtype],
                  "device": "cpu" if mode == "golden" else args.device,
                  "status": "unsupported_cuda_graph" if payload.get("status") == "unsupported_cuda_graph" else "error",
                  "execution_mode": payload.get("execution_mode"),
                  "requested_execution_mode": payload.get("requested_execution_mode"),
                  "requested_graph_repeats": payload.get("requested_graph_repeats"),
                  "error_type": payload.get("error_type"),
                  "accuracy_grade": None, "metrics": {}, "exec_eff": None,
                  "error": reason or (result.get("error") if isinstance(result, dict) else None)
                  or f"child exited with code {code}; see {log}"}
    if mode != "golden":
        write_json(temporary, result)
        temporary.replace(output)
    elif code != 0 or missing_payload:
        # A child can exit successfully without writing its contract (for
        # example, an interrupted wrapper).  Keep the failure visible instead
        # of leaving an apparently usable golden directory behind.
        write_json(output / "error.json", result)
    status = result.get("status", "error")
    if code == 2:
        status = "below_accept_grade"
    elif code != 0 and status == "success":
        status = "error"
    execution = result.get("execution_mode") if mode == "performance" else None
    print(f"  {mode}: {status}" + (f" ({execution})" if execution else ""), flush=True)
    return {"op": op.stem, "mode": mode, "status": status, "exit_code": code,
            "accuracy_grade": result.get("accuracy_grade"), "log": str(log),
            "result": str(output), "error": result.get("error"),
            "execution_mode": execution, "fallback_reason": result.get("fallback_reason")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator-dir", type=Path,
                        default=SCRIPT_DIR.parent / "operators")
    parser.add_argument("--operator-list", type=Path,
                        help="optional text file with one operator filename per line; order is preserved")
    parser.add_argument("--mode", choices=["all", "golden", "validate", "performance"], default="all")
    parser.add_argument("--device", default="cuda", help="explicit target device, e.g. cuda, cuda:0 or cpu")
    parser.add_argument("--dtype", choices=DTYPES, default="fp32")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "results" / "batch")
    parser.add_argument("--golden-dir", type=Path,
                        help="optional external directory containing per-operator CPU FP64 golden folders")
    parser.add_argument("--skip-golden", action="store_true", help="reuse existing goldens in all mode")
    parser.add_argument("--with-backward", action="store_true")
    parser.add_argument("--accept-grade", default=None,
                        help="acceptance grade; defaults to the policy grades.accept_grade")
    parser.add_argument("--skip-accuracy-gate", action="store_true",
                        help="measure without an accuracy gate; fixed Graph performance can rebuild inputs without golden")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--experimental-graph-options", action="store_true",
                        help="opt in to offline experiments outside the fixed Graph protocol")
    parser.add_argument("--graph-repeats", type=parse_repeats, help="experimental repeats per Graph")
    parser.add_argument("--graph-plan-dir", type=Path, help="shared experimental auto-K plans")
    parser.add_argument("--graph-target-us", type=float, default=1000.0)
    parser.add_argument("--graph-max-repeats", type=int, default=100)
    parser.add_argument("--graph-memory-budget-mib", type=float, default=8192.0)
    parser.add_argument("--warmup-seconds", type=float, default=0.0)
    parser.add_argument("--execution-mode", choices=["eager", "cuda_graph", "compile", "compile_cudagraph"],
                        help="execution path; defaults to CUDA Graph for GPU performance and eager for validation")
    parser.add_argument("--graph-fallback", choices=["error", "eager"], default="error")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy", type=Path, default=SCRIPT_DIR.parent / "accuracy_policy.json")
    parser.add_argument("--transcendental-factor", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--accuracy-probe", type=int, default=10,
                        help="consecutive matching combined grades required to stop validation")
    parser.add_argument("--accuracy-repeat", type=int, default=1,
                        help="maximum graded validation repeats; the child reports the median iteration")
    parser.add_argument("--keep-timing-samples", action="store_true",
                        help="retain full validation timing samples for performance reporting")
    parser.add_argument("--timeout", type=float, help="optional timeout in seconds for each operator/stage")
    parser.add_argument("--dry-run", action="store_true", help="print planned commands only; no operators or writes")
    args = parser.parse_args()
    validate_execution = args.execution_mode or "eager"
    args.execution_mode = args.execution_mode or ("cuda_graph" if args.mode in ("all", "performance") else "eager")
    if args.device != "cpu" and args.device != "cuda" and not (
            args.device.startswith("cuda:") and args.device[5:].isdigit()):
        parser.error("--device must be cpu, cuda or cuda:<index>")
    if args.warmup < 0 or args.iterations < 1 or (args.timeout is not None and args.timeout <= 0):
        parser.error("invalid warmup, iterations or timeout")
    if args.accuracy_repeat < 1 or args.accuracy_probe < 1:
        parser.error("accuracy repeat and probe must be positive")
    if args.skip_golden and args.mode != "all":
        parser.error("--skip-golden requires --mode all")
    if not math.isfinite(args.warmup_seconds) or args.warmup_seconds < 0:
        parser.error("invalid graph repeats or warmup seconds")
    if (not math.isfinite(args.graph_target_us) or args.graph_target_us <= 0 or args.graph_max_repeats < 1
            or not math.isfinite(args.graph_memory_budget_mib) or args.graph_memory_budget_mib <= 0):
        parser.error("invalid graph calibration limits")
    if args.graph_plan_dir and args.graph_repeats != "auto":
        parser.error("--graph-plan-dir requires --graph-repeats auto")
    if (args.graph_repeats not in (None, 1) or args.warmup_seconds > 0) and (
            args.execution_mode != "cuda_graph" or args.device == "cpu"):
        parser.error("graph repeats / time warmup require CUDA Graph on CUDA")
    args.operator_dir = args.operator_dir.resolve()
    args.operator_list = args.operator_list.resolve() if args.operator_list else None
    args.output_dir = args.output_dir.resolve()
    args.golden_dir = args.golden_dir.resolve() if args.golden_dir else None
    args.policy = args.policy.resolve()
    fixed_graph = (args.mode in ("all", "performance") and args.device != "cpu"
                   and args.execution_mode == "cuda_graph" and not args.experimental_graph_options)
    if fixed_graph:
        validate_execution = "eager"
    if not args.experimental_graph_options and (
            args.graph_repeats not in (None, 1) or args.warmup_seconds > 0
            or fixed_graph and args.graph_repeats is not None):
        parser.error("manual Graph options require --experimental-graph-options")
    use_inputs_without_golden = (fixed_graph and args.mode == "performance"
                                 and args.skip_accuracy_gate and args.golden_dir is None)
    try:
        operators = select_operators(args.operator_dir, args.operator_list)
        if fixed_graph:
            table = load_fixed_graph_table(args.with_backward)
            check_fixed_graph_options(args, table["profile"])
            fixed_cases = table["cases"]
            if args.mode == "performance" and args.operator_list is None:
                missing = sorted(fixed_cases.keys() - {op.stem for op in operators})
                if missing and args.operator_dir == (SCRIPT_DIR.parent / "operators").resolve():
                    raise ValueError("fixed Graph operators missing from source: " + ", ".join(missing))
                operators = [op for op in operators if op.stem in fixed_cases]
    except ValueError as exc:
        parser.error(str(exc))
    if not operators:
        parser.error("no non-JAX operator files found")
    policy = load_policy(args.policy)
    cfg = grade_cfg(policy)
    args.accept_grade = args.accept_grade or cfg["accept_grade"]
    if args.accept_grade not in cfg["rank"]:
        parser.error(f"--accept-grade {args.accept_grade} not in policy grades {cfg['order']}")
    scope = "forward_backward" if args.with_backward else "forward"
    root = args.output_dir / scope
    golden_root = args.golden_dir if args.golden_dir else root / "golden"
    target = f"{args.device.replace(':', '_')}/{args.dtype}"
    golden_dtype = args.dtype
    golden_target = DTYPES[args.dtype]
    # Namespace by REQUESTED mode. Explicit fallback records its actual mode in
    # JSON/CSV; it must never be mistaken for a graph replay measurement.
    execution = "eager" if args.device == "cpu" and args.execution_mode == "cuda_graph" else args.execution_mode
    perf_target = f"{target}/{execution}"
    outcomes, report_paths = [], []
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=True)
        (root / "operator_files.txt").write_text("".join(p.name + "\n" for p in operators))
        if args.mode in ("all", "golden") and not args.skip_golden:
            golden_root.mkdir(parents=True, exist_ok=True)
    for index, op in enumerate(operators, 1):
        print(f"[{index}/{len(operators)}] {op.stem}", flush=True)
        golden = golden_root / op.stem
        accuracy = root / "accuracy" / target / (op.stem + ".json")
        performance = root / "perf" / perf_target / (op.stem + ".json")
        common = [sys.executable, str(SCRIPT_DIR / "benchmark_operator.py"), "--file", str(op),
                  "--policy", str(args.policy), "--seed", str(args.seed)]
        if args.with_backward:
            common += ["--with-backward"]
        outside_fixed_table = fixed_graph and op.stem not in fixed_cases
        if args.mode in ("all", "golden") and not args.skip_golden:
            if not args.dry_run and golden_ready(golden, op, args.with_backward, args.seed, golden_target):
                print("  golden: reused compatible CPU FP64 reference", flush=True)
                outcomes.append({"op": op.stem, "mode": "golden", "status": "reused", "result": str(golden)})
            else:
                outcome = run_child(common + ["--mode", "golden", "--device", "cpu", "--dtype", golden_dtype],
                                    golden, root / "logs" / "golden" / (op.stem + ".log"), "golden", op, args)
                outcomes.append(outcome)
        if args.mode == "golden":
            continue
        if outside_fixed_table and args.mode == "performance":
            outcomes.append({"op": op.stem, "mode": "performance", "status": "missing_fixed_graph_k"})
            print("  performance skipped: no calibrated fixed K", flush=True)
            continue
        if not args.dry_run and not use_inputs_without_golden and not golden_ready(
                golden, op, args.with_backward, args.seed, golden_target):
            outcomes.append({"op": op.stem, "mode": args.mode, "status": "skipped_no_valid_golden"})
            print("  skipped: no compatible CPU FP64 golden", flush=True)
            continue
        target_args = common + ["--device", args.device, "--dtype", args.dtype]
        if not use_inputs_without_golden:
            target_args += ["--golden", str(golden)]
        if args.mode in ("all", "validate"):
            reuse_validation_timing = (args.mode == "all" and execution != "cuda_graph"
                                       and args.accuracy_repeat == args.iterations)
            timing_args = ["--keep-timing-samples"] if args.keep_timing_samples or reuse_validation_timing else []
            outcomes.append(run_child(target_args + timing_args + ["--mode", "validate", "--accept-grade", args.accept_grade,
                                                     "--transcendental-factor", str(args.transcendental_factor),
                                                     "--accuracy-repeat", str(args.accuracy_repeat),
                                                     "--accuracy-probe", str(args.accuracy_probe),
                                                     "--warmup", str(args.warmup),
                                                     "--execution-mode", validate_execution,
                                                     "--graph-fallback", args.graph_fallback],
                                      accuracy, root / "logs" / "accuracy" / target / (op.stem + ".log"),
                                      "validate", op, args))
            if not args.dry_run:
                report_paths.append(accuracy)
                # Reuse timing only in combined Eager runs. Validate-only runs write accuracy results.
                if (reuse_validation_timing
                        and (outcomes[-1]["status"] == "success" or args.skip_accuracy_gate)
                        and _split_timing(accuracy, performance, execution)):
                    report_paths.append(performance)
                    outcomes.append({"op": op.stem, "mode": "performance", "status": "reused_from_validate",
                                     "result": str(performance)})
                    continue
        if args.mode == "validate":
            continue
        if outside_fixed_table:
            outcomes.append({"op": op.stem, "mode": "performance", "status": "skipped_outside_fixed_graph_table"})
            print("  performance skipped: no calibrated fixed K", flush=True)
            continue
        if not args.dry_run and not args.skip_accuracy_gate and not accuracy_ready(accuracy, golden, op, args, policy):
            outcomes.append({"op": op.stem, "mode": "performance", "status": "skipped_accuracy_gate"})
            print(f"  performance skipped: requires accuracy >= {args.accept_grade}", flush=True)
            continue
        if args.mode == "performance" and not args.dry_run and accuracy_matches(accuracy, golden, op, args, policy):
            report_paths.append(accuracy)
        graph_options = []
        if args.experimental_graph_options:
            graph_options = ["--experimental-graph-options", "--graph-target-us", str(args.graph_target_us),
                             "--graph-max-repeats", str(args.graph_max_repeats),
                             "--graph-memory-budget-mib", str(args.graph_memory_budget_mib),
                             "--warmup-seconds", str(args.warmup_seconds)]
            if args.graph_repeats is not None:
                graph_options += ["--graph-repeats", str(args.graph_repeats)]
            if args.graph_plan_dir:
                graph_options += ["--graph-plan", str(args.graph_plan_dir.resolve() / args.device.replace(':', '_')
                                                      / args.dtype / scope / (op.stem + ".json"))]
        outcomes.append(run_child(target_args + graph_options + ["--mode", "performance", "--warmup", str(args.warmup),
                                                 "--iterations", str(args.iterations),
                                                 "--execution-mode", args.execution_mode,
                                                 "--graph-fallback", args.graph_fallback],
                                  performance, root / "logs" / "perf" / perf_target / (op.stem + ".log"),
                                  "performance", op, args))
        if not args.dry_run:
            report_paths.append(performance)
    if args.dry_run:
        return 0
    summary_dir = root / "reports" / (perf_target if args.mode in ("all", "performance") else target)
    write_json(summary_dir / (args.mode + ".summary.json"),
               {"mode": args.mode, "operator_count": len(operators), "skip_accuracy_gate": args.skip_accuracy_gate,
                "accept_grade": args.accept_grade,
                "requested_execution_mode": args.execution_mode, "graph_fallback": args.graph_fallback,
                "operator_list": str(args.operator_list) if args.operator_list else None,
                "golden_dir": None if use_inputs_without_golden else str(golden_root),
                "stage_status_counts": dict(Counter(row["status"] for row in outcomes)), "outcomes": outcomes})
    if report_paths:
        # Use only files selected during this invocation, not stale results from older runs.
        subprocess.run([sys.executable, str(SCRIPT_DIR / "summarize_results.py"), "--inputs",
                        *map(str, report_paths), "--output", str(summary_dir / (args.mode + ".report.json")),
                        "--csv", str(summary_dir / (args.mode + ".report.csv"))], check=True)
    print(f"Results: {root}\nSummary: {summary_dir / (args.mode + '.summary.json')}")
    return 0 if all(row["status"] in ("success", "reused", "reused_from_validate", "skipped_outside_fixed_graph_table")
                    for row in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
