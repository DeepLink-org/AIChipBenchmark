#!/usr/bin/env python3
"""JAX smoke, portable CPU FP64 golden, graded validation, and synchronized JIT timing."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

from accuracy_grading import GRADE_ORDER, compare_outputs, load_policy, tensor_leaves, worst_grade
from golden_io import file_hash, load_tree, save_tree
from operator_adapters import ADAPTER_VERSION, bind_forward, configure_profile, create_case

DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16", "fp64": "float64"}
SCRIPT_DIR = Path(__file__).resolve().parent
SCHEMA_VERSION = 3


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def normalize_device(value):
    value = value.replace("cuda", "gpu", 1) if value.startswith("cuda") else value
    if value not in ("cpu", "gpu") and not (value.startswith("gpu:") and value[4:].isdigit()):
        raise argparse.ArgumentTypeError("device must be cpu, gpu or gpu:<index> (cuda aliases accepted)")
    return value


def load_module(path):
    name = "_ai4s_jax_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def block_tree(jax, value):
    for leaf in jax.tree_util.tree_leaves(value):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    return value


def build_step(jax, forward, with_backward):
    if not with_backward:
        return forward
    def step(params, values, indices):
        outputs, pullback = jax.vjp(lambda p, v: forward(p, v, indices), params, values)
        cotangents = jax.tree_util.tree_map(jax.numpy.ones_like, outputs)
        parameter_grads, input_grads = pullback(cotangents)
        return outputs, {"parameters": parameter_grads, "inputs": input_grads}
    return step


def prepare_arguments(jax, case, dtype, device):
    import numpy as np
    target = getattr(jax.numpy, DTYPES[dtype])
    def convert(value):
        arr = np.asarray(value)
        if arr.dtype.kind == "c":
            arr = arr.astype(np.complex128 if dtype == "fp64" else np.complex64)
        elif arr.dtype.kind == "f" or arr.dtype.name == "bfloat16":
            # Create host arrays first so transfers are finished before timing.
            arr = arr.astype(target)
        return jax.device_put(arr, device)
    args = jax.tree_util.tree_map(convert, (case["params"], case["values"], case["indices"]))
    return block_tree(jax, args)


def check_reference(tree):
    import numpy as np
    for path, array in tensor_leaves(tree).items():
        if array.dtype.kind in "fc":
            if array.dtype not in (np.dtype("float64"), np.dtype("complex128")):
                raise ValueError(f"{path}: CPU reference is {array.dtype}, expected FP64/complex128")
            if np.isnan(array).any():
                raise ValueError(f"{path}: CPU reference contains NaN")


def load_golden(directory, args):
    meta = json.loads((directory / "meta.json").read_text())
    checks = {"schema_version": SCHEMA_VERSION, "framework": "jax", "status": "success",
              "op": args.file.stem, "source_sha256": file_hash(args.file),
              "reference_device": "cpu", "reference_dtype": "float64", "seed": args.seed,
              "profile": args.profile, "with_backward": args.with_backward,
              "adapter_version": ADAPTER_VERSION, "matmul_precision": "highest", "jax_enable_x64": True}
    for key, expected in checks.items():
        if meta.get(key) != expected:
            raise ValueError(f"incompatible golden {key}: {meta.get(key)!r} != {expected!r}; regenerate golden")
    required = ["case.npz", "outputs.npz"] + (["gradients.npz"] if args.with_backward else [])
    for filename in required:
        if meta.get("artifact_sha256", {}).get(filename) != file_hash(directory / filename):
            raise ValueError(f"golden artifact checksum mismatch: {filename}")
    return load_tree(directory / "case.npz"), meta


def run(args, result):
    import numpy as np
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if args.device == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    platform_name, _, index = args.device.partition(":")
    device = jax.devices(platform_name)[int(index or 0)]
    result.update({"jax_version": jax.__version__, "python_version": platform.python_version(),
                   "device_kind": device.device_kind, "backend": device.platform,
                   "source_sha256": file_hash(args.file)})
    module = load_module(args.file)
    configure_profile(module, args.file.stem, args.profile)
    if args.mode in ("validate", "performance"):
        case, meta = load_golden(args.golden, args)
        result["case_id"] = meta["case_id"]
    else:
        # Generate once on CPU. Golden stores these initialized values exactly.
        with jax.default_device(jax.devices("cpu")[0]):
            case = jax.device_get(create_case(module, args.file.stem, args.seed))
    forward = bind_forward(module, args.file.stem, case["static"])
    step = build_step(jax, forward, args.with_backward)
    arguments = prepare_arguments(jax, case, args.dtype, device)
    with jax.default_device(device):
        started = time.perf_counter()
        compiled = jax.jit(step).lower(*arguments).compile()
        result["compile_time_ms"] = (time.perf_counter() - started) * 1000
        measured = block_tree(jax, compiled(*arguments))
        if args.mode == "performance":
            del measured
            for _ in range(args.warmup):
                warm = block_tree(jax, compiled(*arguments))
                del warm
            durations = []
            for _ in range(args.iterations):
                start = time.perf_counter()
                value = block_tree(jax, compiled(*arguments))
                durations.append((time.perf_counter() - start) * 1e6)
                del value
            median = float(np.median(durations))
            result.update({"status": "success", "timing_method": "jax_blocking_wall",
                           "timing_scope": "forward_backward" if args.with_backward else "forward",
                           "warmup": args.warmup, "iterations": args.iterations,
                           "metrics": {"kernel_time_us": median}, "latency_mean_us": float(np.mean(durations)),
                           "latency_p95_us": float(np.percentile(durations, 95)),
                           "latency_min_us": float(min(durations))})
            # JAX exposes allocator statistics on some backends, without a peak reset API.
            try:
                stats = device.memory_stats()
            except (AttributeError, NotImplementedError, RuntimeError):
                stats = None
            peak = stats.get("peak_bytes_in_use") if stats else None
            result["allocator_peak_memory_mib"] = peak / 1024**2 if peak is not None else None
            result["memory_scope"] = "process_allocator_peak_including_compilation"
            if args.baseline_result:
                baseline = json.loads(args.baseline_result.read_text())
                for key in ("framework", "op", "dtype", "case_id", "profile", "with_backward",
                            "timing_method", "timing_scope", "adapter_version", "matmul_precision", "jax_enable_x64"):
                    if baseline.get(key) != result.get(key):
                        raise ValueError(f"baseline configuration mismatch: {key}")
                base_time = baseline.get("metrics", {}).get("kernel_time_us")
                if baseline.get("status") != "success" or baseline.get("mode") != "performance" or not base_time or base_time <= 0:
                    raise ValueError("baseline must be a successful positive-latency performance result")
                result["exec_eff_ratio"] = base_time / median
                result["exec_eff"] = f"{base_time / median * 100:.2f}%"
            return 0
        host = jax.device_get(measured)
    outputs, gradients = host if args.with_backward else (host, None)
    if args.mode == "smoke":
        result.update({"status": "success", "output_shapes": {p: list(a.shape) for p, a in tensor_leaves(outputs).items()}})
        return 0
    if args.mode == "golden":
        check_reference(outputs)
        if args.with_backward:
            check_reference(gradients)
        save_tree(args.output / "case.npz", case)
        save_tree(args.output / "outputs.npz", outputs)
        if args.with_backward:
            save_tree(args.output / "gradients.npz", gradients)
        artifacts = ["case.npz", "outputs.npz"] + (["gradients.npz"] if args.with_backward else [])
        hashes = {name: file_hash(args.output / name) for name in artifacts}
        identity = {key: result[key] for key in ("op", "source_sha256", "profile", "seed", "adapter_version", "with_backward")}
        identity["case_sha256"] = hashes["case.npz"]
        result.update({"status": "success", "reference_device": "cpu", "reference_dtype": "float64",
                       "artifact_sha256": hashes, "case_id": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()})
        return 0
    forward_grade = compare_outputs(outputs, load_tree(args.golden / "outputs.npz"), args.dtype, args.policy_data, args.transcendental_factor)
    grad_grade = compare_outputs(gradients, load_tree(args.golden / "gradients.npz"), args.dtype, args.policy_data, args.transcendental_factor) if args.with_backward else None
    grade = worst_grade([forward_grade["accuracy_grade"], grad_grade["accuracy_grade"] if grad_grade else None])
    passed = grade is not None and GRADE_ORDER[grade] <= GRADE_ORDER[args.accept_grade]
    result.update({"status": "success" if grade else "not_evaluated", "accuracy_grade": grade,
                   "passed": passed, "accept_grade": args.accept_grade, "metrics": forward_grade["metrics"],
                   "forward_accuracy": forward_grade, "gradient_accuracy": grad_grade})
    return (0 if passed else 2) if grade else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=["smoke", "golden", "validate", "performance"])
    parser.add_argument("--device", type=normalize_device, default="gpu")
    parser.add_argument("--dtype", choices=DTYPES, default="fp32")
    parser.add_argument("--profile", choices=["canonical", "small"], default="canonical")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy", type=Path, default=SCRIPT_DIR.parent / "accuracy_policy.json")
    parser.add_argument("--accept-grade", choices=["S", "A", "B"], default="B")
    parser.add_argument("--transcendental-factor", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--with-backward", action="store_true")
    parser.add_argument("--baseline-result", type=Path)
    args = parser.parse_args()
    if args.mode in ("validate", "performance") and not args.golden:
        parser.error("validate/performance require --golden")
    if args.warmup < 0 or args.iterations < 1:
        parser.error("warmup must be nonnegative and iterations must be positive")
    if args.mode == "golden":
        args.device, args.dtype = "cpu", "fp64"
        # Invalidate an earlier reference before overwriting its artifacts.
        args.output.mkdir(parents=True, exist_ok=True)
        for stale in ("meta.json", "error.json", "gradients.npz"):
            (args.output / stale).unlink(missing_ok=True)
    args.file = args.file.resolve()
    result = {"schema_version": SCHEMA_VERSION, "framework": "jax", "op": args.file.stem, "operator": args.file.stem,
              "mode": args.mode, "device": args.device, "dtype": DTYPES[args.dtype], "profile": args.profile,
              "seed": args.seed, "with_backward": args.with_backward, "adapter_version": ADAPTER_VERSION,
              "jax_enable_x64": True, "matmul_precision": "highest", "accuracy_grade": None,
              "exec_eff": None, "metrics": {}, "transcendental_factor": args.transcendental_factor}
    try:
        args.policy_data = load_policy(args.policy)
        result["policy_version"] = args.policy_data["version"]
        result["policy_sha256"] = file_hash(args.policy)
        code = run(args, result)
    except Exception as exc:
        traceback.print_exc()
        result.update({"status": "error", "accuracy_grade": None, "exec_eff": None, "error": f"{type(exc).__name__}: {exc}"})
        code = 1
    output = args.output / ("meta.json" if code == 0 else "error.json") if args.mode == "golden" else args.output
    write_json(output, result)
    print(json.dumps({"op": result["op"], "mode": args.mode, "status": result["status"], "accuracy_grade": result["accuracy_grade"], "output": str(output)}, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
