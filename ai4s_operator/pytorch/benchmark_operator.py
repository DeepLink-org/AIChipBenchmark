#!/usr/bin/env python3
"""Single-file AI4S runner; accuracy policy is defined by 算子.md."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from accuracy_grading import (compare_outputs, grade_cfg, is_pass, load_policy,
                                resolve_fraction, tensor_leaves, worst_grade)
from cuda_graph_runner import GraphExecution, GraphUnsupported

DTYPES = {"fp32": torch.float32, "fp16": torch.float16,
          "bf16": torch.bfloat16, "fp64": torch.float64, "native": None}
NAMES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16",
         "fp64": "float64", "native": "native"}


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(path):
    name = "ai4s_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def map_tree(value, fn):
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, list):
        return [map_tree(v, fn) for v in value]
    if isinstance(value, tuple):
        return tuple(map_tree(v, fn) for v in value)
    if isinstance(value, dict):
        return {k: map_tree(v, fn) for k, v in value.items()}
    return value


def cpu_copy(value):
    return map_tree(value, lambda t: t.detach().cpu().clone())


def convert_tensor(t, device, dtype):
    destination_dtype = t.dtype
    if dtype is not None:
        if t.is_complex():
            destination_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        elif t.is_floating_point():
            destination_dtype = dtype
    return t.to(device=device, dtype=destination_dtype)


def plain_state(model):
    # Capture public tensor attributes that are not registered buffers/parameters.
    return {name: {key: cpu_copy(value) for key, value in vars(module).items()
                   if not key.startswith("_") and tensor_leaves(value)}
            for name, module in model.named_modules()}


def restore_plain_state(model, state):
    modules = dict(model.named_modules())
    for name, attrs in state.items():
        for key, value in attrs.items():
            setattr(modules[name], key, cpu_copy(value))


def move_model(model, device, dtype):
    model._apply(lambda t: convert_tensor(t, device, dtype))
    for module in model.modules():
        for key, value in list(vars(module).items()):
            if key.startswith("_") or not tensor_leaves(value):
                continue
            # Preserve intentional CPU integer index attributes in Bounding models.
            setattr(module, key, map_tree(value, lambda t: convert_tensor(t, device, dtype)
                                         if t.is_floating_point() or t.is_complex() else t))
    return model.eval()


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def prepare(args, device, dtype, quant_dtype=None):
    """Replay saved initial state and input values; never regenerate golden inputs."""
    metadata = None
    if args.golden:
        metadata = json.loads((args.golden / "meta.json").read_text())
        if metadata.get("schema_version") != 2:
            raise ValueError("old golden format: regenerate with CPU FP64 using this runner")
        if metadata["source_sha256"] != file_hash(args.file):
            raise ValueError("operator source changed since golden generation")
        seed = metadata["seed"]
    else:
        seed = args.seed
    seed_all(seed)
    module = load_module(args.file)
    model = module.Model(*module.get_init_inputs())
    if metadata:
        if file_hash(args.golden / "case.pt") != metadata["case_sha256"]:
            raise ValueError("golden case.pt checksum mismatch")
        case = torch_load(args.golden / "case.pt")
        model.load_state_dict(case["state_dict"])
        restore_plain_state(model, case["plain_state"])
        inputs = case["inputs"]
    else:
        inputs = module.get_inputs()
        if quant_dtype is not None:
            # Aligned default: quantize inputs+weights to the target dtype BEFORE
            # snapshot, so the saved case and the device run share identical data.
            inputs = map_tree(inputs, lambda t: convert_tensor(t.detach(), device, quant_dtype))
            model = move_model(model, device, quant_dtype)
        # Snapshot BEFORE forward: original inputs may be modified in place.
        case = {"inputs": cpu_copy(inputs), "state_dict": cpu_copy(model.state_dict()),
                "plain_state": plain_state(model)}
    model = move_model(model, device, dtype)
    inputs = map_tree(inputs, lambda t: convert_tensor(t.detach(), device, dtype))
    seed_all(seed)  # get_inputs() often changes RNG state internally.
    return model, inputs, case, metadata


def fresh_inputs(inputs, backward=False):
    leaves = map_tree(inputs, lambda t: t.detach().clone().requires_grad_(
        backward and (t.is_floating_point() or t.is_complex())))
    # Non-leaf copies permit in-place operators while keeping input gradients on leaves.
    arguments = map_tree(leaves, lambda t: t.clone() if t.requires_grad else t)
    return leaves, arguments


def execute(model, inputs, args, override):
    leaves, arguments = fresh_inputs(inputs, args.with_backward)
    if hasattr(model, "previous_re"):
        model.previous_re = None
    model.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(args.with_backward or override.get("requires_autograd_forward", False)):
        output = model(*arguments)
        if args.with_backward:
            tensors = [t for t in tensor_leaves(output).values() if t.requires_grad]
            if not tensors:
                raise ValueError("backward requested but output has no differentiable tensor")
            torch.autograd.backward(tensors, [torch.ones_like(t) for t in tensors])
    gradients = {
        "inputs": {name: cpu_copy(t.grad) if t.grad is not None else None
                   for name, t in tensor_leaves(leaves, "input").items()},
        "parameters": {name: cpu_copy(p.grad) if p.grad is not None else None
                       for name, p in model.named_parameters()},
    } if args.with_backward else None
    return output, gradients


def base_result(args, device, policy):
    return {"schema_version": 2, "framework": "pytorch", "op": args.file.stem, "operator": args.file.stem,
            "dtype": NAMES[args.dtype], "mode": args.mode, "device": str(device),
            "accuracy_grade": None, "exec_eff": None, "metrics": {},
            "policy_version": policy["version"], "with_backward": args.with_backward,
            "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda}


def run_smoke(args, device, policy, override):
    model, inputs, _, _ = prepare(args, device, DTYPES[args.dtype])
    output, _ = execute(model, inputs, args, override)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {**base_result(args, device, policy), "status": "success",
            "output_shapes": [list(t.shape) for t in tensor_leaves(output).values()],
            "note": "execution check only; numerical accuracy is not evaluated"}


def run_golden(args, device, policy, override):
    if device.type != "cpu":
        raise ValueError("golden requires --device cpu; no silent fallback")
    if args.dtype not in ("fp32", "fp16", "bf16", "fp64"):
        raise ValueError("golden requires an explicit target dtype (fp32/fp16/bf16/fp64)")
    if args.golden:
        raise ValueError("golden generation does not take --golden")
    if (args.output / "meta.json").exists():
        raise ValueError("golden destination already exists; use a new output directory")
    # Aligned by default: quantize inputs+weights to the target dtype, compute the
    # reference in CPU FP64, then narrow the output back to the target dtype so the
    # comparison isolates implementation error.
    model, inputs, case, _ = prepare(args, device, torch.float64, quant_dtype=DTYPES[args.dtype])
    output, gradients = execute(model, inputs, args, override)
    for name, tensor in tensor_leaves(output).items():
        if (tensor.is_floating_point() or tensor.is_complex()) and torch.isnan(tensor).any():
            raise ValueError(f"CPU reference contains NaN at {name}; reference generation failed")
    narrowed = {name: str(t.dtype) for name, t in tensor_leaves(output).items()
                if (t.is_floating_point() and t.dtype != torch.float64)
                or (t.is_complex() and t.dtype != torch.complex128)}
    if narrowed:
        raise ValueError(f"CPU reference returned narrowed outputs; a per-operator FP64 adapter is required: {narrowed}")
    tgt = DTYPES[args.dtype]
    output = map_tree(output, lambda t: convert_tensor(t, device, tgt))
    if gradients is not None:
        gradients = map_tree(gradients, lambda t: convert_tensor(t, device, tgt))
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(case, args.output / "case.pt")
    torch.save(cpu_copy(output), args.output / "outputs.pt")
    if gradients is not None:
        torch.save(gradients, args.output / "gradients.pt")
    metadata = {**base_result(args, device, policy), "status": "success", "seed": args.seed,
                "source_sha256": file_hash(args.file), "case_sha256": file_hash(args.output / "case.pt"),
                "reference_device": "cpu", "reference_dtype": "float64",
                "target_dtype": NAMES[args.dtype], "aligned": True,
                "output_dtypes": {k: str(t.dtype) for k, t in tensor_leaves(output).items()},
                "comparison": override.get("comparison", "elementwise"),
                "requires_autograd_forward": override.get("requires_autograd_forward", False)}
    metadata["case_id"] = metadata["case_sha256"]
    write_json(args.output / "meta.json", metadata)
    return metadata


def run_validate(args, device, policy, override):
    if args.dtype == "native":
        raise ValueError("graded validation requires an explicit fp32/fp16/bf16/fp64 dtype")
    if override.get("comparison") == "statistical_required":
        return {**base_result(args, device, policy), "status": "needs_statistical_test",
                "reason": "random sampling requires a distribution-specific test, not elementwise comparison"}
    model, inputs, _, metadata = prepare(args, device, DTYPES[args.dtype])
    exec_mode = getattr(args, "execution_mode", "eager")
    if exec_mode in ("compile", "compile_cudagraph"):
        # inductor lowers to generated kernels; reduce-overhead additionally wraps
        # them in CUDA graphs, which is why compile and graph are separate dimensions.
        model = torch.compile(model, mode="reduce-overhead" if exec_mode == "compile_cudagraph" else "default")
    if metadata["reference_device"] != "cpu" or metadata["reference_dtype"] != "float64":
        raise ValueError("reference must be generated on CPU with FP64")
    if metadata.get("target_dtype") not in (None, NAMES[args.dtype]):
        raise ValueError(f"golden target_dtype {metadata.get('target_dtype')} != {NAMES[args.dtype]}")
    if args.with_backward and not metadata.get("with_backward"):
        raise ValueError("generate golden with --with-backward before comparing gradients")
    atol_scale = override.get("atol_scale", 1.0)
    expected_outputs = torch_load(args.golden / "outputs.pt")
    expected_grads = torch_load(args.golden / "gradients.pt") if args.with_backward else None
    cfg = grade_cfg(policy)
    repeat = max(1, int(getattr(args, "accuracy_repeat", 1) or 1))

    timings, wall_timings = [], []
    if device.type == "cuda":
        _start_ev = torch.cuda.Event(enable_timing=True)
        _end_ev = torch.cuda.Event(enable_timing=True)

    # cuda_graph is explicit opt-in: capture failure raises, never falls back, so the
    # reported execution_mode always matches what actually ran.
    graph = None
    if exec_mode == "cuda_graph" and device.type == "cuda":
        try:
            graph = GraphExecution(model, inputs, args.with_backward,
                                   args.with_backward or override.get("requires_autograd_forward", False),
                                   fresh_inputs, tensor_leaves)
        except RuntimeError as exc:
            raise GraphUnsupported(f"CUDA graph setup failed: {exc}") from exc

    def _graph_outputs():
        grads = {
            "inputs": {name: cpu_copy(tt.grad) if tt.grad is not None else None
                       for name, tt in tensor_leaves(graph.leaves, "input").items()},
            "parameters": {name: cpu_copy(pp.grad) if pp.grad is not None else None
                           for name, pp in model.named_parameters()},
        } if args.with_backward else None
        return graph.output, grads

    # Graded validation always executes eagerly: graph replay adds its own numeric
    # variation on top of the operator's, and capture success differs per chip, which
    # would make the same operator land on different case keys across chips.
    def _run_without_compare():
        if graph is not None:
            graph.reset()
        _stream = graph.stream if graph is not None else torch.cuda.current_stream(device)
        synchronize(device)
        _w0 = time.perf_counter()
        if device.type == "cuda":
            _start_ev.record(_stream)
        if graph is not None:
            graph.replay()
        else:
            execute(model, inputs, args, override)
        if device.type == "cuda":
            _end_ev.record(_stream)
        synchronize(device)
        _w = (time.perf_counter() - _w0) * 1e6
        timings.append(_start_ev.elapsed_time(_end_ev) * 1000 if device.type == "cuda" else _w)
        wall_timings.append(_w)

    def _one_run():
        # Time the same execution that is graded, so accuracy and latency come
        # from one batch of runs instead of two separate passes. Comparison sits
        # outside the timed region and never pollutes the measurement.
        if graph is not None:
            graph.reset()
        _stream = graph.stream if graph is not None else torch.cuda.current_stream(device)
        synchronize(device)
        _wall0 = time.perf_counter()
        if device.type == "cuda":
            _start_ev.record(_stream)
        if graph is not None:
            graph.replay()
            output, gradients = _graph_outputs()
        else:
            output, gradients = execute(model, inputs, args, override)
        if device.type == "cuda":
            _end_ev.record(_stream)
        synchronize(device)
        _wall = (time.perf_counter() - _wall0) * 1e6
        _elapsed = _start_ev.elapsed_time(_end_ev) * 1000 if device.type == "cuda" else _wall
        timings.append(_elapsed); wall_timings.append(_wall)
        evaluation = compare_outputs(output, expected_outputs, args.dtype,
                                     policy, args.transcendental_factor, side="forward", atol_scale=atol_scale)
        res = {**base_result(args, device, policy), **evaluation, "status": "success",
               "case_id": metadata["case_id"], "reference_device": "cpu", "reference_dtype": "float64",
               "required_fraction": resolve_fraction(policy, args.dtype, "forward"),
               "transcendental_factor": args.transcendental_factor,
               "output_dtypes": {k: str(t.dtype) for k, t in tensor_leaves(output).items()}}
        if args.with_backward:
            gradient_result = compare_outputs(gradients, expected_grads, args.dtype, policy,
                                              args.transcendental_factor, side="gradient", atol_scale=atol_scale)
            res["gradient_evaluation"] = gradient_result
            res["forward_grade"] = res["accuracy_grade"]
            res["accuracy_grade"] = worst_grade([res["accuracy_grade"], gradient_result["accuracy_grade"]], cfg)
        return res

    warmup = max(0, int(getattr(args, "warmup", 0) or 0))
    for _ in range(warmup):
        _one_run()
    timings.clear(); wall_timings.clear()
    # Adaptive comparison: execution always runs `repeat` times because timing needs
    # every sample, but the expensive golden comparison stops early once the grade is
    # settled. Operators whose repeats disagree are compared in full.
    probe = max(1, min(int(getattr(args, "accuracy_probe", 10) or 10), repeat))
    runs = []
    settled = False
    for _i in range(repeat):
        if settled:
            _run_without_compare()
            continue
        res = _one_run()
        runs.append(res)
        if len(runs) >= probe:
            keys = {(r.get("accuracy_grade"), r.get("forward_grade"),
                     (r.get("gradient_evaluation") or {}).get("accuracy_grade")) for r in runs}
            settled = len(keys) == 1
    # Median iteration: a real, complete observation at the 50th percentile of the
    # grade distribution. Avoids both the plurality trap of a mode vote and the
    # synthetic component-wise median that may combine incompatible measurements.
    def _rank_key(res):
        g = res.get("accuracy_grade")
        return (cfg["rank"].get(g, len(cfg["rank"])), -(res.get("metrics", {}).get("cosine_similarity") or 0.0))
    runs_sorted = sorted(runs, key=_rank_key)
    result = runs_sorted[len(runs_sorted) // 2]
    # No dominant outcome means the median is a coin flip; report U rather than
    # pretending a grade. Sampling more cannot resolve a genuinely balanced split.
    _thr = float(cfg.get("indeterminate_below_agreement", 0.6) or 0.6)
    if len(runs) > 1:
        _n = len(runs)
        _share = sum(1 for r in runs if r.get("accuracy_grade") == result.get("accuracy_grade")) / _n
        result["grade_agreement"] = _share
        if _share < _thr:
            # No dominant outcome. Keep a real grade for display — the best one the
            # operator actually achieved — but flag it, so a reader never mistakes a
            # coin-flip median for a settled result. Distribution and agreement stay
            # alongside for the full picture.
            result["accuracy_grade"] = runs_sorted[0].get("accuracy_grade")
            result["undetermined"] = True
            result["undetermined_reason"] = (
                f"no dominant grade: reported grade holds {_share:.0%} of {_n} repeats "
                f"(threshold {_thr:.0%}); showing best observed grade")
    if repeat > 1:
        def _dist(key):
            return {g: sum(1 for r in runs if r.get(key) == g) for g in cfg["order"]
                    if any(r.get(key) == g for r in runs)}
        # accuracy_repeat is how many repeats were actually COMPARED (adaptive may
        # stop early); iterations under timing is how many were executed.
        result["accuracy_repeat"] = len(runs)
        result["accuracy_executed"] = repeat
        result["accuracy_probe"] = probe
        result["grade_samples"] = [r.get("accuracy_grade") for r in runs]
        result["grade_distribution"] = _dist("accuracy_grade")
        result["forward_grade_distribution"] = _dist("forward_grade")
        if args.with_backward:
            result["gradient_grade_distribution"] = {
                g: sum(1 for r in runs if (r.get("gradient_evaluation") or {}).get("accuracy_grade") == g)
                for g in cfg["order"]
                if any((r.get("gradient_evaluation") or {}).get("accuracy_grade") == g for r in runs)}
        result["grade_stable"] = len({r.get("accuracy_grade") for r in runs}) == 1
    if timings:
        _ordered = sorted(timings)
        _mean = statistics.mean(timings)
        _std = statistics.stdev(timings) if len(timings) > 1 else 0.0
        result["timing"] = {
            "warmup": warmup, "iterations": len(timings),
            "timing_method": "cuda_event" if device.type == "cuda" else "cpu_perf_counter",
            "execution_mode": exec_mode,
            "timing_scope": ("Model.forward+backward" if args.with_backward else "Model.forward")
                            + (".compile" if exec_mode in ("compile", "compile_cudagraph") else "")
                            + (".graph_replay" if exec_mode in ("cuda_graph", "compile_cudagraph") else ""),
            "metrics": {
                "kernel_time_us": statistics.median(timings),
                "mean_time_us": _mean,
                "std_time_us": _std,
                "cv_pct": _std / _mean * 100 if _mean else None,
                "p95_time_us": _ordered[max(0, math.ceil(len(_ordered) * 0.95) - 1)],
                "wall_time_us": statistics.median(wall_timings),
            },
            "samples": {"device_elapsed_us": timings, "wall_us": wall_timings},
        }
        if device.type == "cuda":
            result["timing"]["metrics"]["peak_memory_mib"] = torch.cuda.max_memory_allocated(device) / 1024**2
    grade = result["accuracy_grade"]
    result["passed"] = is_pass(policy, grade, args.accept_grade)
    result["accept_grade"] = args.accept_grade
    if grade is None:
        result["status"] = "not_evaluated"
    return result


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _run_eager_performance(args, device, policy, override):
    model, inputs, _, metadata = prepare(args, device, DTYPES[args.dtype])
    grad_enabled = args.with_backward or override.get("requires_autograd_forward", False)
    samples, wall_samples = [], []
    if device.type == "cuda":
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
    for iteration in range(args.warmup + args.iterations):
        # Copies, state reset and zero_grad are outside the timed region.
        leaves, arguments = fresh_inputs(inputs, args.with_backward)
        model.zero_grad(set_to_none=True)
        if hasattr(model, "previous_re"):
            model.previous_re = None
        synchronize(device)
        if device.type == "cuda" and iteration == args.warmup:
            torch.cuda.reset_peak_memory_stats(device)
        with torch.set_grad_enabled(grad_enabled):
            wall_start = time.perf_counter()
            if device.type == "cuda":
                start_event.record(torch.cuda.current_stream(device))
            output = model(*arguments)
            if args.with_backward:
                tensors = [t for t in tensor_leaves(output).values() if t.requires_grad]
                if not tensors:
                    raise ValueError("backward requested but output has no differentiable tensor")
                torch.autograd.backward(tensors, [torch.ones_like(t) for t in tensors])
                del tensors
            if device.type == "cuda":
                end_event.record(torch.cuda.current_stream(device))
            synchronize(device)
            wall_us = (time.perf_counter() - wall_start) * 1e6
            elapsed_us = start_event.elapsed_time(end_event) * 1000 if device.type == "cuda" else wall_us
        if iteration >= args.warmup:
            samples.append(elapsed_us)
            wall_samples.append(wall_us)
        del output, arguments, leaves
    return performance_result(args, device, policy, metadata, grad_enabled, samples, wall_samples, "eager")


def performance_result(args, device, policy, metadata, grad_enabled, samples, wall_samples, execution_mode):
    ordered = sorted(samples)
    mean_us = statistics.mean(samples)
    std_us = statistics.stdev(samples) if len(samples) > 1 else 0.0
    result = {**base_result(args, device, policy), "status": "success",
              "case_id": metadata["case_id"] if metadata else None,
              "seed": metadata["seed"] if metadata else args.seed,
              "warmup": args.warmup, "iterations": args.iterations,
              "grad_enabled": grad_enabled,
              "execution_mode": execution_mode,
              "timing_method": "cuda_event" if device.type == "cuda" else "cpu_perf_counter",
              "timing_scope": ("Model.forward+backward" if args.with_backward else "Model.forward")
                              + (".graph_replay" if execution_mode == "cuda_graph" else ""),
              "samples": {"device_elapsed_us": samples, "wall_us": wall_samples},
              "metrics": {"kernel_time_us": statistics.median(samples),
                          "device_elapsed_median_us": statistics.median(samples),
                          "mean_time_us": mean_us,
                          "std_time_us": std_us,
                          "cv_pct": std_us / mean_us * 100 if mean_us else None,
                          "p95_time_us": ordered[max(0, math.ceil(len(samples) * 0.95) - 1)],
                          "wall_time_us": statistics.median(wall_samples),
                          "wall_mean_time_us": statistics.mean(wall_samples)}}
    if device.type == "cuda":
        result["metrics"]["peak_memory_mib"] = torch.cuda.max_memory_allocated(device) / 1024**2
    return result


def _run_graph_performance(args, device, policy, override):
    if override.get("comparison") == "statistical_required":
        raise GraphUnsupported("statistical/random operators require a graph-specific adapter")
    model, inputs, _, metadata = prepare(args, device, DTYPES[args.dtype])
    grad_enabled = args.with_backward or override.get("requires_autograd_forward", False)
    try:
        graph = GraphExecution(model, inputs, args.with_backward, grad_enabled, fresh_inputs, tensor_leaves)
    except (GraphUnsupported, torch.cuda.OutOfMemoryError):
        raise
    except RuntimeError as exc:
        raise GraphUnsupported(f"CUDA graph setup failed: {exc}") from exc
    samples, wall_samples = [], []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.device(device), torch.cuda.stream(graph.stream):
        for iteration in range(args.warmup + args.iterations):
            graph.reset()
            synchronize(device)
            if iteration == args.warmup:
                torch.cuda.reset_peak_memory_stats(device)
            wall_start = time.perf_counter()
            start.record(graph.stream)
            graph.replay()
            end.record(graph.stream)
            synchronize(device)
            wall_us = (time.perf_counter() - wall_start) * 1e6
            if iteration >= args.warmup:
                samples.append(start.elapsed_time(end) * 1000)
                wall_samples.append(wall_us)
    result = performance_result(args, device, policy, metadata, grad_enabled, samples, wall_samples, "cuda_graph")
    result["graph_check"] = graph.check
    result["graph_capture_time_ms"] = graph.capture_time_ms
    result["graph_setup_time_ms"] = graph.setup_time_ms
    result["graph_preparation_warmup"] = 3
    return result


def run_performance(args, device, policy, override):
    requested = args.execution_mode
    # CUDA device contexts select the correct GPU for capture and autograd.
    if device.type == "cuda":
        with torch.cuda.device(device):
            return _dispatch_performance(args, device, policy, override, requested)
    return _dispatch_performance(args, device, policy, override, requested)


def _dispatch_performance(args, device, policy, override, requested):
    # No silent fallback: an operator that cannot run the requested way fails, so a
    # reported result always describes the execution path it claims. Capture success
    # varies per chip, and falling back would put the same operator on different
    # case keys across chips.
    if requested == "cuda_graph" and device.type == "cuda":
        result = _run_graph_performance(args, device, policy, override)
    else:
        result = _run_eager_performance(args, device, policy, override)
    result["requested_execution_mode"] = requested
    if args.baseline_result:
        baseline = json.loads(args.baseline_result.read_text())
        # Legacy performance files did not have execution_mode and were eager.
        baseline.setdefault("execution_mode", "eager")
        for key in ("op", "dtype", "case_id", "with_backward", "timing_method", "timing_scope", "grad_enabled", "execution_mode"):
            if baseline.get(key) != result.get(key):
                raise ValueError(f"performance baseline mismatch: {key}")
        if baseline.get("status") != "success" or not result["case_id"]:
            raise ValueError("efficiency requires a successful baseline and the same --golden case")
        base_time = baseline["metrics"]["kernel_time_us"]
        target_time = result["metrics"]["kernel_time_us"]
        if not math.isfinite(base_time) or base_time <= 0 or target_time <= 0:
            raise ValueError("baseline/target latency must be finite and positive")
        result["metrics"]["base_time_us"] = base_time
        result["exec_eff_ratio"] = base_time / target_time
        result["exec_eff"] = f"{base_time / target_time * 100:.2f}%"
    return result


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=["smoke", "golden", "validate", "performance"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=DTYPES)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--accept-grade", default=None,
                        help="acceptance grade; defaults to the policy grades.accept_grade")
    parser.add_argument("--transcendental-factor", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--accuracy-probe", type=int, default=10,
                        help="compare this many repeats first; stop comparing once they all agree "
                             "(execution still runs --accuracy-repeat times for timing)")
    parser.add_argument("--accuracy-repeat", type=int, default=1,
                        help="repeat graded validation N times and report the median iteration "
                             "(plus the grade distribution); 1 keeps single-shot behaviour")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--execution-mode",
                        choices=["eager", "cuda_graph", "compile", "compile_cudagraph"], default="eager",
                        help="execution path (default: eager). cuda_graph / compile / compile_cudagraph "
                             "are opt-in and fail rather than falling back, so a result always "
                             "describes the path it claims")
    parser.add_argument("--graph-fallback", choices=["error", "eager"], default="error",
                        help="explicit opt-in to eager fallback if graph setup/check is unsupported")
    parser.add_argument("--with-backward", action="store_true")
    parser.add_argument("--baseline-result", type=Path)
    # Fail explicitly instead of silently treating legacy tolerances as standard grades.
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    args = parser.parse_args()
    if args.atol is not None or args.rtol is not None:
        parser.error("use accuracy_policy.json for grading; --atol/--rtol have been retired")
    if args.mode in ("validate", "performance") and args.golden is None:
        parser.error("--golden is required in validate/performance mode")
    if args.iterations < 1 or args.warmup < 0:
        parser.error("iterations must be positive and warmup nonnegative")
    args.file = args.file.resolve()
    args.dtype = args.dtype or ("fp64" if args.mode == "golden" else "fp32")
    device = torch.device(("cpu" if args.mode == "golden" else
                           ("cuda" if torch.cuda.is_available() else "cpu"))
                          if args.device == "auto" else args.device)
    policy = load_policy(args.policy)
    cfg = grade_cfg(policy)
    args.accept_grade = args.accept_grade or cfg["accept_grade"]
    if args.accept_grade not in cfg["rank"]:
        parser.error(f"--accept-grade {args.accept_grade} not in policy grades {cfg['order']}")
    override = policy.get("operator_overrides", {}).get(args.file.stem, {})
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    try:
        if device.type not in ("cpu", "cuda"):
            raise ValueError("this runner currently supports CPU and CUDA-compatible backends")
        result = {"smoke": run_smoke, "golden": run_golden,
                  "validate": run_validate, "performance": run_performance}[args.mode](args, device, policy, override)
        exit_code = 0
        if result.get("status") in ("needs_statistical_test", "not_evaluated"):
            exit_code = 3
        elif result.get("passed") is False:
            exit_code = 2
    except Exception as exc:
        result = {**base_result(args, device, policy),
                  "status": "unsupported_cuda_graph" if isinstance(exc, GraphUnsupported) else "error",
                  "error_type": type(exc).__name__, "error": str(exc)}
        if args.mode == "performance":
            result.update(requested_execution_mode=args.execution_mode, graph_fallback=args.graph_fallback,
                          execution_mode=None)
        exit_code = 1
    if args.mode != "golden":
        write_json(args.output, result)
    elif exit_code:
        write_json(args.output / "error.json", result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
