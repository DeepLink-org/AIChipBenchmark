"""Accuracy grades from 算子.md. Torch is imported only for tensor evaluation."""

import json
import math
from fractions import Fraction
from pathlib import Path

GRADE_ORDER = {"S": 0, "A": 1, "B": 2, "C": 3, "F": 4}


def load_policy(path=None):
    path = Path(path) if path else Path(__file__).resolve().parent.parent / "accuracy_policy.json"
    return json.loads(path.read_text())


def select_grade(passed_counts, total, required_fraction=0.999, fatal=False):
    """Use exact integer comparisons at the 999/1000 boundary."""
    if fatal:
        return "F"
    if total == 0:
        return None
    fraction = Fraction(str(required_fraction))
    for grade in ("S", "A", "B"):
        if passed_counts[grade] * fraction.denominator >= total * fraction.numerator:
            return grade
    return "C"


def worst_grade(grades):
    grades = [g for g in grades if g is not None]
    return max(grades, key=GRADE_ORDER.get) if grades else None


def effective_thresholds(policy, dtype, transcendental_factor=1):
    if transcendental_factor not in (1, 2, 3):
        raise ValueError("transcendental_factor must be 1, 2, or 3")
    return {grade: [v * (1 if grade == "S" else transcendental_factor) for v in pair]
            for grade, pair in policy["thresholds"][dtype].items()}


def tensor_leaves(value, path="output"):
    import torch
    if isinstance(value, torch.Tensor):
        return {path: value}
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            result.update(tensor_leaves(item, f"{path}[{key!r}]"))
        return result
    if isinstance(value, (list, tuple)):
        result = {}
        for index, item in enumerate(value):
            result.update(tensor_leaves(item, f"{path}[{index}]"))
        return result
    return {}


def _finite_number(value):
    value = float(value)
    return value if math.isfinite(value) else None


def compare_tensor(actual, reference, dtype, policy, factor=1):
    import torch
    if actual.shape != reference.shape:
        raise ValueError(f"output shape mismatch: {actual.shape} vs {reference.shape}")
    x, y = actual.detach().cpu(), reference.detach().cpu()
    total = y.numel()
    empty = {"max_atol": None, "max_rtol": None, "mean_atol": None,
             "mean_rtol": None, "cosine_similarity": None}
    base = {"numel": total, "finite_numel": 0, "shape": list(y.shape), "metrics": empty}
    if not total:
        return {**base, "accuracy_grade": None, "reason": "empty_tensor"}
    if not (y.is_floating_point() or y.is_complex()):
        # Integer labels/indices must match exactly; avoid FP32/FP64 rounding of int64.
        if x.dtype != y.dtype:
            raise ValueError(f"integer/bool output dtype mismatch: {x.dtype} vs {y.dtype}")
        matched = int((x == y).sum())
        return {**base, "accuracy_grade": "S" if matched == total else "C",
                "comparison": "exact", "matched_fraction": matched / total,
                "mismatch_count": total - matched}
    if not (x.is_floating_point() or x.is_complex()) or x.is_complex() != y.is_complex():
        raise ValueError("floating/complex output type mismatch")
    # Keep high-precision reference values. Never narrow FP64 to FP32 for comparison.
    comparison_dtype = torch.complex128 if y.is_complex() else torch.float64
    x, y = x.to(comparison_dtype).reshape(-1), y.to(comparison_dtype).reshape(-1)
    if torch.isnan(y).any():
        raise ValueError("CPU reference contains NaN; reference is invalid for numerical grading")
    finite = torch.isfinite(y)
    unexpected = (finite & ~torch.isfinite(x)) | (~finite & (x != y))
    unexpected_count = int(unexpected.sum())
    nfinite = int(finite.sum())
    if unexpected_count:
        return {**base, "accuracy_grade": "F", "finite_numel": nfinite,
                "unexpected_nonfinite_count": unexpected_count,
                "reason": "unexpected_NaN_or_Inf_or_infinite_mask_mismatch"}
    if nfinite == 0:
        return {**base, "accuracy_grade": None, "reason": "only_matching_infinite_sentinels"}
    xf, yf = x[finite], y[finite]
    diff = (xf - yf).abs()
    eps = policy["relative_error_epsilon"][dtype]
    relative = diff / yf.abs().clamp_min(eps)
    # Scaling before norm avoids overflowing the cosine calculation on large values.
    xs, ys = xf.abs().max(), yf.abs().max()
    if xs == 0 or ys == 0:
        cosine = None  # Undefined for a zero vector; do not invent perfect similarity.
    else:
        u, v = xf / xs, yf / ys
        cosine = _finite_number(((u.conj() * v).sum().real /
                                  (torch.linalg.vector_norm(u) * torch.linalg.vector_norm(v))).clamp(-1, 1))
    metrics = {"max_atol": _finite_number(diff.max()), "max_rtol": _finite_number(relative.max()),
               "mean_atol": _finite_number(diff.mean()), "mean_rtol": _finite_number(relative.mean()),
               "cosine_similarity": cosine}
    thresholds = effective_thresholds(policy, dtype, factor)
    target_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                    "fp32": torch.float32, "fp64": torch.float64}[dtype]
    ftz = ((xf == 0) & (yf.abs() > 0) & (yf.abs() < torch.finfo(target_dtype).tiny)
           & (diff < policy["ftz_absolute_error_limit"]))
    counts = {}
    for grade, (atol, rtol) in thresholds.items():
        matched = diff <= atol + rtol * yf.abs()
        if grade != "S":
            matched |= ftz
        counts[grade] = int(matched.sum())
    grade = select_grade(counts, nfinite, policy["required_fraction"])
    # Legitimate zero outputs and tiny FTZ results must not be labelled F.
    collapsed = bool((xf == 0).all() and (yf != 0).any() and grade == "C")
    return {**base, "metrics": metrics, "finite_numel": nfinite,
            "accuracy_grade": "F" if collapsed else grade,
            "reason": "unexpected_all_zero_collapse" if collapsed else "graded",
            "thresholds": thresholds,
            "pass_fractions": {g: count / nfinite for g, count in counts.items()},
            "ftz_count": int(ftz.sum()), "matching_infinite_count": total - nfinite,
            "relative_error_epsilon": eps}


def compare_outputs(actual, reference, dtype, policy, factor=1):
    a, r = tensor_leaves(actual), tensor_leaves(reference)
    if set(a) != set(r):
        raise ValueError("output tensor structure/paths differ from the reference")
    rows = [{"path": key, **compare_tensor(a[key], ref, dtype, policy, factor)} for key, ref in r.items()]
    numeric = [row for row in rows if row["finite_numel"] and row["metrics"]["mean_atol"] is not None]
    metrics = {}
    for name in ("max_atol", "max_rtol"):
        values = [row["metrics"][name] for row in numeric if row["metrics"][name] is not None]
        metrics[name] = max(values) if values else None
    for name in ("mean_atol", "mean_rtol"):
        usable = [row for row in numeric if row["metrics"][name] is not None]
        count = sum(row["finite_numel"] for row in usable)
        metrics[name] = sum(row["metrics"][name] * (row["finite_numel"] / count)
                            for row in usable) if count else None
    cosines = [row["metrics"]["cosine_similarity"] for row in numeric
               if row["metrics"]["cosine_similarity"] is not None]
    metrics["cosine_similarity"] = min(cosines) if cosines else None
    return {"accuracy_grade": worst_grade(row["accuracy_grade"] for row in rows),
            "metrics": metrics, "outputs": rows}
