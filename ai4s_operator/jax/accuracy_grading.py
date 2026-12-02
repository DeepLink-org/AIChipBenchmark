"""NumPy numerical grading using the shared 算子.md policy; no Torch dependency."""
import json
import math
from fractions import Fraction
from pathlib import Path

GRADE_ORDER = {"S": 0, "A": 1, "B": 2, "C": 3, "F": 4}


def load_policy(path=None):
    return json.loads(Path(path or Path(__file__).resolve().parent.parent / "accuracy_policy.json").read_text())


def select_grade(passed_counts, total, required_fraction=0.999, fatal=False):
    if fatal:
        return "F"
    if not total:
        return None
    f = Fraction(str(required_fraction))
    return next((g for g in ("S", "A", "B") if passed_counts[g] * f.denominator >= total * f.numerator), "C")


def worst_grade(grades):
    return max((g for g in grades if g is not None), key=GRADE_ORDER.get, default=None)


def effective_thresholds(policy, dtype, transcendental_factor=1):
    if transcendental_factor not in (1, 2, 3):
        raise ValueError("transcendental_factor must be 1, 2, or 3")
    # Threshold entries may be {atol, rtol, fraction} dicts (shared policy) or
    # legacy [atol, rtol] pairs; JAX uses the global required_fraction gate.
    def pair(raw):
        return [raw["atol"], raw["rtol"]] if isinstance(raw, dict) else list(raw)
    return {g: [v * (1 if g == "S" else transcendental_factor) for v in pair(raw)]
            for g, raw in policy["thresholds"][dtype].items()}


def tensor_leaves(value, path="output"):
    import numpy as np
    if isinstance(value, (np.ndarray, np.generic)):
        return {path: np.asarray(value)}
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            result.update(tensor_leaves(item, f"{path}[{key!r}]"))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            result.update(tensor_leaves(item, f"{path}[{index}]"))
    return result


def _number(value):
    value = float(value)
    return value if math.isfinite(value) else None


def compare_tensor(actual, reference, dtype, policy, factor=1):
    import numpy as np
    x, y = np.asarray(actual), np.asarray(reference)
    if x.shape != y.shape:
        raise ValueError(f"output shape mismatch: {x.shape} vs {y.shape}")
    total = y.size
    base = {"numel": total, "finite_numel": 0, "shape": list(y.shape),
            "metrics": dict.fromkeys(("max_atol", "max_rtol", "mean_atol", "mean_rtol", "cosine_similarity"))}
    if not total:
        return {**base, "accuracy_grade": None, "reason": "empty_tensor"}
    if y.dtype.kind not in "fc" and y.dtype.name != "bfloat16":
        if x.dtype != y.dtype:
            raise ValueError("integer/bool output dtype mismatch")
        matched = int(np.count_nonzero(x == y))
        return {**base, "accuracy_grade": "S" if matched == total else "C", "comparison": "exact",
                "matched_fraction": matched / total, "mismatch_count": total - matched}
    if (x.dtype.kind not in "fc" and x.dtype.name != "bfloat16") or ((x.dtype.kind == "c") != (y.dtype.kind == "c")):
        raise ValueError("floating/complex output type mismatch")
    x, y = x.reshape(-1), y.reshape(-1)
    cast = np.complex128 if y.dtype.kind == "c" else np.float64
    thresholds = effective_thresholds(policy, dtype, factor)
    tiny = {"fp16": 2.0**-14, "bf16": 2.0**-126, "fp32": 2.0**-126, "fp64": 2.0**-1022}[dtype]
    eps = policy["relative_error_epsilon"][dtype]
    counts = {g: 0 for g in thresholds}
    nfinite = unexpected = nftz = 0
    max_abs = max_rel = sum_abs = sum_rel = xscale = yscale = 0.0
    chunk_size = 1_000_000
    # Compare in chunks to keep additional memory bounded for million-edge graphs.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        for start in range(0, total, chunk_size):
            a, b = x[start:start+chunk_size].astype(cast), y[start:start+chunk_size].astype(cast)
            if np.isnan(b).any():
                raise ValueError("CPU reference contains NaN")
            finite = np.isfinite(b)
            unexpected += int(np.count_nonzero((finite & ~np.isfinite(a)) | (~finite & (a != b))))
            nfinite += int(np.count_nonzero(finite))
            if not finite.any():
                continue
            a, b = a[finite], b[finite]
            diff, magnitude = np.abs(a-b), np.abs(b)
            relative = diff / np.maximum(magnitude, eps)
            max_abs = max(max_abs, float(diff.max()))
            max_rel = max(max_rel, float(relative.max()))
            sum_abs += float(diff.sum())
            sum_rel += float(relative.sum())
            xscale = max(xscale, float(np.abs(a).max()))
            yscale = max(yscale, float(magnitude.max()))
            ftz = (a == 0) & (magnitude > 0) & (magnitude < tiny) & (diff < policy["ftz_absolute_error_limit"])
            nftz += int(np.count_nonzero(ftz))
            for g, (atol, rtol) in thresholds.items():
                matched = diff <= atol + rtol * magnitude
                if g != "S":
                    matched |= ftz
                counts[g] += int(np.count_nonzero(matched))
        if unexpected:
            return {**base, "accuracy_grade": "F", "finite_numel": nfinite,
                    "unexpected_nonfinite_count": unexpected, "reason": "unexpected_NaN_or_Inf_or_infinite_mask_mismatch"}
        if not nfinite:
            return {**base, "accuracy_grade": None, "reason": "only_matching_infinite_sentinels"}
        cosine = None
        if xscale and yscale:
            dot = normx = normy = 0.0
            for start in range(0, total, chunk_size):
                a, b = x[start:start+chunk_size].astype(cast), y[start:start+chunk_size].astype(cast)
                finite = np.isfinite(b)
                u, v = a[finite]/xscale, b[finite]/yscale
                dot += float(np.vdot(u, v).real)
                normx += float(np.vdot(u, u).real)
                normy += float(np.vdot(v, v).real)
            cosine = _number(np.clip(dot / (math.sqrt(normx)*math.sqrt(normy)), -1, 1))
    grade = select_grade(counts, nfinite, policy["required_fraction"])
    collapsed = xscale == 0 and yscale != 0 and grade == "C"
    return {**base, "finite_numel": nfinite, "accuracy_grade": "F" if collapsed else grade,
            "metrics": {"max_atol": _number(max_abs), "max_rtol": _number(max_rel),
                        "mean_atol": _number(sum_abs/nfinite), "mean_rtol": _number(sum_rel/nfinite),
                        "cosine_similarity": cosine},
            "reason": "unexpected_all_zero_collapse" if collapsed else "graded", "thresholds": thresholds,
            "pass_fractions": {g: n/nfinite for g, n in counts.items()}, "ftz_count": nftz,
            "matching_infinite_count": total-nfinite, "relative_error_epsilon": eps}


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
        metrics[name] = sum(row["metrics"][name] * (row["finite_numel"]/count) for row in usable) if count else None
    cosines = [row["metrics"]["cosine_similarity"] for row in numeric if row["metrics"]["cosine_similarity"] is not None]
    metrics["cosine_similarity"] = min(cosines) if cosines else None
    return {"accuracy_grade": worst_grade(row["accuracy_grade"] for row in rows), "metrics": metrics, "outputs": rows}
