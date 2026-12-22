"""Config-driven accuracy grading.

Each grade is a config entry carrying its own (atol, rtol, fraction) triple per
dtype. Adding a grade = adding an entry to grades.order / grades.tolerance_grades
and a thresholds[dtype][grade] = {"atol": .., "rtol": .., "fraction": ..} block.
This expresses both a multi-grade S/A/B/C/F ladder and a single-tolerance
pass/fail standard (fraction 1.0) without code changes.

Threshold entries may also be the legacy [atol, rtol] pair, in which case the
fraction falls back to required_fraction_by_side / _by_dtype / required_fraction.
Torch is imported only for tensor evaluation.
"""

import json
import math
from fractions import Fraction
from pathlib import Path

# Backward-compatible default multi-grade ladder (S/A/B/C/F).
GRADE_ORDER = {"S": 0, "A": 1, "B": 2, "C": 3, "F": 4}
DEFAULT_GRADES = {
    "order": ["S", "A", "B", "C", "F"],
    "tolerance_grades": ["S", "A", "B"],
    "fail_grade": "C",
    "fatal_grade": "F",
    "accept_grade": "B",
    "integer_match_grade": "S",
    "integer_mismatch_grade": "C",
    # Below this share of repeats agreeing, the result is flagged undetermined
    # while retaining the median grade and its corresponding observation.
    "indeterminate_below_agreement": 0.6,
}


def load_policy(path=None):
    path = Path(path) if path else Path(__file__).resolve().parent.parent / "accuracy_policy.json"
    return json.loads(path.read_text())


def grade_cfg(policy):
    """Merge policy grade definitions over defaults and attach a rank map."""
    g = {**DEFAULT_GRADES, **(policy.get("grades") or {})}
    g["rank"] = {name: i for i, name in enumerate(g["order"])}
    return g


def is_pass(policy, grade, accept_grade=None):
    """Whether grade meets the acceptance threshold (best-first order)."""
    cfg = grade_cfg(policy)
    accept = accept_grade or cfg["accept_grade"]
    if grade is None:
        return False
    return cfg["rank"].get(grade, len(cfg["order"])) <= cfg["rank"].get(accept, -1)


def resolve_fraction(policy, dtype, side=None):
    """Fallback pass-fraction gate: by_side > by_dtype > global required_fraction."""
    if side:
        by_side = policy.get("required_fraction_by_side") or {}
        if side in by_side:
            return by_side[side]
    by_dtype = policy.get("required_fraction_by_dtype") or {}
    if dtype in by_dtype:
        return by_dtype[dtype]
    return policy.get("required_fraction", 0.999)


def grade_threshold(policy, dtype, grade, factor, cfg, side=None):
    """Return (atol, rtol, fraction) for one grade, applying transcendental relax."""
    raw = policy["thresholds"][dtype][grade]
    if isinstance(raw, dict):
        atol, rtol = raw["atol"], raw["rtol"]
        fraction = raw.get("fraction")
    else:  # legacy [atol, rtol]
        atol, rtol = raw
        fraction = None
    if fraction is None:
        fraction = resolve_fraction(policy, dtype, side)
    relax = policy.get("transcendental_relax_grades")
    relax = set(relax) if relax is not None else set(cfg["tolerance_grades"][1:])
    if grade in relax and factor in (2, 3):
        atol, rtol = atol * factor, rtol * factor
    return atol, rtol, fraction


def select_grade(passed_counts, total, grade_fractions, fatal, cfg):
    """Best tolerance grade whose own fraction gate is met; exact integer boundary."""
    if fatal:
        return cfg["fatal_grade"]
    if total == 0:
        return None
    for grade in cfg["tolerance_grades"]:
        frac = Fraction(str(grade_fractions.get(grade, 0.999)))
        if passed_counts.get(grade, 0) * frac.denominator >= total * frac.numerator:
            return grade
    return cfg["fail_grade"]


def worst_grade(grades, cfg):
    grades = [g for g in grades if g in cfg["rank"]]
    return max(grades, key=cfg["rank"].get) if grades else None


def grade_window_settled(grades, window, cfg):
    """Check whether the most recent window has one valid combined grade."""
    if len(grades) < window:
        return False
    recent_grade = grades[-1]
    return recent_grade in cfg["rank"] and all(g == recent_grade for g in grades[-window:])


def select_validation_result(runs, window, cfg):
    """Select a real observation from the stable window or the full history."""
    grades = [r.get("accuracy_grade") for r in runs]
    settled = grade_window_settled(grades, window, cfg)
    candidates = runs[-window:] if settled else runs

    def rank_key(res):
        grade = res.get("accuracy_grade")
        return (cfg["rank"].get(grade, len(cfg["rank"])),
                -(res.get("metrics", {}).get("cosine_similarity") or 0.0))

    ordered = sorted(candidates, key=rank_key)
    # Copy the selected observation so fallback display fields cannot change history.
    result = dict(ordered[len(ordered) // 2])
    if len(runs) > 1:
        agreement = grades.count(result.get("accuracy_grade")) / len(runs)
        result["grade_agreement"] = agreement
        threshold = float(cfg.get("indeterminate_below_agreement", 0.6) or 0.6)
        if not settled and agreement < threshold:
            result["undetermined"] = True
            result["undetermined_reason"] = (
                f"no dominant grade: median grade holds {agreement:.0%} of {len(runs)} repeats "
                f"(threshold {threshold:.0%}); retaining median grade")
    return result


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


def compare_tensor(actual, reference, dtype, policy, factor=1,
                   required_fraction=None, side=None, atol_scale=1.0):
    import torch
    cfg = grade_cfg(policy)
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
        return {**base,
                "accuracy_grade": cfg["integer_match_grade"] if matched == total else cfg["integer_mismatch_grade"],
                "comparison": "exact", "matched_fraction": matched / total,
                "mismatch_count": total - matched}
    if not (x.is_floating_point() or x.is_complex()) or x.is_complex() != y.is_complex():
        raise ValueError("floating/complex output type mismatch")
    # Compare in FP64/complex128. With aligned golden the reference is already
    # narrowed to the target dtype, so both operands share the target grid.
    comparison_dtype = torch.complex128 if y.is_complex() else torch.float64
    x, y = x.to(comparison_dtype).reshape(-1), y.to(comparison_dtype).reshape(-1)
    if torch.isnan(y).any():
        raise ValueError("CPU reference contains NaN; reference is invalid for numerical grading")
    finite = torch.isfinite(y)
    unexpected = (finite & ~torch.isfinite(x)) | (~finite & (x != y))
    unexpected_count = int(unexpected.sum())
    nfinite = int(finite.sum())
    if unexpected_count:
        return {**base, "accuracy_grade": cfg["fatal_grade"], "finite_numel": nfinite,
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
    target_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                    "fp32": torch.float32, "fp64": torch.float64}[dtype]
    ftz_limit = policy.get("ftz_absolute_error_limit", 1e-7)
    ftz = ((xf == 0) & (yf.abs() > 0) & (yf.abs() < torch.finfo(target_dtype).tiny)
           & (diff < ftz_limit)) if ftz_limit else None
    ftz_grades = set(policy.get("ftz_apply_grades") or cfg["tolerance_grades"][1:])
    # Each grade carries its own (atol, rtol, fraction); atol_scale is the
    # reduction-adjustment coefficient (per-op override).
    thresholds, grade_fractions, counts = {}, {}, {}
    for grade in cfg["tolerance_grades"]:
        atol, rtol, fraction = grade_threshold(policy, dtype, grade, factor, cfg, side)
        if required_fraction is not None:
            fraction = required_fraction
        atol *= atol_scale
        thresholds[grade] = [atol, rtol]
        grade_fractions[grade] = fraction
        matched = diff <= atol + rtol * yf.abs()
        if ftz is not None and grade in ftz_grades:
            matched |= ftz
        counts[grade] = int(matched.sum())
    grade = select_grade(counts, nfinite, grade_fractions, False, cfg)
    # Legitimate zero outputs and tiny FTZ results must not be labelled fatal.
    collapsed = bool((xf == 0).all() and (yf != 0).any() and grade == cfg["fail_grade"])
    return {**base, "metrics": metrics, "finite_numel": nfinite,
            "accuracy_grade": cfg["fatal_grade"] if collapsed else grade,
            "reason": "unexpected_all_zero_collapse" if collapsed else "graded",
            "thresholds": thresholds,
            "grade_fractions": grade_fractions,
            "pass_fractions": {g: count / nfinite for g, count in counts.items()},
            "ftz_count": int(ftz.sum()) if ftz is not None else 0,
            "matching_infinite_count": total - nfinite,
            "relative_error_epsilon": eps}


def compare_outputs(actual, reference, dtype, policy, factor=1,
                    required_fraction=None, side=None, atol_scale=1.0):
    cfg = grade_cfg(policy)
    a, r = tensor_leaves(actual), tensor_leaves(reference)
    if set(a) != set(r):
        raise ValueError("output tensor structure/paths differ from the reference")
    rows = [{"path": key, **compare_tensor(a[key], ref, dtype, policy, factor,
                                         required_fraction, side, atol_scale)}
            for key, ref in r.items()]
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
    return {"accuracy_grade": worst_grade((row["accuracy_grade"] for row in rows), cfg),
            "metrics": metrics, "outputs": rows}
