"""CUDA Graph repeat selection and immutable, configuration-checked reuse plans."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import tempfile


def parse_repeats(value):
    if value == "auto":
        return value
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("graph repeats must be auto or a positive integer") from exc
    if number < 1 or str(number) != str(value):
        raise argparse.ArgumentTypeError("graph repeats must be auto or a positive integer")
    return number


def choose_repeats(samples_us, target_us, max_repeats, peak_bytes, free_bytes, budget_mib):
    if not samples_us or any(not math.isfinite(x) or x <= 0 for x in samples_us):
        raise ValueError("calibration requires positive finite Event samples")
    if not math.isfinite(target_us) or target_us <= 0 or max_repeats < 1 or budget_mib <= 0:
        raise ValueError("invalid graph calibration limits")
    median = statistics.median(samples_us)
    desired = min(max_repeats, max(1, math.ceil(target_us / median)))
    # This is a conservative estimate, not an allocation guarantee. Never mask
    # OOM or a preparation-check failure by silently switching execution mode.
    budget_bytes = int(min(budget_mib * 1024**2, max(0, free_bytes) * 0.5))
    memory_cap = 1 + budget_bytes // max(1, peak_bytes)
    selected = min(desired, memory_cap)
    return {"graph_repeats": selected, "desired_repeats": desired,
            "calibration_median_us": median, "calibration_samples_us": samples_us,
            "single_graph_peak_bytes": peak_bytes, "free_bytes_at_calibration": free_bytes,
            "additional_memory_budget_bytes": budget_bytes,
            "estimated_additional_bytes": (selected - 1) * peak_bytes,
            "memory_capped": selected < desired}


def load_plan(path, expected):
    path = Path(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if data.get("schema_version") != 1 or data.get("configuration") != expected:
        raise ValueError("graph plan configuration mismatch; choose a new plan file")
    k = data.get("decision", {}).get("graph_repeats")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= expected["max_repeats"]:
        raise ValueError("invalid graph repeat count in plan")
    return data["decision"]


def save_plan(path, configuration, decision):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    value = {"schema_version": 1, "configuration": configuration, "decision": decision}
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".", delete=False) as f:
        temporary = Path(f.name)
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    try:
        # Publish a complete file without replacing an existing decision. A
        # shared plan must not change K between rounds or concurrent writers.
        try:
            os.link(temporary, path)
        except FileExistsError:
            existing = load_plan(path, configuration)
            if existing["graph_repeats"] != decision["graph_repeats"]:
                raise ValueError("another process selected a different K; rerun using its existing plan")
    finally:
        temporary.unlink(missing_ok=True)
