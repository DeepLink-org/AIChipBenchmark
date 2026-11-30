#!/usr/bin/env python3
"""Collect validation/performance JSON into the standard JSON array and CSV."""

import argparse
import csv
import json
from pathlib import Path


def collect(paths):
    rows = {}
    for path in paths:
        source = json.loads(path.read_text())
        if not isinstance(source, dict) or source.get("mode") not in ("validate", "performance"):
            raise ValueError(f"{path}: expected a single validate/performance result")
        key = (source.get("framework", "pytorch"), source.get("profile"), source.get("policy_sha256"), source["op"], source["dtype"], source.get("device"), source.get("case_id"),
               source.get("with_backward"), source.get("policy_version"))
        # No case identity, or failed runs: retain separately rather than merging unverified cases.
        if not source.get("case_id") or source.get("status") != "success":
            key += (str(path.resolve()),)
        if key not in rows:
            rows[key] = {"framework": source.get("framework", "pytorch"), "profile": source.get("profile"),
                         "op": source["op"], "dtype": source["dtype"],
                         "device": source.get("device"), "case_id": source.get("case_id"),
                         "with_backward": source.get("with_backward"), "policy_version": source.get("policy_version"),
                         "metrics": {}, "accuracy_grade": None, "exec_eff": None, "runs": {}}
        row = rows[key]
        mode = source["mode"]
        if mode in row["runs"]:
            raise ValueError(f"duplicate {mode} result for {key}: supply one run per configuration")
        row["runs"][mode] = {"path": str(path), "status": source.get("status"),
                              "error": source.get("error"), "reason": source.get("reason")}
        row["metrics"].update(source.get("metrics", {}))
        if mode == "validate":
            row["accuracy_grade"] = source.get("accuracy_grade")
            row["passed"] = source.get("passed")
            row["accept_grade"] = source.get("accept_grade")
        else:
            row["exec_eff"] = source.get("exec_eff")
            row["timing_method"] = source.get("timing_method")
            row["timing_scope"] = source.get("timing_scope")
            row["compile_time_ms"] = source.get("compile_time_ms")
    return list(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = collect(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    if args.csv:
        fields = ["framework", "profile", "op", "dtype", "device", "with_backward", "accuracy_grade", "passed", "exec_eff",
                  "max_atol", "max_rtol", "mean_atol", "mean_rtol", "cosine_similarity", "kernel_time_us", "compile_time_ms", "timing_method", "timing_scope"]
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, **row["metrics"]})
    print(f"Collected {len(rows)} configurations into {args.output}")


if __name__ == "__main__":
    main()
