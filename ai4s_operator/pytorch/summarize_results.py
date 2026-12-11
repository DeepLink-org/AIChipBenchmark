#!/usr/bin/env python3
"""Collect validation/performance JSON into the standard JSON array and CSV."""

import argparse
import csv
import json
from pathlib import Path


def collect(paths):
    sources = [(path, json.loads(path.read_text())) for path in paths]
    for path, source in sources:
        if not isinstance(source, dict) or source.get("mode") not in ("validate", "performance"):
            raise ValueError(f"{path}: expected a single validate/performance result")
    def configuration(source):
        return tuple(source.get(k) for k in ("framework", "profile", "policy_sha256", "op", "dtype",
                                             "device", "case_id", "with_backward", "policy_version"))
    validations = {}
    for path, source in sources:
        if source["mode"] == "validate" and source.get("case_id") and source.get("status") == "success":
            key = configuration(source)
            if key in validations:
                raise ValueError(f"duplicate validate result for {key}")
            validations[key] = (path, source)
    # Attach the shared Eager accuracy record to each performance mode. Never
    # merge/overwrite Eager and Graph timings in a single report row.
    expanded, attached = [], set()
    for path, source in sources:
        if source["mode"] == "performance":
            config = configuration(source)
            mode_key = (source.get("execution_mode", "eager"), source.get("requested_execution_mode", "eager"),
                        source.get("timing_method"), source.get("timing_scope"),
                        source.get("graph_repeats", 1), source.get("warmup_seconds", 0.0),
                        source.get("sample_unit", "single_execution"), source.get("warmup"), source.get("iterations"))
            expanded.append((path, source, mode_key))
            if source.get("case_id") and source.get("status") == "success" and config in validations:
                vpath, validation = validations[config]
                expanded.append((vpath, validation, mode_key))
                attached.add(config)
    for path, source in sources:
        if source["mode"] == "validate" and (configuration(source) not in attached or source.get("status") != "success"):
            expanded.append((path, source, (None, None, None, None)))
    rows = {}
    for path, source, mode_key in expanded:
        key = (source.get("framework", "pytorch"), source.get("profile"), source.get("policy_sha256"), source["op"], source["dtype"], source.get("device"), source.get("case_id"),
               source.get("with_backward"), source.get("policy_version"), mode_key)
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
        row[mode + "_status"] = source.get("status")
        row[mode + "_error"] = source.get("error")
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
            row["execution_mode"] = source.get("execution_mode", "eager")
            row["requested_execution_mode"] = source.get("requested_execution_mode", "eager")
            row["fallback_reason"] = source.get("fallback_reason")
            row["graph_capture_time_ms"] = source.get("graph_capture_time_ms")
            row["graph_check_status"] = source.get("graph_check", {}).get("status")
            for field in ("graph_repeats", "requested_graph_repeats", "fixed_graph_case_id", "sample_unit", "graph_buffer_layout",
                          "warmup", "warmup_seconds", "warmup_actual_replays", "warmup_actual_executions",
                          "warmup_device_seconds", "warmup_wall_seconds", "iterations"):
                row[field] = source.get(field)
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
                  "max_atol", "max_rtol", "mean_atol", "mean_rtol", "cosine_similarity", "kernel_time_us",
                  "mean_time_us", "device_elapsed_median_us", "p95_time_us", "std_time_us", "cv_pct",
                  "wall_time_us", "wall_mean_time_us", "peak_memory_mib", "compile_time_ms",
                  "execution_mode", "requested_execution_mode", "fallback_reason", "graph_capture_time_ms",
                  "graph_check_status", "validate_status", "performance_status", "performance_error",
                  "graph_repeats", "requested_graph_repeats", "fixed_graph_case_id", "sample_unit", "graph_buffer_layout",
                  "warmup", "warmup_seconds", "warmup_actual_replays", "warmup_actual_executions",
                  "warmup_device_seconds", "warmup_wall_seconds", "iterations",
                  "timing_method", "timing_scope"]
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, **row["metrics"]})
    print(f"Collected {len(rows)} configurations into {args.output}")


if __name__ == "__main__":
    main()
