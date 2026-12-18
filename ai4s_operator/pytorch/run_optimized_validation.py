#!/usr/bin/env python3
"""Five-round paired validation of explicit auto-K mode against K=1; no accuracy stages."""
from __future__ import annotations

from collections import Counter
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import random
import statistics as st
import subprocess
import sys
import threading
import traceback

import run_stability_experiment as shared

SRC = Path(__file__).resolve().parent


def analyze(root):
    selection = shared.read(root / "stability_100_selection.json")["operators"]
    rows, comparison = [], []
    summaries = {}
    manifest = shared.read(root / "preflight_manifest.json")
    for label in ("baseline", "auto"):
        for op in selection:
            name = op["operator"]
            item = {"operator": name, "test_group": op["test_group"], "configuration": label}
            ds, bad = [], []
            expected_k = 1 if label == "baseline" else manifest[name].get("graph_repeats")
            for i in range(1, 6):
                path = root / "validation" / f"round_{i:02d}" / label / name / "result.json"
                d = shared.read(path) if path.exists() else {"status": "missing"}
                item[f"round_{i}_status"] = d.get("status")
                if d.get("status") != "success":
                    bad.append(f"round {i}: {d.get('status')}: {d.get('error','')}")
                    continue
                samples = d.get("samples", {}).get("device_elapsed_us", [])
                checks = {"case_id": op["case_id"], "dtype": "float32", "with_backward": True,
                          "graph_repeats": expected_k, "warmup": 20, "warmup_seconds": 0.0,
                          "iterations": 100, "execution_mode": "cuda_graph", "timing_method": "cuda_event"}
                if any(d.get(k) != v for k, v in checks.items()) or len(samples) != 100 or not all(math.isfinite(v) and v > 0 for v in samples):
                    bad.append(f"round {i}: configuration/sample mismatch")
                elif not math.isclose(st.mean(samples), d["metrics"]["mean_time_us"], rel_tol=1e-10):
                    bad.append(f"round {i}: raw arithmetic mean mismatch")
                if label == "auto" and not d.get("graph_calibration", {}).get("plan_reused"):
                    bad.append(f"round {i}: auto plan not reused")
                ds.append(d)
                item[f"round_{i}_mean_time_us"] = d["metrics"]["mean_time_us"]
                item[f"round_{i}_peak_memory_mib"] = d["metrics"]["peak_memory_mib"]
            mismatch = shared.compatibility(ds) if ds else []
            if bad or mismatch or len(ds) != 5:
                item.update(classification="failed_or_incomparable", reason="; ".join(bad+mismatch))
            else:
                means = [d["metrics"]["mean_time_us"] for d in ds]
                v = shared.cv(means)
                item.update(classification="stable" if v <= 3 else "variable", graph_repeats=expected_k,
                            mean_time_us=st.mean(means), cross_round_std_us=st.stdev(means),
                            cross_round_cv_pct=v, sample_unit=ds[0]["sample_unit"], case_id=op["case_id"])
            rows.append(item)
        subset = [r for r in rows if r["configuration"] == label]
        summaries[label] = {"all": dict(Counter(r["classification"] for r in subset))}
        for category in ("previously_variable", "stable_control"):
            summaries[label][category] = dict(Counter(r["classification"] for r in subset if r["test_group"] == category))
        values = [r["cross_round_cv_pct"] for r in subset if "cross_round_cv_pct" in r]
        summaries[label]["median_cross_round_cv_pct"] = st.median(values) if values else None
    for op in selection:
        pair = {r["configuration"]: r for r in rows if r["operator"] == op["operator"]}
        a, b = pair["baseline"], pair["auto"]
        item = {"operator": op["operator"], "test_group": op["test_group"],
                "auto_k": b.get("graph_repeats"), "baseline_classification": a["classification"],
                "auto_classification": b["classification"], "baseline_cv_pct": a.get("cross_round_cv_pct"),
                "auto_cv_pct": b.get("cross_round_cv_pct"), "baseline_mean_us": a.get("mean_time_us"),
                "auto_group_average_us": b.get("mean_time_us")}
        if "cross_round_cv_pct" in a and "cross_round_cv_pct" in b:
            item["cv_difference_percentage_points"] = b["cross_round_cv_pct"]-a["cross_round_cv_pct"]
            item["regressed_past_3pct"] = a["classification"] == "stable" and b["classification"] == "variable"
        comparison.append(item)
    shared.csv_file(root / "validation_stability.csv", rows)
    shared.csv_file(root / "validation_comparison.csv", comparison)
    summary = {"generated_at": shared.now(), "operators": 100, "rounds": 5, "samples_per_round": 100,
               "criterion": "sample CV of round mean_time_us <= 3%; maximum deviation not a gate",
               "configurations": summaries, "paired_improved_cv_count": sum(r.get("cv_difference_percentage_points", 0) < 0 for r in comparison),
               "regressed_past_3pct_count": sum(r.get("regressed_past_3pct", False) for r in comparison)}
    shared.save(root / "validation_summary.json", summary)
    lines = ["# 自动 K 本地优化复测", "", f"生成时间：{shared.now()}。同一GPU，FP32，前向＋反向；每组100算子×5轮×100个样本。",
             "baseline：K=1；auto：根据本机单次重放校准K，受上限及额外显存预算限制，所有轮次复用同一计划。两组均预热20次、不强制时长预热。",
             "各轮交错配置顺序，不独占CPU；原始均值为唯一主口径，样本CV≤3%为本次约定门槛。", "",
             "| 配置 | 稳定 | 波动 | 失败/不可比 | CV中位数 |", "|---|---:|---:|---:|---:|"]
    for label, d in summaries.items():
        c = d["all"]; v = d["median_cross_round_cv_pct"]
        lines.append(f"| {label} | {c.get('stable',0)} | {c.get('variable',0)} | {c.get('failed_or_incomparable',0)} | {v:.4f}% |" if v is not None else f"| {label} | 0 | 0 | 100 | — |")
    lines += ["", "| 原波动算子 | 自动K | baseline CV | auto CV |", "|---|---:|---:|---:|"]
    for r in comparison:
        if r["test_group"] == "previously_variable":
            a = f"{r['baseline_cv_pct']:.4f}%" if r["baseline_cv_pct"] is not None else "失败/不可比"
            b = f"{r['auto_cv_pct']:.4f}%" if r["auto_cv_pct"] is not None else "失败/不可比"
            lines.append(f"| {r['operator']} | {r['auto_k']} | {a} | {b} |")
    lines += ["", "详见 validation_stability.csv、validation_comparison.csv、preflight_manifest.json、plans及validation目录。",
              "K>1是组平均每次执行成本，内存工作集与单次重放不同；不能将均值降低全部当作算法或GPU计算加速。",
              "本复测验证测量方案的稳定性，不证明旧机器所有波动都由CPU争用导致；负载证据见gpu_cpu_telemetry.csv和process_telemetry.jsonl。",
              "准备检查失败、缺失和不一致结果单列，不通过删除样本、放宽正确性检查或回退Eager来提高通过率。"]
    (root / "validation_report.md").write_text("\n".join(lines)+"\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--gpu", default="7")
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    if args.analyze_only:
        print(json.dumps(analyze(root), ensure_ascii=False)); return
    lock = (root / ".validation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    old = shared.read(root / "state.json") if (root / "state.json").exists() else {}
    if old.get("status") == "complete":
        print("already complete; no jobs repeated"); return
    ops = shared.read(root / "stability_100_selection.json")["operators"]
    assert len(ops) == len({o['operator'] for o in ops}) == 100
    files = [SRC / n for n in ("run_optimized_validation.py", "run_stability_experiment.py", "benchmark_operator.py",
                               "cuda_graph_runner.py", "graph_configuration.py", "accuracy_grading.py")]
    files += [SRC.parent / "accuracy_policy.json"]
    files += [SRC.parent / "operators" / (o["operator"]+".py") for o in ops]
    hashes = {str(f.relative_to(SRC.parent)): shared.sha(f) for f in files}
    if (root / "optimized_source_hashes.json").exists():
        assert shared.read(root / "optimized_source_hashes.json") == hashes, "source changed; use a new validation directory"
    else:
        shared.save(root / "optimized_source_hashes.json", hashes)
    state = {"status": "running", "pid": os.getpid(), "started_at": old.get("started_at", shared.now()),
             "completed_main": 0, "total_main": 1000, "gpu": args.gpu}
    done = 0
    stop = threading.Event()
    monitor = None

    def update(stage, **extra):
        state.update(stage=stage, updated_at=shared.now(), **extra)
        shared.save(root / "state.json", state)

    def job(relative, op, label, iterations):
        nonlocal done
        directory = root / relative / op["operator"]
        directory.mkdir(parents=True, exist_ok=True)
        result = directory / "result.json"
        command = [sys.executable, "-u", str(SRC / "benchmark_operator.py"), "--file",
                   str(SRC.parent / "operators" / (op["operator"]+".py")), "--mode", "performance",
                   "--device", "cuda", "--dtype", "fp32", "--with-backward", "--golden",
                   str(root / "reference" / op["operator"]), "--warmup", "20", "--iterations", str(iterations),
                   "--warmup-seconds", "0", "--execution-mode", "cuda_graph", "--graph-fallback", "error",
                   "--experimental-graph-options",
                   "--graph-repeats", "auto" if label == "auto" else "1", "--output", str(result)]
        if label == "auto":
            command += ["--graph-plan", str(root / "plans" / (op["operator"]+".json"))]
        if (directory / "command.json").exists():
            assert shared.read(directory / "command.json")["command"] == command
        else:
            shared.save(directory / "command.json", {"command": command, "case_id": op["case_id"], "gpu_uuid": state["gpu_uuid"]})
        shared.CURRENT["job"] = str(relative)+"/"+op["operator"]
        update(str(relative), operator=op["operator"], completed_main=done)
        if not (directory / "done.json").exists():
            if not result.exists():
                for f in files[:6]:
                    assert shared.sha(f) == hashes[str(f.relative_to(SRC.parent))], "runner changed while running"
                before = shared.now()
                with (directory / "output.log").open("a", buffering=1) as log:
                    log.write(f"[{before}] {command!r}\n")
                    try:
                        child = subprocess.run(command, cwd=SRC, stdout=log, stderr=subprocess.STDOUT, timeout=600)
                        rc = child.returncode
                    except subprocess.TimeoutExpired:
                        rc = 124
                    if not result.exists():
                        shared.save(result, {"status": "timeout" if rc == 124 else "error", "error": f"child exit {rc}; see output.log"})
                    log.write(f"[{shared.now()}] exit {rc}\n")
                shared.save(directory / "done.json", {"started_at": before, "ended_at": shared.now(), "returncode": rc,
                                                       "status": shared.read(result).get("status")})
            else:
                shared.save(directory / "done.json", {"status": shared.read(result).get("status"), "recovered": True})
        data = shared.read(result)
        if data.get("status") == "success":
            assert data["case_id"] == op["case_id"]
        if str(relative).startswith("validation/"):
            done += 1
            update(str(relative), completed_main=done)
        print(f"[{shared.now()}] {shared.CURRENT['job']} {data.get('status')} ({done}/1000)", flush=True)
        return data

    try:
        q = shared.query(["/usr/bin/nvidia-smi", "-i", args.gpu, "--query-gpu=uuid", "--format=csv,noheader"])
        if q["returncode"]:
            raise RuntimeError(str(q))
        state["gpu_uuid"] = q["stdout"]
        os.environ["CUDA_VISIBLE_DEVICES"] = q["stdout"]
        if not old:
            apps = shared.query(["/usr/bin/nvidia-smi", "-i", q["stdout"], "--query-compute-apps=pid", "--format=csv,noheader"])
            if apps["returncode"] or apps["stdout"]:
                raise RuntimeError("GPU occupied before validation; no other tasks stopped: "+str(apps))
            shared.save(root / "environment.json", {"captured_at": shared.now(), "gpu_uuid": q["stdout"],
                                                    "cpu_affinity": sorted(os.sched_getaffinity(0)),
                                                    "cpu_exclusive": False, "accuracy_stages": False,
                                                    "torch": shared.query([sys.executable, "-c", "import torch; print(torch.__version__,torch.version.cuda,torch.get_num_threads()); assert torch.cuda.is_available()"], timeout=60)})
        monitor = threading.Thread(target=shared.telemetry, args=(root, state["gpu_uuid"], stop), daemon=True)
        monitor.start()
        manifest = shared.read(root / "preflight_manifest.json") if (root / "preflight_manifest.json").exists() else {}
        for op in ops:
            name = op["operator"]
            if name in manifest:
                continue
            result = job(Path("auto_preflight"), op, "auto", 3)
            plan = root / "plans" / (name+".json")
            manifest[name] = {"status": result.get("status"), "error": result.get("error"),
                              "graph_repeats": result.get("graph_repeats"), "plan_sha256": shared.sha(plan) if plan.exists() else None}
            shared.save(root / "preflight_manifest.json", manifest)
        schedule = []
        for rnd in range(1, 6):
            order = ops.copy();random.Random(92000+rnd).shuffle(order)
            for i, op in enumerate(order):
                labels = ("baseline", "auto") if (i+rnd) % 2 else ("auto", "baseline")
                schedule += [{"round": rnd, "operator": op["operator"], "configuration": label} for label in labels]
        shared.save(root / "validation_schedule.json", schedule)
        lookup = {o["operator"]: o for o in ops}
        for item in schedule:
            op = lookup[item["operator"]]; label = item["configuration"]
            relative = Path("validation") / f"round_{item['round']:02d}" / label
            if label == "auto" and manifest[op["operator"]]["status"] != "success":
                folder = root / relative / op["operator"]
                if not (folder / "result.json").exists():
                    shared.save(folder / "result.json", {"status": "skipped_auto_preflight", "error": manifest[op["operator"]].get("error")})
                    shared.save(folder / "done.json", {"status": "skipped_auto_preflight"})
                done += 1;update(str(relative), completed_main=done);continue
            if label == "auto":
                assert shared.sha(root / "plans" / (op["operator"]+".json")) == manifest[op["operator"]]["plan_sha256"], "auto plan changed between rounds"
            job(relative, op, label, 100)
        update("analyzing")
        summary = analyze(root)
        state["status"] = "complete"
        update("complete", ended_at=shared.now(), summary=summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    except BaseException as exc:
        state["status"] = "failed"
        update(state.get("stage", "preparing"), error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        stop.set()
        if monitor:
            monitor.join(timeout=25)


if __name__ == "__main__":
    main()
