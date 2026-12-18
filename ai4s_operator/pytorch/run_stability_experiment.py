#!/usr/bin/env python3
"""Persistent, resumable 100-operator CUDA Graph stability experiment (no accuracy stages)."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics as st
import subprocess
import sys
import threading
import time
import traceback

SRC = Path(__file__).resolve().parent
COMMIT = "4e8cb652a17909af5755a93afe811486bbf79092"
GROUPS = {"A": (1, 0.0), "B": (None, 0.0), "C": (1, 0.5), "D": (None, 0.5)}
CURRENT = {"job": "initializing"}


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def query(cmd, timeout=15):
    p = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
    return {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}


def telemetry(root, gpu, stop):
    fields = ["time", "job", "gpu_uuid", "gpu_util_pct", "memory_used_mib", "temp_c",
              "sm_clock_mhz", "memory_clock_mhz", "power_w", "cpu_busy_pct", "load1", "load5", "load15"]
    prev = None
    path = root / "gpu_cpu_telemetry.csv"
    with path.open("a", buffering=1) as f, (root / "process_telemetry.jsonl").open("a", buffering=1) as processes:
        writer = csv.DictWriter(f, fieldnames=fields)
        if f.tell() == 0:
            writer.writeheader()
        while not stop.is_set():
            try:
                values = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
                total, idle = sum(values), values[3] + values[4]
                busy = None if prev is None or total == prev[0] else 100 * (1 - (idle - prev[1]) / (total - prev[0]))
                prev = total, idle
                loads = Path("/proc/loadavg").read_text().split()[:3]
                q = query(["/usr/bin/nvidia-smi", "-i", gpu,
                           "--query-gpu=uuid,utilization.gpu,memory.used,temperature.gpu,clocks.sm,clocks.mem,power.draw",
                           "--format=csv,noheader,nounits"])
                if q["returncode"]:
                    raise RuntimeError(str(q))
                vals = next(csv.reader([q["stdout"]], skipinitialspace=True))
                writer.writerow(dict(zip(fields, [now(), CURRENT["job"], *vals, busy, *loads])))
                procs = query(["/usr/bin/nvidia-smi", "-i", gpu,
                               "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"])
                processes.write(json.dumps({"time": now(), "job": CURRENT["job"], **procs}) + "\n")
            except Exception as exc:
                processes.write(json.dumps({"time": now(), "telemetry_error": str(exc)}) + "\n")
            stop.wait(5)


def csv_file(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def cv(values):
    return st.stdev(values) / st.mean(values) * 100 if len(values) > 1 and st.mean(values) > 0 else None


def trimmed(values):
    s = sorted(values)
    n = int(len(s) * 0.05)
    return st.mean(s[n:len(s)-n] if n else s)


def compatibility(results):
    keys = ("case_id", "dtype", "with_backward", "timing_method", "timing_scope", "execution_mode",
            "graph_repeats", "warmup", "warmup_seconds", "iterations", "seed", "torch_version",
            "cuda_version", "sample_unit", "graph_buffer_layout")
    return [k for k in keys if len({json.dumps(r.get(k), sort_keys=True) for r in results}) != 1]


def analyze(root):
    selection = read(root / "stability_100_selection.json")["operators"]
    km = read(root / "k_map.json")
    rows, diagnostics, long_rows = [], [], []
    configs = {}
    for group in GROUPS:
        for op in selection:
            name = op["operator"]
            row = {"operator": name, "test_group": op["test_group"], "configuration": group,
                   "graph_repeats": 1 if group in ("A", "C") else km[name]["selected_k"]}
            results, failures = [], []
            for i in range(1, 6):
                p = root / "main" / f"round_{i:02d}" / group / name / "result.json"
                r = read(p) if p.exists() else {"status": "missing"}
                row[f"round_{i}_status"] = r.get("status")
                if r.get("status") != "success":
                    failures.append(f"round_{i}: {r.get('status')}: {r.get('error', '')}")
                    continue
                raw = r["samples"]["device_elapsed_us"]
                expected = {"graph_repeats": row["graph_repeats"], "warmup_seconds": GROUPS[group][1],
                            "warmup": 20, "iterations": 100, "dtype": "float32", "with_backward": True,
                            "execution_mode": "cuda_graph", "timing_method": "cuda_event"}
                if (r.get("case_id") != op["case_id"] or len(raw) != 100
                        or any(r.get(k) != v for k, v in expected.items())
                        or not all(math.isfinite(x) and x > 0 for x in raw)
                        or not math.isclose(st.mean(raw), r["metrics"]["mean_time_us"], rel_tol=1e-10)):
                    failures.append(f"round_{i}: case/sample/mean mismatch")
                row[f"round_{i}_mean_time_us"] = r["metrics"]["mean_time_us"]
                row[f"round_{i}_p95_time_us"] = r["metrics"]["p95_time_us"]
                results.append(r)
                long_rows.append({"operator": name, "test_group": op["test_group"], "configuration": group,
                                  "round": i, "case_id": r["case_id"], "graph_repeats": r["graph_repeats"],
                                  **r["metrics"], "warmup_actual_replays": r["warmup_actual_replays"],
                                  "warmup_device_seconds": r["warmup_device_seconds"],
                                  "warmup_wall_seconds": r["warmup_wall_seconds"], "result_file": str(p)})
            mismatch = compatibility(results) if results else []
            if failures or mismatch or len(results) != 5:
                row.update(classification="failed_or_incomparable", reason="; ".join(failures + mismatch))
            else:
                means = [r["metrics"]["mean_time_us"] for r in results]
                c = cv(means)
                median = st.median(means)
                row.update(classification="stable" if c <= 3 else "variable", mean_time_us=st.mean(means),
                           cross_round_std_us=st.stdev(means), cross_round_cv_pct=c,
                           max_deviation_pct=100 * max(abs(x-median) for x in means) / median,
                           case_id=results[0]["case_id"])
                for label, fn in [("arithmetic_mean", st.mean), ("median", st.median), ("trim_5pct_each_tail", trimmed)]:
                    values = [fn(r["samples"]["device_elapsed_us"]) for r in results]
                    diagnostics.append({"operator": name, "test_group": op["test_group"], "configuration": group,
                                        "statistic": label, **{f"round_{i+1}_us": v for i, v in enumerate(values)},
                                        "cross_round_cv_pct": cv(values)})
            rows.append(row)
        subset = [r for r in rows if r["configuration"] == group]
        configs[group] = {"all": dict(Counter(r["classification"] for r in subset))}
        for category in ("previously_variable", "stable_control"):
            configs[group][category] = dict(Counter(r["classification"] for r in subset if r["test_group"] == category))
        comparable = [r["cross_round_cv_pct"] for r in subset if "cross_round_cv_pct" in r]
        configs[group]["median_cross_round_cv_pct"] = st.median(comparable) if comparable else None
    csv_file(root / "mean_time_stability.csv", rows)
    csv_file(root / "round_metrics.csv", long_rows)
    csv_file(root / "statistics_comparison.csv", diagnostics)
    paired = []
    for op in selection:
        sub = {r["configuration"]: r for r in rows if r["operator"] == op["operator"]}
        item = {"operator": op["operator"], "test_group": op["test_group"], "selected_k": km[op["operator"]]["selected_k"]}
        for g in GROUPS:
            item[f"{g}_cv_pct"] = sub[g].get("cross_round_cv_pct")
            item[f"{g}_classification"] = sub[g]["classification"]
        for g1, g2 in [("A", "B"), ("A", "C"), ("C", "D"), ("A", "D")]:
            a, b = item[f"{g1}_cv_pct"], item[f"{g2}_cv_pct"]
            item[f"{g2}_minus_{g1}_cv_percentage_points"] = b-a if a is not None and b is not None else None
        paired.append(item)
    csv_file(root / "config_comparison.csv", paired)
    count_rows = []
    for op in [o for o in selection if o["test_group"] == "previously_variable"]:
        for group in ("A", "D"):
            results = []
            for i in range(1, 6):
                p = root / "sampling" / f"round_{i:02d}" / group / op["operator"] / "result.json"
                r = read(p) if p.exists() else {"status": "missing"}
                if r.get("status") == "success" and r.get("case_id") == op["case_id"]:
                    results.append(r)
            for n in (100, 500):
                row = {"operator": op["operator"], "configuration": group, "samples_used": n}
                if len(results) != 5 or compatibility(results) or any(len(r["samples"]["device_elapsed_us"]) != 500 for r in results):
                    row["classification"] = "failed_or_incomparable"
                else:
                    values = [st.mean(r["samples"]["device_elapsed_us"][:n]) for r in results]
                    row.update({f"round_{i+1}_mean_us": v for i, v in enumerate(values)})
                    row.update(cross_round_cv_pct=cv(values), classification="stable" if cv(values) <= 3 else "variable")
                count_rows.append(row)
    csv_file(root / "sampling_count_comparison.csv", count_rows)
    summary = {"generated_at": now(), "operators": 100, "rounds": 5, "cv_threshold_pct": 3,
               "criterion": "sample CV of five independent round mean_time_us; maximum deviation is descriptive only",
               "configurations": configs, "main_result_rows": len(rows), "round_metric_rows": len(long_rows)}
    save(root / "stability_summary.json", summary)
    lines = ["# 100 个算子性能稳定性实验", "", f"生成时间：{now()}。固定源码 {COMMIT}，2296/GPU7，FP32，前向＋反向。",
             "仅性能测试；复用已保存输入，不进行精度分级。CPU 共享，未绑定或独占 CPU，未停止其他用户任务。", "",
             "每组 100 个算子、5 轮、每轮 100 个样本。唯一稳定门槛为五轮均值的样本 CV ≤ 3%；最大偏离只作描述。", "",
             "| 配置 | 稳定 | 波动 | 失败或不可比 | 跨算子 CV 中位数 |", "|---|---:|---:|---:|---:|"]
    for g in GROUPS:
        c = configs[g]["all"]
        v = configs[g]["median_cross_round_cv_pct"]
        lines.append(f"| {g} | {c.get('stable',0)} | {c.get('variable',0)} | {c.get('failed_or_incomparable',0)} | {v:.3f}% |" if v is not None else f"| {g} | 0 | 0 | 100 | — |")
    lines += ["", "A：K=1/20次预热；B：自适应K/20次预热；C：K=1/至少0.5秒GPU预热；D：自适应K/至少0.5秒GPU预热。",
              "各配置的完整/失败、5个原波动算子及95个对照分组计数见 stability_summary.json。", "",
              "## 原来波动的 5 个算子", "", "| 算子 | K | A CV | B CV | C CV | D CV |", "|---|---:|---:|---:|---:|---:|"]
    for r in paired:
        if r["test_group"] == "previously_variable":
            vals = [f"{r[g+'_cv_pct']:.3f}%" if r[g+'_cv_pct'] is not None else "失败/不可比" for g in GROUPS]
            lines.append(f"| {r['operator']} | {r['selected_k']} | " + " | ".join(vals) + " |")
    lines += ["", "## 解读与限制", "",
              "- 对照 config_comparison.csv 的 CV 连续变化；不能仅凭通过数量确认原因。K=1 的长算子没有批量执行差异。",
              "- B 的20次预热重放包含更多算子执行，预热工作量不是恒定的；结合GPU时长相当的 D 对 C 分析。",
              "- K>1 使用独立输入/模型/梯度缓冲，扩大显存工作集并改变缓存行为。结果是组平均每次执行成本，不能等同于单次调用延迟分布。",
              "- GPU Event 记录整组执行区间，包含区间内等待，不是 profiler 的纯 kernel 活跃时间之和。数据恢复在计时外。",
              "- statistics_comparison.csv 对照原始均值、中位数、两端各截去5%的均值；没有删除原始样本或改变主判定口径。",
              "- sampling_count_comparison.csv 使用独立加采实验每轮500点的前100点和全部500点，两个口径有重叠且覆盖时长不同，不是独立试验。",
              "- 共享环境负载、GPU时钟/温度及其他进程见 gpu_cpu_telemetry.csv、process_telemetry.jsonl；相关性不能直接证明CPU调度造成波动。",
              "- 每配置5轮仅提供初步证据；2999旧三轮仅用于选集，不与本机新结果直接作因果对照。", "",
              "## 文件", "", "mean_time_stability.csv：400行跨轮主统计；round_metrics.csv：各轮指标与实际预热。",
              "config_comparison.csv：同一算子的四配置配对比较；statistics_comparison.csv：统计口径诊断。",
              "sampling_count_comparison.csv：采样数对照；main/sampling/pilot/preflight：原始JSON、日志、命令和退出状态。", "",
              "自动汇总仅给出数据和限制，最终原因分析应结合遥测、失败日志及实际差异核验后补充。"]
    (root / "stability_report.md").write_text("\n".join(lines) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpu", default="7")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.analyze_only:
        print(json.dumps(analyze(root), ensure_ascii=False))
        return
    lock = (root / ".experiment.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("experiment is already running; no duplicate started")
    old_state = read(root / "state.json") if (root / "state.json").exists() else {}
    if old_state.get("status") == "complete":
        print("already complete; no work repeated")
        return
    selection = read(root / "stability_100_selection.json")["operators"]
    assert len(selection) == len({o['operator'] for o in selection}) == 100
    started = old_state.get("started_at", now())
    done = 0
    source_paths = [SRC / p for p in ("benchmark_operator.py", "cuda_graph_runner.py", "accuracy_grading.py",
                                     "run_stability_experiment.py")]
    source_paths += [SRC.parent / "accuracy_policy.json"]
    source_paths += [SRC.parent / "operators" / (o["operator"] + ".py") for o in selection]
    source_hashes = {str(p.relative_to(SRC.parent)): sha(p) for p in source_paths}
    source_manifest = root / "source_hashes.json"
    if source_manifest.exists():
        assert read(source_manifest) == source_hashes, "source changed; use a new experiment directory"
    else:
        save(source_manifest, source_hashes)
    state = {"status": "preparing", "started_at": started, "pid": os.getpid(), "gpu": args.gpu,
             "baseline_commit": COMMIT, "completed_main": 0, "total_main": 2000}
    stop = threading.Event()
    monitor = None

    def set_state(stage, **extra):
        state.update(stage=stage, updated_at=now(), **extra)
        save(root / "state.json", state)

    def job(relative, op, k, seconds, iterations, warmup=20):
        nonlocal done
        directory = root / relative / op["operator"]
        directory.mkdir(parents=True, exist_ok=True)
        result_path = directory / "result.json"
        command = [sys.executable, "-u", str(SRC / "benchmark_operator.py"),
                   "--file", str(SRC.parent / "operators" / (op["operator"] + ".py")),
                   "--mode", "performance", "--device", "cuda", "--dtype", "fp32", "--with-backward",
                   "--golden", str(root / "reference" / op["operator"]), "--seed", "42",
                   "--warmup", str(warmup), "--iterations", str(iterations),
                   "--experimental-graph-options", "--graph-repeats", str(k),
                   "--warmup-seconds", str(seconds), "--execution-mode", "cuda_graph", "--graph-fallback", "error",
                   "--output", str(result_path)]
        command_file = directory / "command.json"
        if command_file.exists():
            assert read(command_file)["command"] == command, f"job configuration changed: {relative}"
        else:
            save(command_file, {"command": command, "case_id": op["case_id"], "gpu_uuid": state["gpu_uuid"]})
        CURRENT["job"] = str(relative) + "/" + op["operator"]
        set_state(str(relative), operator=op["operator"], graph_repeats=k, completed_main=done)
        done_path = directory / "done.json"
        if not done_path.exists():
            # Recover a finished child if the parent disconnected before writing done.json.
            recovered = False
            if result_path.exists():
                try:
                    old = read(result_path)
                    recovered = old.get("status") != "success" or (
                        old.get("case_id") == op["case_id"] and old.get("graph_repeats") == k
                        and old.get("warmup_seconds") == seconds and old.get("iterations") == iterations
                        and len(old.get("samples", {}).get("device_elapsed_us", [])) == iterations)
                except Exception:
                    pass
            if recovered:
                save(done_path, {"status": "recovered_existing_result", "at": now()})
            else:
                for p in source_paths[:4]:
                    assert sha(p) == source_hashes[str(p.relative_to(SRC.parent))], "runner modified during experiment"
                before = now()
                with (directory / "output.log").open("a", buffering=1) as log:
                    log.write(f"[{before}] {command!r}\n")
                    try:
                        p = subprocess.run(command, cwd=SRC, stdout=log, stderr=subprocess.STDOUT, timeout=600)
                        rc, error = p.returncode, None
                    except subprocess.TimeoutExpired:
                        rc, error = 124, "performance child exceeded 600 seconds"
                    if not result_path.exists():
                        save(result_path, {"status": "timeout" if rc == 124 else "error",
                                           "error": error or f"child exit {rc}; see output.log"})
                    log.write(f"[{now()}] exit {rc}\n")
                save(done_path, {"started_at": before, "ended_at": now(), "returncode": rc,
                                 "status": read(result_path).get("status")})
        r = read(result_path)
        if r.get("status") == "success":
            assert r["case_id"] == op["case_id"], "case ID differs from selected prior run"
        if str(relative).startswith("main/"):
            done += 1
            set_state(str(relative), completed_main=done)
        print(f"[{now()}] {CURRENT['job']} K={k} {r.get('status')} ({done}/2000)", flush=True)
        return r

    try:
        gpu_info = query(["/usr/bin/nvidia-smi", "-i", args.gpu,
                          "--query-gpu=uuid,name,memory.used,memory.total,utilization.gpu,driver_version", "--format=csv"])
        if gpu_info["returncode"]:
            raise RuntimeError(str(gpu_info))
        gpu_row = next(csv.DictReader(gpu_info["stdout"].splitlines(), skipinitialspace=True))
        gpu_uuid = gpu_row["uuid"]
        state["gpu_uuid"] = gpu_uuid
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        env_info = query([sys.executable, "-c", "import torch,json; assert torch.cuda.is_available(); print(json.dumps({'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads()}))"], timeout=60)
        if env_info["returncode"]:
            raise RuntimeError(str(env_info))
        if not (root / "environment.json").exists():
            save(root / "environment.json", {"captured_at": now(), "gpu": gpu_info, "torch": env_info,
                                            "uname": list(os.uname()), "cpu_count": os.cpu_count(),
                                            "cpu_affinity": sorted(os.sched_getaffinity(0)),
                                            "thread_environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                                            "cpu_exclusive": False, "accuracy_stages": False,
                                            "cv_threshold_pct": 3, "baseline_commit": COMMIT})
        if not old_state:
            apps = query(["/usr/bin/nvidia-smi", "-i", gpu_uuid, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
            if apps["returncode"] or apps["stdout"]:
                raise RuntimeError("GPU acquired by another task before launch; no task was stopped: " + str(apps))
        monitor = threading.Thread(target=telemetry, args=(root, gpu_uuid, stop), daemon=True)
        monitor.start()
        state["status"] = "running"
        set_state("pilot")
        variable = [o for o in selection if o["test_group"] == "previously_variable"]
        pilot = {}
        for op in variable:
            pilot[op["operator"]] = {}
            for k in (1, 10, 100):
                r = job(Path("pilot") / f"K_{k:03d}", op, k, 0.0, 100)
                pilot[op["operator"]][str(k)] = r.get("status")
        save(root / "pilot_summary.json", pilot)
        kmap = read(root / "k_map.json") if (root / "k_map.json").exists() else {}
        for op in selection:
            name = op["operator"]
            if name in kmap:
                continue
            desired = min(100, max(1, math.ceil(1000 / float(op["mean_us"]))))
            k, attempts = desired, []
            while True:
                r = job(Path("preflight") / f"K_{k:03d}", op, k, 0.0, 3, warmup=2)
                attempts.append({"k": k, "status": r.get("status"), "error": r.get("error")})
                if r.get("status") == "success" or k == 1:
                    break
                k = max(1, k // 10)
            kmap[name] = {"desired_k": desired, "selected_k": k, "attempts": attempts,
                          "multi_execution_supported": k > 1 and r.get("status") == "success"}
            save(root / "k_map.json", kmap)
        schedule_file = root / "main_schedule.json"
        if schedule_file.exists():
            schedule = read(schedule_file)
        else:
            schedule = []
            for rnd in range(1, 6):
                ops = selection.copy()
                random.Random(42000 + rnd).shuffle(ops)
                for i, op in enumerate(ops):
                    order = list(GROUPS)
                    offset = (rnd - 1 + i) % 4
                    order = order[offset:] + order[:offset]
                    schedule += [{"round": rnd, "group": g, "operator": op["operator"]} for g in order]
            save(schedule_file, schedule)
        lookup = {o["operator"]: o for o in selection}
        for item in schedule:
            op = lookup[item["operator"]]
            g = item["group"]
            k = GROUPS[g][0] or kmap[op["operator"]]["selected_k"]
            job(Path("main") / f"round_{item['round']:02d}" / g, op, k, GROUPS[g][1], 100)
        for rnd in range(1, 6):
            ops = variable.copy()
            random.Random(52000 + rnd).shuffle(ops)
            for i, op in enumerate(ops):
                order = ("A", "D") if (rnd+i) % 2 else ("D", "A")
                for g in order:
                    job(Path("sampling") / f"round_{rnd:02d}" / g, op,
                        1 if g == "A" else kmap[op["operator"]]["selected_k"], GROUPS[g][1], 500)
        set_state("analyzing")
        summary = analyze(root)
        state["status"] = "complete"
        set_state("complete", ended_at=now(), summary=summary["configurations"])
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    except BaseException as exc:
        state["status"] = "failed"
        set_state(state.get("stage", "initialization"), error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        stop.set()
        if monitor:
            monitor.join(timeout=25)


if __name__ == "__main__":
    main()
