#!/usr/bin/env bash
# Run disjoint operator shards concurrently on multiple GPUs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPERATOR_DIR="${1:-${SCRIPT_DIR}/../operators}"
OUTPUT_DIR="${2:-${SCRIPT_DIR}/results/batch_8gpu}"
DTYPE="${3:-fp32}"
ACCEPT_GRADE="${4:-B}"
DEVICES="${5:-0,1,2,3,4,5,6,7}"
WITH_BACKWARD="${WITH_BACKWARD:-1}"
SKIP_ACCURACY_GATE="${SKIP_ACCURACY_GATE:-0}"
SKIP_GOLDEN="${SKIP_GOLDEN:-0}"
GOLDEN_DIR="${GOLDEN_DIR:-}"
EXECUTION_MODE="${EXECUTION_MODE:-eager}"
ACCURACY_REPEAT="${ACCURACY_REPEAT:-1}"
ACCURACY_PROBE="${ACCURACY_PROBE:-10}"
WARMUP="${WARMUP:-20}"
GRAPH_FALLBACK="${GRAPH_FALLBACK:-error}"

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    cat <<'USAGE'
Usage: run_multi_gpu_batch.sh [OPERATOR_DIR] [OUTPUT_DIR] [DTYPE] [ACCEPT_GRADE] [GPU_IDS]
Defaults: ../operators results/batch_8gpu fp32 B 0,1,2,3,4,5,6,7
Set WITH_BACKWARD=0 to test only forward execution.
Set SKIP_ACCURACY_GATE=1 to record accuracy but measure performance regardless of grade.
Set SKIP_GOLDEN=1 and GOLDEN_DIR=/path/to/forward_backward/golden to reuse existing CPU FP64 golden files.
Set EXECUTION_MODE=eager to disable graph performance; GRAPH_FALLBACK=eager explicitly permits fallback.
USAGE
    exit 0
fi

case "${DTYPE}" in fp32|fp16|bf16|fp64) ;; *) echo "dtype must be fp32, fp16, bf16 or fp64" >&2; exit 2 ;; esac
case "${ACCEPT_GRADE}" in S|A|B) ;; *) echo "accept grade must be S, A or B" >&2; exit 2 ;; esac
case "${EXECUTION_MODE}" in eager|cuda_graph|compile|compile_cudagraph) ;; *) echo "invalid EXECUTION_MODE: ${EXECUTION_MODE}" >&2; exit 2 ;; esac
case "${GRAPH_FALLBACK}" in error|eager) ;; *) echo "invalid GRAPH_FALLBACK" >&2; exit 2 ;; esac
case "${WITH_BACKWARD}:${SKIP_ACCURACY_GATE}:${SKIP_GOLDEN}" in
    0:0:0|0:0:1|0:1:0|0:1:1|1:0:0|1:0:1|1:1:0|1:1:1) ;;
    *) echo "WITH_BACKWARD, SKIP_ACCURACY_GATE and SKIP_GOLDEN must be 0 or 1" >&2; exit 2 ;;
esac

if [ ! -d "${OPERATOR_DIR}" ]; then
    echo "Operator directory does not exist: ${OPERATOR_DIR}" >&2
    exit 2
fi
OPERATOR_DIR="$(cd "${OPERATOR_DIR}" && pwd)"
mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"
if [ "${SKIP_GOLDEN}" = "1" ]; then
    if [ -z "${GOLDEN_DIR}" ]; then
        echo "GOLDEN_DIR is required when SKIP_GOLDEN=1" >&2
        exit 2
    fi
    if [ ! -d "${GOLDEN_DIR}" ]; then
        echo "Golden directory does not exist: ${GOLDEN_DIR}" >&2
        exit 2
    fi
    GOLDEN_DIR="$(cd "${GOLDEN_DIR}" && pwd)"
fi

IFS=',' read -r -a CARDS <<< "${DEVICES}"
if [ "${#CARDS[@]}" -lt 1 ]; then
    echo "No GPU ids supplied" >&2
    exit 2
fi
declare -A seen_cards=()
for card in "${CARDS[@]}"; do
    if ! [[ "${card}" =~ ^[0-9]+$ ]]; then
        echo "GPU ids must be comma-separated integers: ${DEVICES}" >&2
        exit 2
    fi
    if [ -n "${seen_cards[${card}]+present}" ]; then
        echo "GPU ids must be unique: ${DEVICES}" >&2
        exit 2
    fi
    seen_cards[${card}]=1
done

GOLDEN_DTYPE="${DTYPE}"
MANIFEST="${OUTPUT_DIR}/operator_files.txt"
python "${SCRIPT_DIR}/discover_operators.py" --operator-dir "${OPERATOR_DIR}" --output "${MANIFEST}" \
    --manifest "${OUTPUT_DIR}/operator_manifest.json" || exit 1

SHARD_ROOT="$(mktemp -d "${OUTPUT_DIR%/}/.operator_shards.XXXXXX")"
cleanup() { rm -rf "${SHARD_ROOT}"; }
trap cleanup EXIT

# Symlinks keep the source files unchanged while giving each worker its own directory.
index=0
while IFS= read -r filename; do
    [ -z "${filename}" ] && continue
    shard=$((index % ${#CARDS[@]}))
    mkdir -p "${SHARD_ROOT}/${shard}"
    ln -s "${OPERATOR_DIR}/${filename}" "${SHARD_ROOT}/${shard}/${filename}"
    index=$((index + 1))
done < "${MANIFEST}"
if [ "${index}" -eq 0 ]; then
    echo "No operators found" >&2
    exit 2
fi

mkdir -p "${OUTPUT_DIR}/logs"
scope=forward
backward_args=()
if [ "${WITH_BACKWARD}" = "1" ]; then
    scope=forward_backward
    backward_args=(--with-backward)
fi

# Generate each shard's CPU FP64 golden serially unless an existing shared
# golden directory was supplied. This avoids eight large reference jobs
# competing for host memory; the GPU stages below are parallel.
golden_status=0
if [ "${SKIP_GOLDEN}" = "0" ]; then
    for shard_dir in "${SHARD_ROOT}"/*; do
        [ -d "${shard_dir}" ] || continue
        shard="${shard_dir##*/}"
        card="${CARDS[shard]}"
        worker_output="${OUTPUT_DIR}/gpu_${card}"
        echo "[GPU ${card}] generating CPU FP64 golden"
        python "${SCRIPT_DIR}/benchmark_batch.py" \
            --operator-dir "${shard_dir}" \
            --mode golden --device cpu --dtype "${GOLDEN_DTYPE}" \
            --accept-grade "${ACCEPT_GRADE}" \
            "${backward_args[@]}" \
            --output-dir "${worker_output}" \
            > "${OUTPUT_DIR}/logs/worker_gpu_${card}_golden.log" 2>&1 || golden_status=1
    done
else
    echo "Reusing CPU FP64 golden from ${GOLDEN_DIR}"
fi

run_gpu_worker() {
    local shard_dir="$1" worker_output="$2" phase worker_status=0
    local -a command
    # Single pass: the graded run times the same executions and batch splits the
    # timing into the perf JSON, so no separate performance phase is needed.
    for phase in validate; do
        command=(python "${SCRIPT_DIR}/benchmark_batch.py"
            --operator-dir "${shard_dir}" --mode "${phase}"
            --device cuda --dtype "${DTYPE}" --accept-grade "${ACCEPT_GRADE}"
            --accuracy-repeat "${ACCURACY_REPEAT}" --accuracy-probe "${ACCURACY_PROBE}"
            --warmup "${WARMUP}" --iterations "${ACCURACY_REPEAT}" --output-dir "${worker_output}"
            --execution-mode "${EXECUTION_MODE}" --graph-fallback "${GRAPH_FALLBACK}"
            "${backward_args[@]}")
        if [ "${SKIP_GOLDEN}" = "1" ]; then command+=(--golden-dir "${GOLDEN_DIR}"); fi
        if [ "${SKIP_ACCURACY_GATE}" = "1" ]; then command+=(--skip-accuracy-gate); fi
        "${command[@]}" || worker_status=1
    done
    return "${worker_status}"
}

pids=()
worker_reports=()
for shard_dir in "${SHARD_ROOT}"/*; do
    [ -d "${shard_dir}" ] || continue
    shard="${shard_dir##*/}"
    card="${CARDS[shard]}"
    worker_output="${OUTPUT_DIR}/gpu_${card}"
    report_dir="${worker_output}/${scope}/reports/cuda/${DTYPE}"
    # Remove only generated phase reports that this invocation is about to replace.
    # Old per-operator measurements remain on disk but cannot enter this run's report.
    for phase in validate performance; do
        phase_report_dir="${report_dir}"
        if [ "${phase}" = "performance" ]; then phase_report_dir="${report_dir}/${EXECUTION_MODE}"; fi
        rm -f "${phase_report_dir}/${phase}.summary.json" "${phase_report_dir}/${phase}.report.json" "${phase_report_dir}/${phase}.report.csv"
        worker_reports+=("${phase_report_dir}/${phase}.report.json")
    done
    echo "[GPU ${card}] ${shard_dir} -> ${worker_output}"
    CUDA_VISIBLE_DEVICES="${card}" PYTHONUNBUFFERED=1 run_gpu_worker "${shard_dir}" "${worker_output}" \
        > "${OUTPUT_DIR}/logs/worker_gpu_${card}.log" 2>&1 &
    pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
if [ "${golden_status}" -ne 0 ]; then status=1; fi

# Collect only measurement files selected by this invocation's phase reports.
# This excludes other dtypes/scopes, unselected GPUs and stale skipped measurements.
python - "${worker_reports[@]}" > "${SHARD_ROOT}/report_inputs.txt" <<'PY'
import json
import sys
from pathlib import Path
paths = set()
for name in sys.argv[1:]:
    report = Path(name)
    if report.is_file():
        for row in json.loads(report.read_text()):
            paths.update(run["path"] for run in row["runs"].values())
for path in sorted(paths):
    print(path)
PY
mapfile -t result_files < "${SHARD_ROOT}/report_inputs.txt"
rm -f "${OUTPUT_DIR}/multi_gpu.report.json" "${OUTPUT_DIR}/multi_gpu.report.csv"
if [ "${#result_files[@]}" -gt 0 ]; then
    python "${SCRIPT_DIR}/summarize_results.py" --inputs "${result_files[@]}" \
        --output "${OUTPUT_DIR}/multi_gpu.report.json" \
        --csv "${OUTPUT_DIR}/multi_gpu.report.csv" || status=1
fi
cat > "${OUTPUT_DIR}/multi_gpu.summary.json" <<EOF
{
  "framework": "pytorch",
  "devices": [${DEVICES}],
  "operator_count": ${index},
  "worker_count": ${#pids[@]},
  "dtype": "${DTYPE}",
  "timing_scope": "${scope}",
  "requested_execution_mode": "${EXECUTION_MODE}",
  "graph_fallback": "${GRAPH_FALLBACK}",
  "skip_golden": $(if [ "${SKIP_GOLDEN}" = "1" ]; then echo true; else echo false; fi),
  "golden_dir": "${GOLDEN_DIR}",
  "skip_accuracy_gate": $(if [ "${SKIP_ACCURACY_GATE}" = "1" ]; then echo true; else echo false; fi),
  "status": "$(if [ "${status}" -eq 0 ]; then echo success; else echo partial_failure; fi)",
  "note": "Different operators were assigned to independent single-GPU processes; this is not distributed execution of one operator."
}
EOF
exit "${status}"
