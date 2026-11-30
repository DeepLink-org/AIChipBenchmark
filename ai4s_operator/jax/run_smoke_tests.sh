#!/usr/bin/env bash
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPERATOR_DIR="${1:-${SCRIPT_DIR}/../operators}"
DEVICE="${2:-gpu}"
DTYPE="${3:-fp32}"
PROFILE="${4:-small}"
MANIFEST="${SCRIPT_DIR}/operator_files.txt"
RESULT_DIR="${SCRIPT_DIR}/results/smoke/${PROFILE}/${DEVICE//:/_}/${DTYPE}"
LOG_DIR="${SCRIPT_DIR}/results/logs/smoke/${PROFILE}/${DEVICE//:/_}/${DTYPE}"
python "${SCRIPT_DIR}/discover_operators.py" --operator-dir "${OPERATOR_DIR}" \
    --output "${MANIFEST}" --manifest "${SCRIPT_DIR}/operator_manifest.json" || exit 1
mkdir -p "${RESULT_DIR}" "${LOG_DIR}"
status=0
while IFS= read -r filename; do
    [ -z "${filename}" ] && continue
    stem="${filename%.py}"
    echo "[SMOKE] ${stem}"
    python "${SCRIPT_DIR}/benchmark_operator.py" --file "${OPERATOR_DIR}/${filename}" \
        --mode smoke --device "${DEVICE}" --dtype "${DTYPE}" --profile "${PROFILE}" \
        --output "${RESULT_DIR}/${stem}.json" > "${LOG_DIR}/${stem}.log" 2>&1 || status=1
done < "${MANIFEST}"
exit "${status}"
