#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PY="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="python3"
fi

CMD="${1:-surrogate}"
case "${CMD}" in
  standalone)
    "${PY}" "${SCRIPT_DIR}/scripts/validate_vera_p6.py" \
      --mode standalone \
      --outdir "${SCRIPT_DIR}/results/local_run/standalone"
    ;;
  surrogate)
    "${PY}" "${SCRIPT_DIR}/scripts/validate_vera_p6.py" \
      --mode surrogate \
      --outdir "${SCRIPT_DIR}/results/local_run/surrogate"
    ;;
  docker-smoke)
    "${PY}" "${SCRIPT_DIR}/scripts/validate_vera_p6.py" \
      --mode docker --quarter-symmetry \
      --particles 5000 --batches 40 --inactive 15 --max-iterations 3 \
      --run-dir "${REPO_ROOT}/test_case_2b_coupled_run" \
      --outdir "${SCRIPT_DIR}/results/local_run/docker_smoke"
    ;;
  docker-full)
    "${PY}" "${SCRIPT_DIR}/scripts/validate_vera_p6.py" \
      --mode docker --quarter-symmetry \
      --particles 2000000 --batches 500 --inactive 200 --max-iterations 12 \
      --run-dir "${REPO_ROOT}/test_case_2b_coupled_run" \
      --outdir "${SCRIPT_DIR}/results/local_run/docker_full"
    ;;
  from-dir)
    "${PY}" "${SCRIPT_DIR}/scripts/validate_vera_p6.py" \
      --run-dir "${2:?Specify the run directory}" \
      --outdir "${SCRIPT_DIR}/results/local_run/from_dir"
    ;;
  *)
    echo "Usage: $0 [standalone|surrogate|docker-smoke|docker-full|from-dir <dir>]"
    exit 1
    ;;
esac
