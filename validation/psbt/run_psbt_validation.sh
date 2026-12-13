#!/usr/bin/env bash
# ==============================================================================
# PySubchannel — Executor Local da Validação OECD/NEA PSBT (Linux / macOS)
# Modelo de referência: Imke & Sanchez (2012) — SUBCHANFLOW vs. PSBT
#
# Modos de uso:
#   ./validation/psbt/run_psbt_validation.sh              # Todas as seções (3.1–3.6)
#   ./validation/psbt/run_psbt_validation.sh quick        # Rápido (3.1, 3.3, 3.4, 3.6)
#   ./validation/psbt/run_psbt_validation.sh 3.1,3.3      # Seções específicas
#   ./validation/psbt/run_psbt_validation.sh plots-only   # Apenas gráficos
# ==============================================================================
set -euo pipefail

PSBT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${PSBT_DIR}/../.." && pwd)"

if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_EXE="${REPO_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_EXE="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    PYTHON_EXE="$(command -v python)"
else
    echo "[ERRO] Python não encontrado. Crie o ambiente virtual: python3 -m venv .venv" >&2
    exit 1
fi

MODE="${1:-all}"
if [[ $# -gt 0 ]]; then
    shift
fi

if [[ "${MODE}" == "help" || "${MODE}" == "-h" || "${MODE}" == "--help" ]]; then
    echo "Uso: $0 [all|quick|3.1,3.3|plots-only] [opções extras]"
    exit 0
fi

echo "============================================================================"
echo " PySubchannel — Campanha de Validação OECD/NEA PSBT"
echo " Repositório : ${REPO_ROOT}"
echo " Python      : ${PYTHON_EXE}"
echo " Modo        : ${MODE}"
echo "============================================================================"

if [[ "${MODE}" == "plots-only" ]]; then
    TARGET_RESULTS="${PSBT_DIR}/results/local_run/validation_results.json"
    [[ -f "${TARGET_RESULTS}" ]] || TARGET_RESULTS="${PSBT_DIR}/results/v0.2.0/validation_results.json"
    exec "${PYTHON_EXE}" -u "${PSBT_DIR}/scripts/plot_validation.py" \
        --results "${TARGET_RESULTS}" \
        --dataset "${PSBT_DIR}/data/psbt_reference_dataset.json" \
        "$@"
fi

exec "${PYTHON_EXE}" -u "${PSBT_DIR}/scripts/run_validation.py" \
    --sections "${MODE}" \
    --dataset "${PSBT_DIR}/data/psbt_reference_dataset.json" \
    --fluid-table "${PSBT_DIR}/data/iapws_psbt_full.npz" \
    --compare-baseline "${PSBT_DIR}/results/v0.2.0/summary.json" \
    "$@"
