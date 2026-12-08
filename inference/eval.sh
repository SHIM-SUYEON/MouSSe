#!/usr/bin/env bash

set -euo pipefail

# Paths 
SCRIPT="$(dirname "$0")/eval.py"
CKPT="${CKPT:-./mousse/mousse-checkpoint.pt}"
OUT_BASE="results/mousse_uq"
LOG_DIR="logs/mousse_uq_1300"

# Config 
GPU="0"
CAP_MAIN=1300  # full test set for final reported numbers

mkdir -p "$LOG_DIR"

# Helpers 
_run() {
    local log="$1"; shift
    echo "[RUN] $* → $log"
    python3 -u "$SCRIPT" "$@" > "$log" 2>&1
}

run_adaptive() {
    # Adaptive UQ guidance with the unit multiplier gamma=1.0.
    _run "$LOG_DIR/main_adaptive_1_0.log" \
        --ckpt "$CKPT" \
        --gpu "$GPU" --cap "$CAP_MAIN" \
        --out "$OUT_BASE/main_adaptive_1_0" "$@"
}

run_main() {
    echo ""
    echo "======================================================================"
    echo " MAIN  (CAP=$CAP_MAIN)"
    echo "======================================================================"

    # Backbone baseline with fixed CFG (lambda=0.166 in eval.py).
    LOG_BB="$LOG_DIR/main_backbone.log"
    _run "$LOG_BB" \
        --ckpt "$CKPT" --ablation no_uq \
        --gpu "$GPU" --cap "$CAP_MAIN" \
        --out "$OUT_BASE/main_backbone" "$@"

    run_adaptive "$@"

    echo "[main] backbone + adaptive_1.0 done."
}

print_summary() {
    echo ""
    echo "======================================================================"
    echo " SUMMARY: SDRi, SI-SDRi, ESTOIi"
    echo "======================================================================"

    echo ""
    echo "--- Main comparison (cap=$CAP_MAIN) ---"
    for tag in main_backbone main_adaptive_1_0; do
        local log="$LOG_DIR/${tag}.log"
        if [[ -f "$log" ]]; then
            overall=$(grep "^\[OVERALL\]" "$log" | tail -1 || echo "(no OVERALL line yet)")
            echo "  [$tag] $overall"
        else
            echo "  [$tag] (not run)"
        fi
    done
}

# Entry point 
MODE="${1:-all}"
if [[ $# -gt 0 ]]; then shift; fi

case "$MODE" in
    main|all)
        run_main "$@"
        print_summary
        ;;
    adaptive)
        run_adaptive "$@"
        print_summary
        ;;
    summary)
        print_summary
        ;;
    *)
        echo "Usage: bash $0 [main|adaptive|summary|all] [evaluator options]"
        exit 1
        ;;
esac
