#!/usr/bin/env bash
# Build BDD_all directories for circuits in dataset/use4train/all_dataset/.
# Runs all algorithms and skips circuits that already have best_algorithm.txt.
#
# Usage:
#   bash run_build_dataset.sh [workers] [timeout_sec]
#
# Examples:
#   bash run_build_dataset.sh                # 4 workers, no timeout, full build
#   bash run_build_dataset.sh 8 300          # 8 workers, 300s timeout

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WORKERS="${1:-4}"
TIMEOUT="${2:--1}"

TRAIN_FILE="$SCRIPT_DIR/train_pla_100.txt"
VAL_FILE="$SCRIPT_DIR/val_pla_50.txt"
COMBINED_FILE="$SCRIPT_DIR/train_val_combined.txt"
OUT_DIR="$SCRIPT_DIR/all_dataset"

cd "$SCRIPT_DIR"

if [ ! -f "$TRAIN_FILE" ]; then
    echo "[ERROR] $TRAIN_FILE not found. Run data_utils.py first."
    exit 1
fi
if [ ! -f "$VAL_FILE" ]; then
    echo "[ERROR] $VAL_FILE not found. Run data_utils.py first."
    exit 1
fi

cat "$TRAIN_FILE" "$VAL_FILE" | sort -u > "$COMBINED_FILE"
TOTAL=$(wc -l < "$COMBINED_FILE")
echo "[*] Circuits : $TOTAL (train + val combined)"
echo "[*] Workers  : $WORKERS"
echo "[*] Timeout  : ${TIMEOUT}s"
echo "[*] Action   : run all algorithms; skip circuits with existing best files"
echo ""

python3 build_qc_dataset.py \
    --instances-file "$COMBINED_FILE" \
    --algorithms \
        CUDD_REORDER_SIFT \
        CUDD_REORDER_SYMM_SIFT \
        CUDD_REORDER_GROUP_SIFT \
        CUDD_REORDER_ANNEALING \
        CUDD_REORDER_GENETIC \
    --resume \
    --workers "$WORKERS" \
    --timeout "$TIMEOUT"
