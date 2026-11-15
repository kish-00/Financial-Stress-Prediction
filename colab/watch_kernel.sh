#!/usr/bin/env bash
# Watch a Kaggle kernel until it finishes, then pull its output.
#   ./colab/watch_kernel.sh <user/slug> <out-dir> [max-minutes]
set -u
KERNEL="${1:?kernel id, e.g. user/slug}"
OUTDIR="${2:?output directory}"
MAXMIN="${3:-240}"
KAGGLE=".venv/bin/kaggle"

cd "$(dirname "$0")/.." || exit 1

deadline=$(( $(date +%s) + MAXMIN * 60 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
    status="$($KAGGLE kernels status "$KERNEL" 2>&1 | tail -1)"
    echo "[$(date +%H:%M:%S)] $status"
    case "$status" in
        *COMPLETE*)
            echo "=== COMPLETE - pulling output ==="
            mkdir -p "$OUTDIR"
            $KAGGLE kernels output "$KERNEL" -p "$OUTDIR" 2>&1 | tail -5
            echo "=== files ==="
            find "$OUTDIR" -maxdepth 2 -type f | head -40
            exit 0
            ;;
        *ERROR*|*FAIL*|*CANCEL*)
            echo "=== kernel failed ==="
            $KAGGLE kernels output "$KERNEL" -p "$OUTDIR" 2>&1 | tail -20
            exit 1
            ;;
    esac
    sleep 60
done
echo "=== timed out after ${MAXMIN} min ==="
exit 2
