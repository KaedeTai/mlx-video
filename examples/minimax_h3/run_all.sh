#!/usr/bin/env bash
# Run all MiniMax H3 example scripts sequentially.
#
# Between examples we sleep briefly to let MLX release GPU/wired memory.
# Skip an example by running only the specific `example_XX_*.py`.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

PYTHON="${PYTHON:-python}"

examples=(
  "example_01_scientist.py"
  "example_02_woman.py"
  "example_03_teacher.py"
  "example_04_businessman.py"
  "example_05_drwang.py"
)

for ex in "${examples[@]}"; do
  echo "======================================================================"
  echo "  $ex"
  echo "======================================================================"
  "$PYTHON" "$ex"
  echo "sleeping 30s to let RAM settle..."
  sleep 30
done

echo "all examples complete. outputs in outputs/"
