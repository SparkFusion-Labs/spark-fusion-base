#!/usr/bin/env bash
# Build CPU OpenMP gauge-compression C11 library (libgauge_core.so)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
gcc -O3 -mcpu=native -fcx-limited-range -fno-math-errno -fopenmp -shared -fPIC \
    -o "$HERE/libgauge_core.so" "$HERE/gauge_core.c" -lm
echo "Built $HERE/libgauge_core.so successfully!"
