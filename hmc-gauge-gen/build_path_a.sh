#!/usr/bin/env bash
# Compile Path A HMC (Symanzik + GPU 2-stout Wilson-Clover + Hasenbusch + QUDA Multigrid)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
QUDA_SRC="${QUDA_SRC:-$REPO_ROOT/quda-spark/src}"
QUDA_BUILD="${QUDA_BUILD:-$REPO_ROOT/quda-spark/build}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
GPU_ARCH="${QUDA_GPU_ARCH:-sm_121}"
OUT="${OUT:-$HERE/quda_path_a}"

if [[ ! -f "$QUDA_BUILD/lib/libquda.so" ]]; then
  echo "ERROR: $QUDA_BUILD/lib/libquda.so not found. Build quda-spark first." >&2
  exit 1
fi

FLAGS_MAKE="$QUDA_BUILD/lib/CMakeFiles/quda.dir/flags.make"
if [[ -f "$FLAGS_MAKE" ]]; then
  CXX_INCLUDES_LINE="$(grep '^CXX_INCLUDES = ' "$FLAGS_MAKE" | sed 's/^CXX_INCLUDES = //')"
else
  echo "ERROR: $FLAGS_MAKE not found; cannot extract QUDA include paths." >&2
  exit 1
fi

CUDA_LIB="$CUDA_HOME/targets/sbsa-linux/lib"
[[ -d "$CUDA_LIB" ]] || CUDA_LIB="$CUDA_HOME/lib64"

echo "=== Compiling GPU stout/Symanzik kernels ($GPU_ARCH) ==="
nvcc -std=c++20 -arch="$GPU_ARCH" -O3 -DNDEBUG \
  -c "$HERE/stout_smear_gpu.cu" -o "$HERE/stout_smear_gpu.o"

echo "=== Compiling & linking quda_path_a ==="
echo "  QUDA_BUILD = $QUDA_BUILD"
echo "  OUT        = $OUT"

# shellcheck disable=SC2086
g++ -std=c++20 -O3 -fopenmp -DNDEBUG \
  -DQUDA_OPENMP -DQUDA_PRECISION=14 -DQUDA_RECONSTRUCT=7 \
  -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CUDA \
  -DTHRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP \
  $CXX_INCLUDES_LINE \
  "$HERE/quda_path_a.cpp" "$HERE/stout_smear_gpu.o" \
  -L"$QUDA_BUILD/lib" -Wl,-rpath,"$QUDA_BUILD/lib" -lquda \
  -L"$CUDA_LIB" -Wl,-rpath,"$CUDA_LIB" \
  -lcudart -lcublas -lcufft -lcuda -ldl -lrt -lpthread \
  -o "$OUT"

echo "=== Built $OUT successfully! ==="
