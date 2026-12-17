#!/usr/bin/env bash
# Build quda_thermalize against a local QUDA build (default: ../quda-spark/build)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"

QUDA_SRC="${QUDA_SRC_DIR:-$REPO_ROOT/quda-spark/src}"
QUDA_BUILD="${QUDA_BUILD_DIR:-$REPO_ROOT/quda-spark/build}"
QUDA_LIB_DIR="${QUDA_LIB_DIR:-$QUDA_BUILD/lib}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

# Locate Eigen headers (downloaded by CMake or system)
EIGEN_INC="${EIGEN_INCLUDE_DIR:-}"
if [ -z "$EIGEN_INC" ]; then
  for cand in "$QUDA_BUILD/_deps/eigen-src" "$QUDA_BUILD/externals/eigen/src/Eigen" "/usr/include/eigen3"; do
    if [ -d "$cand" ]; then EIGEN_INC="$cand"; break; fi
  done
fi

INCLUDES="-I$QUDA_BUILD/tests -I$QUDA_SRC/tests -I$QUDA_SRC/tests/utils -I$QUDA_SRC/tests/host_reference \
  -I$QUDA_BUILD/include/targets/cuda -I$QUDA_SRC/include -I$QUDA_BUILD/include \
  -isystem $QUDA_SRC/include/externals -isystem $CUDA_HOME/targets/sbsa-linux/include"
[ -n "$EIGEN_INC" ] && INCLUDES="$INCLUDES -isystem $EIGEN_INC"

EXTRA_LIBS=""
[ -f "$QUDA_BUILD/tests/libquda_test.so" ] && EXTRA_LIBS="$QUDA_BUILD/tests/libquda_test.so"

/usr/bin/c++ -O3 -std=c++20 -fopenmp -w -Wno-unknown-pragmas \
  -DBUILD_MILC_INTERFACE -DBUILD_QDP_INTERFACE -DQUDA_PRECISION=14 -DQUDA_RECONSTRUCT=7 \
  $INCLUDES \
  "$HERE/quda_thermalize.cpp" \
  -o "$HERE/quda_thermalize" \
  -Wl,-rpath,"$QUDA_LIB_DIR:$QUDA_BUILD/tests:$CUDA_HOME/targets/sbsa-linux/lib" \
  $EXTRA_LIBS \
  "$QUDA_LIB_DIR/libquda.so" \
  -lcrypto \
  "$CUDA_HOME/targets/sbsa-linux/lib/stubs/libcuda.so" \
  "$CUDA_HOME/targets/sbsa-linux/lib/stubs/libnvidia-ml.so" \
  "$CUDA_HOME/targets/sbsa-linux/lib/libcudart_static.a" \
  -ldl -lrt -lcublas -lcufft

echo "Built $HERE/quda_thermalize successfully!"
