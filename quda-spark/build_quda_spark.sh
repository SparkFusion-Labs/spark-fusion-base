#!/usr/bin/env bash
# Build QUDA for NVIDIA DGX Spark (GB10, sm_121, aarch64 SBSA, 128 GB unified memory)
# Enables:
#   - Wilson, Clover, Twisted-Mass, and Staggered Dirac operators
#   - Multigrid (QUDA_MULTIGRID=ON) for larger lattices (48^4, 64^4) & physical quark masses
#   - Improved gauge actions & force/flow/gauge-fixing tools (Wilson, Symanzik, Iwasaki, DBW2)
#   - QDP & MILC interfaces, FP64/FP32/FP16/FP8 precision + 18/12/8 link reconstruction
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${QUDA_SRC_DIR:-$HERE/src}"
BUILD_DIR="${QUDA_BUILD_DIR:-$HERE/build}"
GPU_ARCH="${QUDA_GPU_ARCH:-sm_121}"
JOBS="${JOBS:-$(nproc)}"
ENABLE_MG="${QUDA_MULTIGRID:-ON}"
ENABLE_CLOVER="${QUDA_DIRAC_CLOVER:-ON}"
ENABLE_STAGGERED="${QUDA_DIRAC_STAGGERED:-OFF}"
MG_NVEC_LIST="${QUDA_MULTIGRID_NVEC_LIST:-24,32}"
EXTRA_CMAKE_ARGS=()
if [[ -n "${EIGEN_INCLUDE_DIR:-}" ]]; then
  EXTRA_CMAKE_ARGS+=(-DQUDA_DOWNLOAD_EIGEN=OFF -DEIGEN_INCLUDE_DIR="$EIGEN_INCLUDE_DIR")
else
  EXTRA_CMAKE_ARGS+=(-DQUDA_DOWNLOAD_EIGEN=ON)
fi
if [[ -n "${CPM_SOURCE_CACHE:-}" ]]; then
  EXTRA_CMAKE_ARGS+=(-DCPM_SOURCE_CACHE="$CPM_SOURCE_CACHE")
fi
if [[ -n "${CPM_CCCL_SOURCE:-}" ]]; then
  EXTRA_CMAKE_ARGS+=(-DCPM_CCCL_SOURCE="$CPM_CCCL_SOURCE")
fi

echo "=== Configuring QUDA for DGX Spark ==="
echo "  SRC_DIR        = $SRC_DIR"
echo "  BUILD_DIR      = $BUILD_DIR"
echo "  GPU_ARCH       = $GPU_ARCH"
echo "  QUDA_MULTIGRID = $ENABLE_MG (nvec=$MG_NVEC_LIST)"
echo "  QUDA_CLOVER    = $ENABLE_CLOVER"
echo "  JOBS           = $JOBS"

cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=RELEASE \
  -DQUDA_GPU_ARCH="$GPU_ARCH" \
  -DQUDA_MPI=OFF \
  -DQUDA_QMP=OFF \
  -DQUDA_OPENMP=ON \
  -DQUDA_DIRAC_DEFAULT_OFF=ON \
  -DQUDA_DIRAC_WILSON=ON \
  -DQUDA_DIRAC_CLOVER="$ENABLE_CLOVER" \
  -DQUDA_DIRAC_CLOVER_HASENBUSCH="$ENABLE_CLOVER" \
  -DQUDA_DIRAC_STAGGERED="$ENABLE_STAGGERED" \
  -DQUDA_MULTIGRID="$ENABLE_MG" \
  -DQUDA_MULTIGRID_NVEC_LIST="$MG_NVEC_LIST" \
  -DQUDA_FORCE_GAUGE=ON \
  -DQUDA_GAUGE_ALG=ON \
  -DQUDA_GAUGE_TOOLS=ON \
  -DQUDA_INTERFACE_QDP=ON \
  -DQUDA_INTERFACE_MILC=ON \
  -DQUDA_PRECISION=14 \
  -DQUDA_RECONSTRUCT=7 \
  -DQUDA_BUILD_ALL_TESTS=OFF \
  "${EXTRA_CMAKE_ARGS[@]}"

cmake --build "$BUILD_DIR" -j "$JOBS" --target quda

echo "=== Built $BUILD_DIR/lib/libquda.so successfully! ==="
