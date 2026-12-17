#!/usr/bin/env bash
# Build native Blackwell (sm_121) CUDA + OpenMP CPU scale-determination libraries
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_ARCH="${GPU_ARCH:-sm_121}"

echo "Building CPU OpenMP reference library (libscale_core.so)..."
gcc -O3 -mcpu=native -fcx-limited-range -fno-math-errno -fopenmp -shared -fPIC \
    -o "$HERE/libscale_core.so" "$HERE/scale_core.c" -lm

echo "Building FP64 CUDA reference library (libscale_gpu.so, arch=$GPU_ARCH)..."
nvcc -O3 -arch="$GPU_ARCH" --shared -Xcompiler -fPIC \
    -o "$HERE/libscale_gpu.so" "$HERE/scale_gpu.cu"

echo "Building high-throughput FP32-compute / FP64-reduction CUDA library (libscale_gpu_fast.so, arch=$GPU_ARCH)..."
nvcc -O3 -arch="$GPU_ARCH" --use_fast_math --shared -Xcompiler -fPIC \
    -o "$HERE/libscale_gpu_fast.so" "$HERE/scale_gpu_fast.cu"

echo "Built all scale-determination libraries successfully!"
