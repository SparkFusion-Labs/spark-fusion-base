# Direct QUDA precision comparison and FP4 optimization

2026-10-22, NVIDIA GB10 / DGX Spark. Branch: `research/direct-fp4-performance`.

The accepted configuration reduces the median time for 200 fixed-work FP4 CG
iterations from **131.211 ms to 111.675 ms**: **14.9% less time, 17.5% more
iterations per second**. It uses QUDA's existing pipelined CG update and
low-precision partial solution accumulator. The original FP4 Wilson kernel is
retained. Two CUDA kernel rewrites were built and tested; neither delivered a
repeatable additional speedup.

This is an iteration benchmark, not a measurement of complete HMC trajectories
or time to a converged solution. The Playground was not restarted.

## Matched four-precision measurements

| Configuration | Median time / 200 iterations | Iterations / second |
|---|---:|---:|
| FP64 reference | 439.110 ms | 455 |
| FP32 sloppy operator | 197.017 ms | 1,015 |
| FP16 tensor contractions | 134.043 ms | 1,492 |
| FP4 original | 131.211 ms | 1,524 |
| **FP4 optimized configuration** | **111.675 ms** | **1,791** |
| FP16 with the same optimizations | 109.782 ms | 1,822 |

FP4 and FP16 timings overlap substantially. These measurements establish no
clear FP4 advantage over FP16. Both benefit from the solver configuration.

Each row has 36 retained trials: three independent process invocations, 15 timed
repetitions each, excluding the first three repetitions of each invocation from
the final statistics. Invocation order was varied. GPU work and builds were
serialized during timing; clocks were not locked. Raw trials, host times,
dispersion, and individual invocation medians are in
[final/summary.json](results/final/summary.json) and
[final/measurements.json](results/final/measurements.json). The FP4 improvement
was positive in all three rounds (approximately 11–17% less time per round).

Workload: the same `16 x 16 x 16 x 32` checkpoint, beta 5.6, kappa 0.156,
anti-periodic fermion time boundary, seed 12345, one RHS, 200 CG iterations,
200 sloppy operator calls, ten FP64 reliable corrections, and nine replay
resets. Each 20-iteration segment reuses the same source; the final solution
therefore represents the last segment, not a continuous 200-step solve.
All trials passed the requested-work and finite-value checks, with no pipeline
fallbacks. The standalone operator test performs 200 MdagM applications.

Precision labels describe the sloppy operator path. FP4 uses E2M1 tensor
contractions for the temporal hopping terms, QUDA normalized 16-bit storage,
FP32 work elsewhere, and FP64 reliable corrections. It is not an entirely
four-bit solver or four-bit resident gauge field. FP16 uses half tensor
contractions; FP32/FP64 use the reference implementation. All use the same
checkpoint and requested reconstruction settings. Driver: 580.95.05; CUDA 13;
modified CUDA units target `sm_121a`.

## Experiments and acceptance decisions

| Experiment | Numerical result | Performance decision |
|---|---|---|
| Shared-memory row padding, stride 24 to 26 | MdagM bitwise identical; solution differs at FP64 roundoff | Reject: 137.831 versus 136.695 ms median in its comparison cohort |
| Route tensor outputs through warp shuffles | Initial rewrite changed contraction rounding; corrected version restores operator identity and solution roundoff agreement | Reject: corrected kernel 133.115 versus 131.211 ms; combined optimized result also within noise |
| Pipelined CG alone | Identical operator; similar solution quality | Improvement; retained in combination |
| Low-precision partial accumulator alone | Identical operator; similar solution quality | Improvement; retained in combination |
| Accumulator pipeline depth 4 | Identical operator; similar solution quality | Faster than original in screening, but slower than the selected combination |
| Pipelined CG + low-precision partial accumulator | Identical operator; validation below | **Accept** |

Padding branch: `experiment/fp4-smem-layout`, implementation `5c103e3`.
Shuffle branch: `experiment/fp4-output-shuffle`, implementation `6251d51`,
rounding fix `57c982c`. Both compiled all four relevant Wilson CUDA translation
units and relinked successfully. They remain separate experimental branches.
Screening data are in [round1](results/round1) and [validation](results/validation).

The shuffle experiment exposed a real numerical pitfall: removing the shared
memory output path caused the compiler to replace fused accumulation with a
separately rounded multiply and add. The initial MdagM difference was about
9.7e-5 in relative L2; repeated FP4 quantization amplified the solution
difference. Moving scale application into the caller's accumulation restored
the fused operations. Full GPU output comparisons then passed. Merely checking
for NaNs would have missed this.

## Numerical validation

The optional dump instrument runs after all timers, exports every component in
a documented FP64 layout, and compares full fields using a native C++ utility.
There are 1,572,864 doubles per field per RHS. The operator and final solution
are both checked. Repeated original runs were bitwise deterministic.

| RHS count | Original FP4 solution error vs FP64 | Optimized FP4 solution error vs FP64 | FP4 operator before/after |
|---|---:|---:|---|
| 1 | 0.1139740751 | 0.1140337453 | Bitwise identical |
| 2 | 0.1137622473 | 0.1137987931 | Bitwise identical |
| 4 | 0.1127351268 | 0.1127971508 | Bitwise identical |

Errors are relative L2 norms over all components. All values were finite.
Acceptance required the optimized error and pre-replay residual to be no more
than 1% worse than their corresponding original FP4 values; the measured
solution-error increase was below 0.1% in every case. This is a regression gate
against this approximate implementation, not a physical-accuracy tolerance.

For one RHS, the original FP4 MdagM error against FP64 is **0.0437524**, versus
**0.0000963136** for FP16. The final-segment solution error is approximately
11.4% for FP4 versus 0.0255% for FP16. The existing accuracy gap remains.
Production use still needs converged-solve, reversibility, and HMC acceptance
validation; no trajectory speedup is claimed here.

Evidence: [full-array comparisons](results/validation/full-array-comparisons.json),
[batching validation](results/batching/summary.json), and individual `.compare-*.txt`
files. Binary dumps remain locally available but are excluded from Git.

## Batching follow-up

Five-repetition exploratory runs gave **180.307 ms for two RHS** and
**373.610 ms for four RHS** with the optimized FP4 configuration: respectively
90.154 and 93.403 ms per RHS for 200 iterations. Two RHS was the better batch
size in this small follow-up. These results have fewer repetitions than the
main table and should not be treated as a settled optimal batch size.

## Profiler evidence

Nsight Systems shows the original vector-update kernel taking a median
128.7 microseconds, versus 49.7 microseconds for the optimized fused update.
The latter uses FP32 arithmetic with the low-precision partial accumulator
instead of updating the partial solution in FP64. Pipelining also removes one
reduction launch per iteration. This explains why improving work surrounding
the tensor contractions matters.

The profiles cover initialization, warmup, CG and the standalone operator
test; their totals are not isolated CG timings. See
[kernel-summary.json](results/profile/kernel-summary.json), the `*-stats.csv`
files, and the saved `.nsys-rep` captures in [profile](results/profile).

Both Nsight Compute kernel-replay and application-replay captures reported a 16 KB shared-memory
configuration and 8.3% theoretical occupancy. Cross-checking Nsight Systems
showed **100 KB** configured for all 1,720 Wilson launches in the ordinary
trace. Binary inspection also confirmed that the requested carveout reaches
the CUDA launch API. We did not introduce a workaround for this profiling
discrepancy. See [shared-memory-crosscheck.json](results/profile/shared-memory-crosscheck.json).

## Reproduce and inspect

From this workspace, using the retained local dependency/object caches:

```bash
cd /home/vjordan/Code/quda-direct-fp4-20261022
./build.sh
./benchmark.sh fp64 results/check-fp64
./benchmark.sh fp32 results/check-fp32
./benchmark.sh fp16 results/check-fp16
./benchmark.sh fp4 results/check-fp4
./benchmark_optimized.sh fp4 results/check-optimized
QUDA_FIXED_NRHS=2 ./benchmark_optimized.sh fp4 results/check-batch2
./run_precision_comparison.sh results/reproduced
```

`benchmark_optimized.sh` sets `QUDA_CG_PIPELINE=1`,
`QUDA_BENCH_SLOPPY_ACCUM=1`, and accumulator depth 1. The ordinary benchmark
retains the original defaults. Production HMC defaults are unchanged.

For full output validation, set `QUDA_FIXED_DUMP_PREFIX` to an absolute prefix
in an existing directory. Compare matching geometry/seed metadata before
running `build/compare_fixed_dumps reference.bin candidate.bin`; add
`--require-identical` for the before/after FP4 operator check.

The benchmark records source revision, loaded library SHA256, precision,
iteration/repetition/RHS counts and solver settings. It rejects missing trials,
wrong iteration counts, nonfinite results and pipeline fallbacks.
[provenance.json](results/provenance.json) records the starting libraries,
compiler and checkpoint hash. Raw measurement logs and profiler captures are
versioned. Large caches, tuning files and raw field dumps are local artifacts;
this is not a standalone upstream QUDA build from a bare Git clone.
