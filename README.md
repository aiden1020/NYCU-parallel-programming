# NYCU-parallel-programming

## HW1 SIMD Programming 
### Part 1: Fake SIMD Intrinsics

* Implemented clampedExpVector with masks and clamping.
* Bonus: arraySumVector achieved 100% utilization.

## Part 2: Auto-vectorization

* Added __restrict + __builtin_assume_aligned(..., 32) → enabled aligned loads/stores (vmovaps).

**Benchmarked three builds: baseline, SSE, AVX2**
* Achieved ~4× speedup (SSE) and ~8× speedup (AVX2) over baseline.
* Inferred: default registers are 128-bit (SSE); AVX2 uses 256-bit (YMM).

## Part 2 (Q2-3: Why no vectorization?)
* test2.c: Branching if blocked SIMD → rewriting to branch-free max enabled maxps.
* test3.c: FP associativity rules blocked SIMD → using -ffast-math allowed addpd vectorization.
