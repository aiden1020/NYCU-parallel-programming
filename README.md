# NYCU-parallel-programming

## HW1 SIMD Programming 
### Part 1: Fake SIMD Intrinsics

* Implemented clampedExpVector with masks and clamping.
* Bonus: arraySumVector achieved 100% utilization.

### Part 2: Auto-vectorization

* Added __restrict + __builtin_assume_aligned(..., 32) → enabled aligned loads/stores (vmovaps).

**Benchmarked three builds: baseline, SSE, AVX2**
* Achieved ~4× speedup (SSE) and ~8× speedup (AVX2) over baseline.
* Inferred: default registers are 128-bit (SSE); AVX2 uses 256-bit (YMM).

---

## HW2 Multi-thread Programming
###  Part 1: Parallel Counting PI Using Pthreads
Parallelized Monte Carlo PI estimation using Pthreads with thread-safe random generators; optimized for speed while maintaining accuracy.
### Part 2: Parallel Fractal Generation Using std::thread
Parallelized Mandelbrot fractal generation using std::thread to distribute pixel computations across worker threads.

---

## HW3 OpenMP Programming
### Part 1: Conjugate Gradient Method
Parallelized a conjugate gradient solver using OpenMP by profiling to identify hotspots and applying targeted optimizations beyond simple parallel-for directives.

### Part 2: Graph Algorithms

* Task 1 (PageRank): Implemented parallel PageRank algorithm with OpenMP, handling edge cases for vertices with no outgoing edges.
* Task 2 (Top-Down BFS): Parallelized breadth-first search using compare-and-swap atomics instead of critical sections for better performance.
* Task 3 (Bottom-Up BFS): Implemented alternative BFS where vertices check if they should join the frontier by examining incoming edges from frontier nodes.
* Task 4 (Hybrid BFS): Created adaptive BFS that dynamically switches between top-down and bottom-up approaches based on frontier size for optimal performance.

---

## HW4 MPI Programming
### Part 1: Getting Familiar with MPI

* Hello World: Basic MPI setup using MPI_Comm_size and MPI_Comm_rank to retrieve process rank and total processes.
* Blocking + Linear Reduction: Parallelized Monte Carlo PI using MPI_Send/MPI_Recv with linear reduction where rank 0 collects all intermediate counts sequentially.
* Blocking + Binary Tree Reduction: Implemented binary tree communication pattern for reduction, improving scalability over linear approach (power-of-two processes).
* Non-Blocking + Linear Reduction: Used MPI_Irecv/MPI_Wait/MPI_Waitall to overlap communication with computation in linear reduction.
* MPI_Gather: Replaced point-to-point with MPI_Gather collective to assemble all intermediate counts at rank 0 for manual aggregation.
* MPI_Reduce: Used MPI_Reduce with MPI_SUM operator for automatic aggregation of counts directly at rank 0.
* One-Sided Communication: Implemented reduction using MPI windows and one-sided operations (MPI_Win_*, MPI_Accumulate) for asynchronous data access.
### Part 2: Matrix Multiplication
Optimized distributed matrix multiplication (C = A × B) using MPI with focus on performance through algorithmic improvements like tiling; single-process-per-node constraint, no threading/SIMD allowed.

---

## HW5 CUDA Programming
Parallelized Mandelbrot set computation using CUDA by implementing host_fe() for memory management/kernel launch and mandel_kernel() for GPU-based per-pixel iteration, replacing the serial CPU implementation with massively parallel GPU threads.

---

## HW6 OpenCL Programming
Implemented GPU-accelerated 2D image convolution using OpenCL with zero-padding method; completed host_fe() for host-side memory management/kernel launch and convolution() kernel for parallel per-pixel filtering operations on grayscale BMP images.

---
## Final project
[dPSO-TSP: MPI Model Optimization for TSP](https://github.com/aiden1020/dPSO_TSP)