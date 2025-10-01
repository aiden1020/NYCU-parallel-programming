# Programming Assignment I: SIMD Programming

# Part 1: Vectorizing Code Using Fake SIMD Intrinsics

## 1.1 Implementation of `clampedExpVector`

To vectorize `clampedExpSerial`, I used **fake SIMD intrinsics** (`PPintrin.h`) with careful mask handling.

### Key Code Snippet

```cpp
// Case: exponent == 0 → directly set result = 1
_pp_veq_int(maskExpEq0, y, zero, m);
_pp_vset_float(result, 1.0f, maskExpEq0);

// Case: exponent > 0 → iterative multiplication
_pp_vmove_float(tmp, x, maskExpPos);
_pp_vsub_int(cnt, y, one, maskExpPos);

while (_pp_cntbits(active) > 0) {
    _pp_vmult_float(tmp, tmp, x, active);
    _pp_vsub_int(cnt, cnt, one, active);
    _pp_vgt_int(active, cnt, zero, active);
}

// Clamp values > 9.999999f
_pp_vgt_float(maskClamp, result, vmax, m);
_pp_vset_float(result, 9.999999f, maskClamp);
```

### Explanation

* Handle case `exponent == 0` → result is `1.0`.
* For positive exponents, iteratively multiply while decrementing the counter.
* Clamp results to `9.999999f` if they exceed the threshold.
* Masks guarantee correctness even when `N` is not a multiple of `VECTOR_WIDTH`.

---

## 1.2 Experimental Results: Vector Utilization

Test command:

```bash
run -- ./myexp -s 10000
```

| VECTOR_WIDTH | Vector Utilization (%) |
| ------------ | ---------------------- |
| 2            | 77.6%                  |
| 4            | 70.5%                  |
| 8            | 66.7%                  |
| 16           | 65.0%                  |

**Q1-1 Answer:** Utilization **decreases** as `VECTOR_WIDTH` increases. Larger widths waste more lanes in the final incomplete batch when `N` is not divisible by the width.

---

## 1.3 Bonus: `arraySumVector`

### Key Code Snippet

```cpp
// Accumulate batch sums
_pp_vload_float(v, values + i, m);
_pp_vadd_float(acc, acc, v, m);

// Horizontal reduction
for (int w = VECTOR_WIDTH; w > 1; w >>= 1) {
    _pp_hadd_float(acc, acc);
    _pp_interleave_float(tmp, acc);
    _pp_vmove_float(acc, tmp, _pp_init_ones(w >> 1));
}
```

### Explanation

* Batch accumulation across vector lanes.
* Logarithmic horizontal reduction using `_pp_hadd_float` and `_pp_interleave_float`.
* Efficient complexity: **O(N / VECTOR_WIDTH + log₂(VECTOR_WIDTH))**.

### Experimental Results

| VECTOR_WIDTH | Vector Utilization (%) |
| ------------ | ---------------------- |
| 2            | 100%                   |
| 4            | 100%                   |
| 8            | 100%                   |
| 16           | 100%                   |

Since `N=10000` is divisible by all tested widths, every lane is utilized, so it is **100% utilization**.

---

# Part 2

## Q2-1 Fix the code to make sure it uses aligned moves for the best performance


### Code Modification (AVX2 target)

When building with AVX2 enabled (e.g., `make VECTORIZE=1 AVX2=1`), update the alignment assumption to **32 bytes**:

```c
void test1(float *__restrict a,
           float *__restrict b,
           float *__restrict c, int N) {
  __builtin_assume(N == 1024);
  a = (float *)__builtin_assume_aligned(a, 32); // 256-bit alignment for AVX/AVX2
  b = (float *)__builtin_assume_aligned(b, 32);
  c = (float *)__builtin_assume_aligned(c, 32);
  // ...
}
```
Keep `__restrict` on pointers to eliminate alias checks. Use **32** instead of **16** so the compiler can safely use 256‑bit aligned moves under AVX2.

---

### Why 32 bytes?

* **SSE (128‑bit):** aligned move is `movaps` (16‑byte boundary).
* **AVX/AVX2 (256‑bit):** aligned move is `vmovaps` (32‑byte boundary).
* Telling the compiler the data are 32‑byte aligned lets it emit **`vmovaps`/`vmovapd`** and use **YMM (256‑bit)** registers when AVX2 is enabled.

---

### Compilation Setup 

* **Before (unaligned path):**

  ```bash
  make test1.o ASSEMBLE=1 VECTORIZE=1      
  ```
* **After (aligned AVX2 path):**

  ```bash
  make test1.o ASSEMBLE=1 VECTORIZE=1 AVX2=1 RESTRICT=1 ALIGN=1
  ```


---

### Effect in Assembly (Before → After)

| Aspect           | Before (auto‑vec, no 32‑B assumption) | After (auto‑vec + AVX2 + 32‑B alignment)      |
| ---------------- | ------------------------------------- | --------------------------------------------- |
| Loads/Stores     | `vmovups` (unaligned 256‑bit)         | **`vmovaps`** (aligned 256‑bit)               |
| Vector registers | `xmm`/`ymm` (compiler may fall back)  | **`ymm`** (256‑bit AVX2)                      |
| Arithmetic       | `vaddps`/`vmaxps` (mixed)             | `vaddps`/`vmaxps` with fully aligned operands |
| Side checks      | Possible alias/misalignment guards    | **Alias checks removed** (via `__restrict`)   |


For AVX2, prefer **32‑byte alignment** to get **`vmovaps`** instead of `vmovups`. Pairing `__restrict` + `__builtin_assume_aligned(..., 32)` with `AVX2=1` matches the assignment’s intent and yields the highest throughput on 256‑bit SIMD.


## Q2-2: Speedup from Vectorization

### Experimental Design

* **Builds compared:**

  1. Baseline (no vectorization)
  2. Auto-vectorized (SSE / 128-bit)
  3. Auto-vectorized + AVX2 (256-bit)

* Each build run **10 times**; **median** and **mean** wall-time (seconds) are calculated.
* Speedup is computed against the baseline median.

### Experimental Results

| Case              | Median (s) | Mean (s) | Speedup (exact) | Speedup (rounded) |
| ----------------- | ---------- | -------- | --------------- | ----------------- |
| Baseline          | **6.979**  | 6.9753   | 1.000×          | 1×                |
| Vectorized (SSE)  | **1.7355** | 1.7369   | **4.021×**      | **≈ 4×**          |
| Vectorized + AVX2 | **0.877**  | 0.8765   | **7.958×**      | **≈ 8×**          |

### Conclusions

The **SSE auto-vectorized build** achieves roughly **4× speedup** compared to the scalar baseline, showing that 128-bit vector registers can process four single-precision floats in parallel. Enabling **`-mavx2`** doubles the register width to **256-bit**, which delivers an overall speedup of about **8×** compared to baseline, or approximately **2×** beyond the SSE build. This scaling strongly indicates that the **default vector registers** on the PP machines are **128-bit (SSE)**, while **AVX2** uses **256-bit (YMM)** registers.

---


## Q2-3 Why the compiler generated dramatically different assemblies?

### Experiment Design

We analyzed why the compiler failed to vectorize some loops in `test2.c` and `test3.c`. We then applied code rewrites or compiler flags to enable vectorization and compared the **before** and **after** assembly outputs.

### Results

#### (a) `test2.c`

**Before — scalar with branches:**

```c
for (int j = 0; j < N; j++) {
  /* max() */
  c[j] = a[j];
  if (b[j] > a[j])
    c[j] = b[j];
}
```

This form generates **scalar compare + branch** instructions (`movss/ucomiss/jbe`). Because of the branch and possible aliasing concerns, the compiler did not vectorize the loop.

**After — rewritten with if/else:**

```c
for (int j = 0; j < N; j++) {
  /* max() */
  if (b[j] > a[j]) c[j] = b[j];
  else             c[j] = a[j];
}
```

When combined with `__restrict` and `__builtin_assume_aligned` (16B for SSE, **32B for AVX2**), the compiler can recognize this if/else pattern as an element-wise maximum and replace it with packed SIMD instructions like **`maxps`** (SSE) or **`vmaxps`** (AVX2).

**Assembly code**

**Before (scalar with branches):**

```asm
movl   (%rdi,%rcx,4), %eax
movl   %eax, (%rdx,%rcx,4)
movss  (%rsi,%rcx,4), %xmm0
movd   %eax, %xmm1
ucomiss %xmm1, %xmm0
jbe    .LBB0_4
movss  %xmm0, (%rdx,%rcx,4)
...
addq   $2, %rcx
```

* Element-by-element compare with a branch (`jbe`).
* Only 2 elements per loop iteration.

**After (vectorized with maxps):**

```asm
movaps  (%rsi,%rcx,4), %xmm0
movaps  16(%rsi,%rcx,4), %xmm1
maxps   (%rdi,%rcx,4), %xmm0
maxps   16(%rdi,%rcx,4), %xmm1
movaps  %xmm0, (%rdx,%rcx,4)
movaps  %xmm1, 16(%rdx,%rcx,4)
...
addq    $16, %rcx
```

* Branch-free `maxps` replaces the conditional branch.
* Processes 16 floats per loop iteration (unrolled, 4 floats × 4).
* Aligned packed loads/stores (`movaps`).


Therefore, it is indicated that rewriting the loop into a simple **branch-free max selection** pattern, along with aliasing/alignment hints, allows the compiler to emit SIMD instructions and eliminate scalar branches.

---

#### (b) `test3.c`

**Before:** Reduction not vectorized due to strict floating-point associativity.

```c
double sum = 0;
for (int j = 0; j < N; j++) sum += a[j];
```

**Key assembly (scalar path):**

```asm
xorpd   %xmm0, %xmm0               # zero the accumulator
...
addsd   (%rdi,%rcx,8), %xmm0
addsd   8(%rdi,%rcx,8), %xmm0
addsd   16(%rdi,%rcx,8), %xmm0
addsd   24(%rdi,%rcx,8), %xmm0
addsd   32(%rdi,%rcx,8), %xmm0
addsd   40(%rdi,%rcx,8), %xmm0
addsd   48(%rdi,%rcx,8), %xmm0
addsd   56(%rdi,%rcx,8), %xmm0
addq    $8, %rcx                   # stride: 8 bytes (1 double)
```

* Uses repeated **`addsd`** (scalar double add) to accumulate one element at a time.
* Stride is **+8** (bytes), i.e., effectively scalar with manual unrolling.
* The compiler avoids vectorization because it cannot legally reassociate floating-point additions under strict IEEE rules.

---

**After:** Compiled with **`-ffast-math`**, enabling reassociation and vectorization.

**Key assembly (vector path + horizontal reduction):**

```asm
pxor    %xmm0, %xmm0               # zero xmm0 (integer xor form)
movq    %xmm0, %xmm0               # dep/typing shuffle (benign)
xorpd   %xmm1, %xmm1               # zero xmm1 (float xor form)

addpd   (%rdi,%rcx,8), %xmm0
addpd   16(%rdi,%rcx,8), %xmm1
addpd   32(%rdi,%rcx,8), %xmm0
addpd   48(%rdi,%rcx,8), %xmm1
addpd   64(%rdi,%rcx,8), %xmm0
addpd   80(%rdi,%rcx,8), %xmm1
addpd   96(%rdi,%rcx,8), %xmm0
addpd   112(%rdi,%rcx,8), %xmm1
addq    $16, %rcx                  # stride: 16 bytes (2 doubles per step)

# horizontal reduction (combine two partial sums)
addpd   %xmm0, %xmm1
movapd  %xmm1, %xmm0
unpckhpd %xmm1, %xmm0              # xmm0 = high lanes
addsd   %xmm1, %xmm0               # final scalar add of the two lanes
```

* Uses **`addpd`** (packed double add) to process **2 doubles per instruction**.
* Maintains **two accumulators** (`%xmm0`, `%xmm1`) to improve throughput and reduce dependencies.
* Stride increases to **+16** bytes (2 doubles) per inner step.
* Ends with a **horizontal reduction** (`addpd` → `unpckhpd` → `addsd`) to combine lanes.
* The `pxor/xorpd` difference vs. `xorpd` is just two equivalent ways to zero registers (integer vs. floating-point domain); it’s not performance-critical.

Therefore, enabling **`-ffast-math`** permits reassociation of floating-point additions, which unlocks vectorization: the loop transforms from **scalar `addsd`** to **packed `addpd` with dual accumulators and a horizontal reduction**, significantly increasing throughput.



### Conclusions

* In **test2**, the branching structure and aliasing concerns blocked vectorization. Rewriting to a **branch-free max pattern** and providing **alignment/aliasing hints** allowed SIMD vectorization with `maxps`. 
* In **test3**, strict floating-point rules blocked reassociation. Enabling **`-ffast-math`** allowed reordering, producing SIMD `addpd` instructions with horizontal reduction. 

