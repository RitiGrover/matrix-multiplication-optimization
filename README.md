# Matrix multiplication optimisation

The same calculation, `C = A x B` on `n x n` single-precision matrices, written
several ways in C to see what makes it faster on real hardware. There is also an
OpenCL GPU version and a small hardware (Verilog) version.

## Results

Intel Core i5-12450H (8 cores, 12 threads), Windows 11, GCC 14.2.
Seconds, best of 3 runs. Raw data: [results/cpu.csv](results/cpu.csv).

| Version | 512 | 1024 | 2048 | Speed-up at 2048 |
|---|---|---|---|---|
| naive (i, j, k) | 0.240 | 5.608 | 213.971 | 1x |
| reorder (i, k, j) | 0.102 | 0.984 | 8.423 | 25x |
| blocked | 0.109 | 0.954 | 5.720 | 37x |
| blocked + AVX2 intrinsics | 0.037 | 0.284 | 0.999 | 214x |
| blocked + x86 assembly | 0.033 | 0.337 | 1.203 | 178x |
| blocked + AVX2 + 12 threads | 0.011 | 0.089 | 0.146 | 1465x |

Every version is checked against the naive result (relative error below 1e-6).

**Read the big numbers with care.** The naive version is unusually bad at 2048:
it steps through `B` 8 KB at a time, and at a power-of-two stride many of those
addresses compete for the same cache sets. Measured against the reordered loop,
which is already sensible code, the best version is about 58x faster at 2048 and
11x faster at 1024.

## Why each step helps

1. **Loop reordering.** Matrices are stored row by row. The naive inner loop
   reads down a column of `B`, so each read lands in a different cache line.
   Swapping the `j` and `k` loops reads memory left to right.
2. **Cache blocking.** At 2048, `B` is 16 MB, larger than the 12 MB L3 cache.
   Working on 64 x 64 tiles reuses data while it is still cached. It makes
   little difference at sizes that already fit.
3. **SIMD (AVX2 + FMA).** One instruction multiplies and adds 8 floats.
4. **x86 assembly.** The same inner loop written by hand in
   [src/axpy_x86.S](src/axpy_x86.S). It was faster than the intrinsics at 512 but
   slower at 1024 and 2048: the compiler's loop is not easy to beat.
5. **Threads.** Rows of `C` are split between threads. No two threads write the
   same row, so no locks are needed.

The C code is built with `-O2 -fno-tree-vectorize`, so the compiler does not add
SIMD on its own and each step can be measured separately.

## Cache misses

Simulated with Valgrind's Cachegrind at 512 x 512 in the CI run (it models a
cache; it does not read hardware counters).

| Version | L1 data misses | L1 miss rate |
|---|---|---|
| naive | 134.8 million | 47.3% |
| reorder | 8.5 million | 2.0% |

Swapping two loops cuts L1 misses about 16x with the same arithmetic.

## GPU (OpenCL)

Same laptop, on its integrated Intel UHD Graphics. Seconds, best of 3, including
copying the result back. Raw data: [results/opencl.csv](results/opencl.csv).

| Size | OpenCL on GPU | Best CPU version |
|---|---|---|
| 512 | 0.041 | 0.011 |
| 1024 | 0.337 | 0.089 |
| 2048 | 2.976 | 0.146 |

The GPU loses. The kernel is deliberately simple: it reads `B` down its columns,
like the naive CPU loop, with no tiling or local memory, and an integrated GPU
shares memory with the CPU. Tiling the kernel is the obvious next step.

## Other versions

- **OpenCL** ([opencl/](opencl)): one work-item per output element. The program
  prints the device it ran on and checks the answer against the CPU. CI also runs
  it on a CPU-based OpenCL runtime.
- **Verilog** ([verilog/](verilog)): a 4x4, 8-bit multiplier with four
  multiply-accumulate units, finishing in 16 clock cycles. The testbench checks
  101 input pairs. It is simulated only and has not been run on an FPGA.

## Run it

Windows (MSYS2 UCRT64 gcc):

```powershell
.\run.ps1
```

`-OpenCL` and `-Verilog` add those two, if their tools are installed.

Linux (needs `iverilog` and an OpenCL implementation such as `pocl-opencl-icd`):

```bash
./run.sh
```

The CPU code needs an x86-64 processor with AVX2 and FMA.
