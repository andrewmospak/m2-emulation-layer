# a64run performance baseline (interpreter only, before any JIT)

The JIT numbers are in the "With the JIT" section at the end.

- Date: 2026-12-27
- Commit: ea4b3f7 + the benchmark/fuzzer harness (cpu_run unchanged: decode-every-instruction interpreter)
- Machine: Intel Core i7-9750H @ 2.60GHz (6 cores / 12 threads), 16 GB, macOS 26.5.1
- Toolchain: Apple clang 17.0.0 (clang-1700.6.4.2), Swift 6.2.4
- Build flags: C/C++/ObjC `-O2 -ffp-contract=off -mmacosx-version-min=11.0`, Swift `-O -target <arch>-apple-macos13`
- Command: `tests/perf/run.sh` (best wall-clock time of 3 runs; a64run output identical to native in every case)

Run A was taken while another a64run process (the installed copy) was using about one core,
load average ~4.5; run B is an earlier run on a quieter machine. Expect +-15% noise between runs;
compare like with like (run both builds back to back).

| benchmark | what it stresses                                   | a64run s (A) | native s (A) | slowdown (A) | a64run s (B) | slowdown (B) |
|-----------|----------------------------------------------------|-------------:|-------------:|-------------:|-------------:|-------------:|
| fib       | fib(34): call/return, integer recursion            | 1.278 | 0.020 |  63.9x | 1.032 |  49.1x |
| hash      | SHA-256 + bitwise CRC32 over 1 MiB x3              | 2.062 | 0.029 |  71.1x | 1.716 |  57.2x |
| nbody     | n-body 250k steps + 96x96 matmul (double FP)       | 1.754 | 0.022 |  79.7x | 1.611 |  64.4x |
| sieve     | sieve of 4M x4: byte stores, branches              | 1.605 | 0.058 |  27.7x | 1.641 |  31.0x |
| simdf     | clang-vectorized float/int16/byte loops (NEON)     | 1.685 | 0.012 | 140.4x | 1.558 | 119.8x |
| sort      | libc qsort with guest callback + inline quicksort  | 1.720 | 0.080 |  21.5x | 1.557 |  21.3x |
| strings   | snprintf/strlen/memcpy/strcmp/strtol (libc calls)  | 1.118 | 0.106 |  10.5x | 1.053 |   9.8x |
| threads   | 4 pthreads, atomics + mutex                        | 1.470 | 0.371 |   4.0x | 1.242 |   3.6x |
| cppmap    | std::map / unordered_map / string / sort           | 1.135 | 0.051 |  22.3x | 1.239 |  25.3x |
| objcmsg   | objc_msgSend: NSMutableArray, NSNumber, custom cls | 1.049 | 0.036 |  29.1x | 0.868 |  24.8x |
| swiftwork | Swift Dictionary / String / Array / sort / closures| 1.153 | 0.043 |  26.8x | 0.997 |  27.7x |

Notes
- Every program takes an optional first argument (its size/repetition count) and prints a
  checksum; run.sh compares the a64run output with the native x86_64 build's output.
- Benchmarks dominated by guest code (fib, hash, nbody, simdf) show the raw interpreter cost
  (50-140x). Those that spend time in native libraries through the bridge (strings, threads,
  objcmsg, cppmap) are much closer to native.
- Native times under ~0.03 s are mostly process start-up; slowdown factors for those are a
  lower bound on the interpreter's per-instruction cost.

## With the JIT

- Date: 2026-12-27, same machine and toolchain as above
- Build: ea4b3f7 + `src/jit.c` (basic-block translator to x86-64) and the bridge changes listed below
- Command: `RUNS=5 tests/perf/run.sh`, then `A64RUN_NOJIT=1 RUNS=5 tests/perf/run.sh` straight after it
  (the installed a64run copy was still using about one core; load average ~3.5)
- All outputs identical to native.

| benchmark | interpreter s | JIT s | JIT vs interpreter | JIT vs baseline A | native s | slowdown with JIT |
|-----------|--------------:|------:|-------------------:|------------------:|---------:|------------------:|
| fib       | 1.286 | 0.083 | 15.5x | 15.4x | 0.021 |  4.0x |
| hash      | 2.062 | 0.403 |  5.1x |  5.1x | 0.029 | 13.9x |
| nbody     | 1.687 | 0.964 |  1.8x |  1.8x | 0.025 | 38.6x |
| sieve     | 1.973 | 0.130 | 15.2x | 12.3x | 0.057 |  2.3x |
| simdf     | 1.524 | 1.189 |  1.3x |  1.4x | 0.014 | 84.9x |
| sort      | 1.426 | 0.514 |  2.8x |  3.3x | 0.074 |  6.9x |
| strings   | 1.094 | 0.753 |  1.5x |  1.5x | 0.095 |  7.9x |
| threads   | 1.178 | 0.426 |  2.8x |  3.5x | 0.325 |  1.3x |
| cppmap    | 1.220 | 0.547 |  2.2x |  2.1x | 0.051 | 10.7x |
| objcmsg   | 1.019 | 0.640 |  1.6x |  1.6x | 0.034 | 18.8x |
| swiftwork | 1.136 | 0.512 |  2.2x |  2.3x | 0.042 | 12.2x |

Notes
- Integer-bound guest code (fib, sieve, hash) runs 5-15x faster. hash would gain more: clang
  vectorized part of its SHA-256 message schedule, and those NEON instructions (137 of the
  500 translated) still go through the interpreter helper.
- sort is bounded by the qsort comparator: 7.3M native-to-guest calls at about 60 ns each.
  The bridge was made cheaper for it: a lock-free site cache, a one-entry sret cache, and
  each nesting level running on its own CPU struct (no register save/restore). That took
  this path from about 110 ns to 60 ns per call.
- threads went from slower than the interpreter (LSE atomics in a helper, 1.66 s) to 3.5x
  faster once LDADD/SWP/LDCLR/LDEOR/LDSET/CAS became `lock xadd`/`xchg`/`lock cmpxchg`.
- nbody and simdf are FP/SIMD; those instructions run through a one-instruction interpreter
  helper inside the translated block, so the gain is only the dispatch overhead removed.
- strings, cppmap, objcmsg and swiftwork spend much of their time in native libraries and
  in the bridge.

## With native FP/SIMD, tiering and the faster bridge

- Date: 2026-12-27, same machine and toolchain
- Changes since the table above: native FP/SIMD translation (scalar and vector FP arithmetic with
  exactness guards, by-element forms, vector logical/integer ops), tiered translation
  (A64RUN_JIT_HOT, default 2), a locality-preserving lookup hash that mixes in high pc bits, a
  cheaper native-to-guest callback (a64_callback fills the nested CPU directly), argument
  scanning that skips values that cannot be guest pointers, a lock-free method-signature cache and
  pointer compares for the variadic selectors in objc_msgSend, and the interpreter loop's
  decoders forced inline again (they had stopped being inlined, costing the interpreter ~30%).
- Command: `RUNS=5 tests/perf/run.sh`, then `A64RUN_NOJIT=1 RUNS=5 tests/perf/run.sh` straight
  after it (the installed a64run copy was using about a quarter of a core; load average ~3.5)
- All outputs identical to native.

| benchmark | interpreter s | JIT s | JIT vs interpreter | previous JIT s | native s | slowdown with JIT |
|-----------|--------------:|------:|-------------------:|---------------:|---------:|------------------:|
| fib       | 1.113 | 0.085 |  13.1x | 0.083 | 0.021 |   4.0x |
| hash      | 1.747 | 0.139 |  12.6x | 0.403 | 0.027 |   5.1x |
| nbody     | 1.573 | 0.137 |  11.5x | 0.964 | 0.023 |   6.0x |
| sieve     | 1.531 | 0.151 |  10.1x | 0.130 | 0.064 |   2.4x |
| simdf     | 1.508 | 0.264 |   5.7x | 1.189 | 0.013 |  20.3x |
| sort      | 1.224 | 0.477 |   2.6x | 0.514 | 0.074 |   6.4x |
| strings   | 0.769 | 0.506 |   1.5x | 0.753 | 0.100 |   5.1x |
| threads   | 1.226 | 0.424 |   2.9x | 0.426 | 0.364 |   1.2x |
| cppmap    | 0.894 | 0.344 |   2.6x | 0.547 | 0.048 |   7.2x |
| objcmsg   | 0.568 | 0.340 |   1.7x | 0.640 | 0.034 |  10.0x |
| swiftwork | 0.816 | 0.297 |   2.7x | 0.512 | 0.044 |   6.8x |
