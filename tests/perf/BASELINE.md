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

## Register cache, flag liveness, wider SIMD coverage

- Date: 2026-12-27, same machine and toolchain; load average ~3.5 from other work (expect +-15%)
- Changes since the table above (all in `src/jit.c` unless noted):
  - two-pass translation; per-block register cache: up to 9 general registers in host registers
    and up to 11 V registers in xmm5-xmm15, loaded at block entry, stored at exits and around
    helper calls; self-loops stay in registers; signals and faults write the host registers back
    (`jit_fix_pc` now takes the signal context)
  - NZCV liveness: a flag result is stored only if something may read it (looking past direct
    branches into the successor code)
  - direct register forms for the integer translators (lea/test/cmp on cached registers, cached
    load/store bases and register offsets), host flags kept across loads, stores and moves
  - FP: input NaN checks dropped (a NaN input gives a NaN result, which the result check sees),
    out-of-line slow paths, a cheaper scalar result check, FMAX/FMIN/FMAXNM/FMINNM, FNMUL, FRINT*,
    vector FADDP, FCVTL/FCVTN, vector and fixed-point SCVTF/UCVTF, vector FCVTZS, .2s forms
  - SIMD integer: the widening family (SMLAL/UMLAL/SMULL/UADDW/USHLL/..., and the "2" forms),
    MOVI/MVNI/ORR/BIC immediate, INS/UMOV/SMOV/DUP element, ADDV, UADDLV, CNT, TBL/TBX, MUL/MLA/MLS,
    compares, min/max, ADDP, ZIP, XTN, ABS/NEG/NOT, SSRA/USRA; LD1/ST1 (1-4 registers, one lane),
    LD1R, LD4
  - indirect branches (RET, BR, BLR) try the last target of the site first
  - bridge: host calls skip the guest-code and block checks for guest stack pointers, the
    trampolines copy stack arguments 16 bytes at a time (`src/hostcall.S`), exc_take_pending
    reads its thread-local state only when an exception is pending anywhere (`src/exc.m`),
    no HostCtx memset in objc_msgSend's generic path (`src/objc.c`)
- Command: `RUNS=5 tests/perf/run.sh` (RUNS=7 for the first five), `A64RUN_NOJIT=1 RUNS=3
  tests/perf/run.sh`; "before" is the previous commit (050292e) measured the same day with
  `RUNS=3` (cppmap) or back to back with `RUNS=5` (the rest). All outputs identical to native.

| benchmark | interpreter s | before s | JIT s | vs before | native s | slowdown with JIT |
|-----------|--------------:|---------:|------:|----------:|---------:|------------------:|
| fib       | 1.180 | 0.097 | 0.085 | 1.14x | 0.019 | 4.5x |
| hash      | 1.761 | 0.157 | 0.050 | 3.14x | 0.029 | 1.7x |
| nbody     | 1.556 | 0.129 | 0.094 | 1.37x | 0.024 | 3.9x |
| sieve     | 1.549 | 0.133 | 0.067 | 1.99x | 0.059 | 1.1x |
| simdf     | 1.514 | 0.259 | 0.040 | 6.48x | 0.013 | 3.1x |
| sort      | 1.227 | 0.447 | 0.411 | 1.09x | 0.073 | 5.6x |
| strings   | 0.722 | 0.505 | 0.457 | 1.11x | 0.096 | 4.8x |
| threads   | 1.236 | 0.420 | 0.370 | 1.14x | 0.323 | 1.1x |
| cppmap    | 0.852 | 0.359 | 0.293 | 1.23x | 0.048 | 6.1x |
| objcmsg   | 0.533 | 0.336 | 0.301 | 1.12x | 0.033 | 9.1x |
| swiftwork | 0.771 | 0.302 | 0.300 | 1.01x | 0.042 | 7.1x |

Steady state (larger inputs, one run each): fib 38 0.534 s vs 0.100 s native (5.3x), hash 30
0.372 vs 0.215 (1.7x), simdf 25000 0.280 vs 0.084 (3.3x), nbody 2000000 0.660 vs 0.362 (1.8x),
sieve 40 0.533 vs 0.520 (1.0x).

Profile before -> after (`A64RUN_JIT_STATS=1`, helper calls executed):
- simdf: 6.47M (SMLAL/SMLAL2 40%, UADDW/UADDW2 40%, USHLL 20%, then MOVI, INS, UMOV, FMOV vector,
  ADDV, FCVTL2, UCVTF, MLA, TBL, LD4, LD1R) -> 251 (MUL .16b only)
- hash: TBL .16b 94%, LD4 .16b 6% -> 0
- nbody: few helpers before; the cost was ~100 host bytes per FP instruction (memory operands,
  input NaN checks, inline slow paths); now 18k (UCVTF fixed-point from a W register)
- fib: no helpers before or after; what remains is the block entry/exit traffic of calls and
  returns, and NZCV stores where a return may read the flags
- sort, strings, cppmap, objcmsg, swiftwork: time is in the bridge (host calls and native-to-guest
  callbacks: argument scanning, the stack-argument copy, nesting levels), not in translated code

## Call plans, direct host calls and host thunks

- Date: 2026-12-27, same machine; base = commit 252df58, new = that plus the call-plan work.
- Command: `RUNS=5 tests/perf/run.sh`, the two builds back to back (load average ~3-4: another
  a64run session was running). All outputs identical to native.

| benchmark | base s | new s | vs base | native s | slowdown base -> new |
|-----------|-------:|------:|--------:|---------:|---------------------:|
| fib       | 0.082 | 0.082 | 1.00x | 0.018 | 4.6x -> 4.6x |
| hash      | 0.046 | 0.046 | 1.00x | 0.025 | 1.8x -> 1.8x |
| libcall   | 0.577 | 0.086 | 6.71x | 0.047 | 12.3x -> 1.8x |
| nbody     | 0.090 | 0.090 | 1.00x | 0.020 | 4.5x -> 4.5x |
| sieve     | 0.059 | 0.060 | 0.98x | 0.053 | 1.1x -> 1.1x |
| simdf     | 0.037 | 0.036 | 1.03x | 0.011 | 3.4x -> 3.3x |
| sort      | 0.404 | 0.393 | 1.03x | 0.073 | 5.5x -> 5.4x |
| strings   | 0.365 | 0.200 | 1.83x | 0.093 | 3.9x -> 2.2x |
| threads   | 0.370 | 0.375 | 0.99x | 0.333 | 1.2x -> 1.1x |
| cppmap    | 0.167 | 0.085 | 1.96x | 0.040 | 4.2x -> 2.1x |
| objcmsg   | 0.225 | 0.171 | 1.32x | 0.031 | 7.5x -> 5.5x |
| swiftwork | 0.274 | 0.131 | 2.09x | 0.035 | 7.8x -> 3.7x |

Where the time went before (`sample`): `bridge_host_call` (signature lookups, scanning every
integer argument for guest code, `maybe_block_c`, `image_for_code` in the dispatcher on every
import), `a64_hostcall`, `exc_take_pending`, `a64_fp_sync`, and for Swift a 48-word copy of the
guest stack per call. Now: imports are called from the translated block, simple ones with no
bridge code; the rest through a cached plan. What remains:
- sort: the native-to-guest callback round trip (`a64_callback`, a nesting level with `_setjmp`,
  `cpu_run` and the dispatcher's lookup), about 50 ns per qsort comparison.
- objcmsg: `class_getMethodImplementation` plus the message's argument handling per send.
- swiftwork: Swift functions without a C signature (`$s...` symbols) still take the generic
  Swift path (about 40% of its host calls).
- strings: `snprintf` (formatted the arm64 way by `h_hostfmt`).
