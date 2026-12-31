# a64run

Runs **arm64 (Apple silicon) macOS programs on an Intel Mac**: command-line
tools, C++ programs and basic Cocoa (AppKit) GUI apps. It works like
Rosetta 2 in reverse, but as an interpreter.

```
make                 # builds build/a64run
make check           # cross-compiles the arm64 test programs (C, C++, ObjC, GUI) and runs them
./build/a64run path/to/arm64-program [args...]
./build/a64run Some.app             # runs the bundle's CFBundleExecutable
```

Child processes: when the guest starts an arm64-only program (`execve`,
`execv`, `execvp`, `execvP`, `execl*`, `posix_spawn`, `posix_spawnp`, also
after `fork` as Go does), it is started under a64run instead, with the same
argv[0], arguments and environment. An arm64 tool inside a Java home
(`<home>/bin/<tool>` next to a `release` file) is first replaced by the same
tool of a native x86_64 Java with the same `JAVA_VERSION` (searched in
`$A64RUN_JDK_DIR` or `~/.a64run/jdk`, then `/Library/Java/JavaVirtualMachines`
and `~/Library/Java/JavaVirtualMachines`). Programs started by native code
(`NSTask`, `system`, `popen`) are not seen and still fail with "bad CPU type".

java-compat profiles: a Java program that bundles native libraries only for
arm64 (picked by `os.arch` and resource paths such as `/native/osx-arm64/...`)
can still run on the substituted x86_64 Java when x86_64 builds of those
libraries exist. When the swapped `bin/java` command line runs
`-jar <dir>/<name>.jar` (given directly or from an `@argfile`; a
`-cp <jar> <main class>` start is not matched) and a directory `<name>` exists
in `~/.a64run/java-compat`, or, when `$A64RUN_JAVA_COMPAT_DIR` is set, in one
of its `:`-separated directories instead, a64run inserts before `-jar` (or the
`@argfile` holding it): `-Dos.arch=aarch64` (the program picks its arm64
resource names), `-Djdk.internal.foreign.CABI=SYS_V` (keeps the JDK's
foreign-function linker on the x86_64 calling convention, which it would
otherwise also take from `os.arch`), `-Xbootclasspath/a:<profile>` (the
profile's absolute path; resources there are found before the jar's), then each
line of `<profile>/jvm-options` (one option per line, `#` comments). The
profile holds the x86_64 libraries at the jar's resource paths. A profile whose
path contains `:` is not used (it would split the boot class path). Nothing
changes without a profile; `A64RUN_LOG=1` logs the options added. Note that
`jdk.internal.foreign.CABI` is an internal JDK property (checked with Zulu
27.0.1.1): a native Java that ignored it would crash on the program's first
native call. The program also sees an arm64 `os.arch`, so it may tune itself
(thread counts, reported platform) as on Apple Silicon.

Hytale's server (`HytaleServer.jar`, started by the game for singleplayer)
ships quiche, RocksDB and zstd for osx-arm64 only.
`tools/build-hytale-server-libs.sh` builds x86_64 copies (quiche 0.30.1 with
Hytale's extra FFI calls, RocksDB 11.2.4 with ZSTD/LZ4/zlib/bzip2, zstd 1.5.7;
sources are checked against recorded commits/checksums, patches and the quiche
`Cargo.lock` are in `tools/hytale-server-libs/`), copies the jar's x86_64 JNI
libraries (zstd-jni, netty, jline) under their arm64 names, and installs it all
as the profile `~/.a64run/java-compat/HytaleServer`. It needs cmake, Rust
(cargo) and Homebrew's lz4.

Debugging: `A64RUN_LOG=1` logs every call into native libraries (`A64RUN_LOG=2`
also logs arguments and results, `A64RUN_LOG=3` also the arguments that are C
strings), `A64RUN_LOG_OBJC=1` logs every Objective-C message the guest sends
(`=2` adds `NSString` arguments), and `A64RUN_TRACE=1` traces every guest
instruction (very slow). `A64RUN_NOJIT=1` selects the plain interpreter. When
the guest crashes, a64run prints its registers and the guest's frame-pointer
chain (image+offset and nearest symbol for each return address).

## The arm64 runtime libraries

C++ programs need arm64 builds of libc++, libc++abi and libunwind, which run as
guest code (the arm64 and x86_64 libc++ ABIs differ, for example in the
`std::string` layout). The guest libunwind also carries Objective-C exceptions.
They are built from LLVM 20.1.8 into `runtime/lib`:

```
git clone --depth 1 --branch llvmorg-20.1.8 --filter=blob:none --sparse \
    https://github.com/llvm/llvm-project third_party/llvm-project
git -C third_party/llvm-project sparse-checkout set runtimes libcxx libcxxabi libunwind libc cmake llvm/cmake llvm/utils/llvm-lit third-party
cmake -G Ninja -S third_party/llvm-project/runtimes -B third_party/build-runtimes-arm64 \
    -DLLVM_ENABLE_RUNTIMES="libcxx;libcxxabi;libunwind" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0 \
    -DLIBCXXABI_USE_LLVM_UNWINDER=ON -DLIBCXX_HARDENING_MODE=none \
    -DLIBCXX_ENABLE_STATIC=OFF -DLIBCXXABI_ENABLE_STATIC=OFF -DLIBUNWIND_ENABLE_STATIC=OFF \
    -DLIBCXX_INCLUDE_TESTS=OFF -DLIBCXX_INCLUDE_BENCHMARKS=OFF \
    -DCMAKE_INSTALL_PREFIX=$PWD/runtime
ninja -C third_party/build-runtimes-arm64 install-cxx install-cxxabi install-unwind
```

a64run looks for them in `$A64RUN_RUNTIME`, then `../runtime/lib` next to the
binary, then `~/.a64run/runtime/lib` (a directory counts only if it holds
`libc++.1.dylib`). The app's references to `/usr/lib/libc++.1.dylib` and
friends are redirected there; with none found a64run warns once and the host's
libc++ is used.

## How it works

- **Loader** (`src/macho.c`): picks the arm64 slice of a universal binary and
  maps its segments. It applies chained fixups and classic dyld-info
  rebase/bind, follows the export trie (including re-exports), and resolves
  `@rpath`, `@executable_path` and `@loader_path`. arm64 dylibs (embedded
  frameworks, the runtime above) become guest images; system libraries stay
  native. Initializers run depth-first, every one of them in order (a large
  C++ library such as Noesis has hundreds of `__init_offsets` entries).
- **CPU** (`src/cpu.c`, `src/simd.c`): an AArch64 interpreter covering the
  integer, branch, load/store, atomic (LSE and exclusives), floating-point and
  most Advanced SIMD instructions, the AES/SHA1/SHA2/SHA3/SHA512/SM3/SM4
  crypto instructions, and the subset of SVE/SVE2 and SME/SME2 that real
  programs use (predicated and unpredicated integer arithmetic, SDOT/UDOT,
  WHILE*/PTRUE/PFALSE, permutes, contiguous loads and stores, SMSTART/SMSTOP,
  ZA LDR/STR/ZERO and the multi-vector dot, shift and clamp forms) at a 128-bit
  vector length. FEAT_SVE/SVE2/SME/SME2 are still reported as absent, since
  the sets are not complete; P, ZA and SVCR are not saved in signal frames.
  Guest memory is host memory, so pointers pass unchanged between guest code
  and native code.
- **JIT** (`src/jit.c`): by default guest code runs as x86-64 code translated
  one basic block at a time (up to 128 instructions, ending at a branch).
  - Each block is translated twice: a first pass counts how often each guest
    register is used and where NZCV is read; the second emits the code. The
    most used general registers (up to 9) live in host registers and the
    most used V registers (up to 11) in xmm5-xmm15 for the whole block: the
    block's entry loads them from the CPU struct (`rbx` holds it), every
    exit stores the ones the block writes, and a block that branches to its
    own start loops without leaving the host registers. Around a helper
    call they are stored and reloaded. A signal or fault inside the block
    writes the host registers back to the CPU struct (`jit_fix_pc` reads
    them from the signal context), except where the CPU struct is the
    current copy (block entry, helper calls), so a guest handler, longjmp or
    fault report sees the same registers as with the interpreter.
  - NZCV is stored (as bytes) only where something may read it: an
    instruction's flags are dropped when a later instruction in the block,
    or the code after a direct branch, sets them again before any read.
    Returns, indirect branches and calls into the interpreter count as
    reads. The host flags of a compare are used directly by a following
    `B.cond`/`CSEL`/`CCMP`, also across loads, stores and moves.
  - Translated natively: integer ALU, shifts, bitfields, conditional
    select/compare, multiply/divide (with arm divide-by-zero and overflow
    results), CLZ/REV, PC-relative addressing, all branches, GPR and SIMD
    loads/stores in every addressing mode (pairs, pre/post-index, register
    offset, literal), LDAR/STLR/LDAPR, CAS, and the LSE atomics LDADD, SWP,
    LDCLR, LDEOR and LDSET (`lock xadd`, `xchg` and `lock cmpxchg`). Barriers
    become a fence only where x86-64's ordering needs one.
  - Common FP/SIMD forms are translated natively too (SSE4.1/SSSE3, FMA3
    where present, checked with cpuid): FMOV, FABS/FNEG, FCSEL, vector
    logical ops, BSL/BIT/BIF, EXT, DUP/INS/UMOV/SMOV, MOVI/MVNI/ORR/BIC
    (immediate), integer vector ADD/SUB/MUL/MLA/MLS, compares, min/max,
    ADDP, ABS/NEG/NOT, shifts by immediate (with SSRA/USRA), the widening
    SADDL/UADDL/SADDW/UADDW/SSUBL/USUBL/SSUBW/USUBW/SMLAL/UMLAL/SMLSL/UMLSL/
    SMULL/UMULL (and the "2" forms), SXTL/UXTL/SSHLL/USHLL, XTN, ZIP1/ZIP2,
    TBL/TBX (1-4 registers), ADDV, UADDLV, CNT, LD1/ST1 (1-4 registers,
    one lane), LD1R and LD4 (all exact bit operations), and FP arithmetic
    (scalar and vector FADD/FSUB/FMUL/FDIV/FMAX/FMIN/FMAXNM/FMINNM, FNMUL,
    FMADD family and vector FMLA/FMLS with FMA3, FSQRT, FRINTN/P/M/Z/X/I,
    FCMP, SCVTF/UCVTF (also vector and fixed-point), FCVTZS (also vector),
    FCVT, FCVTL/FCVTN, by-element FMUL/FMLA/FMLS, FADDP, FCMxx). The host
    result is used only where it is bit-identical to the interpreter's:
    round to nearest with FZ and DN clear (checked once per run of FP
    instructions), no NaN or +-min-normal results (a NaN input always gives
    a NaN result, so inputs need no check; compares and min/max check their
    inputs), and only where the native attempt raises no exception flag
    that Arm would not. Anything else takes a slow path, out of line after
    the block, through the interpreter for that one instruction.
  - Everything else (other FP/SIMD instructions, exclusives, LDSMAX-style
    atomics, system instructions) calls the interpreter for that one
    instruction, so the JIT and the interpreter always agree.
  - Tiered: a block is translated the second time it is reached
    (`A64RUN_JIT_HOT=n` changes that; 0 translates on first sight). Code that
    runs once, such as start-up code, is interpreted, which is cheaper than
    translating it.
  - Blocks are chained: a direct branch jumps through an 8-byte slot that the
    dispatcher points at the target block once it exists. An indirect
    branch (BR, BLR, RET) first compares with the last target seen at that
    site (a cell outside the code, so a return to the usual caller is a
    compare and a well-predicted jump), then probes the block hash table
    inline. Translation is lazy and
    guarded by a lock (lookups are lock-free), so threads share one cache.
    Signals stay unblocked while translating (a handler that runs guest code
    on that thread interprets), and the lock is taken around `fork()` so a
    child never inherits it held. When the 768 MiB code cache is full, new
    code is interpreted.
  - A fault or signal inside translated code is mapped back to the guest pc
    of the instruction that was running (a per-block offset table), so guest
    signal handlers see the same context as with the interpreter. For a
    faulting load or store, the guest's signal context reports the pc of that
    instruction, as on real hardware.
  - Asynchronous signals (`pthread_kill`, `kill`, timers, `raise`, BRK) behave
    as on Darwin arm64: the guest handler sees the exact state at an
    instruction boundary (all registers, sp, pc, NZCV, V registers,
    FPSR/FPCR), and every change it makes to its ucontext takes effect when
    it returns, a new pc included (.NET's garbage collector suspends threads
    this way and updates the registers of the interrupted context). A signal
    that lands exactly on a boundary of translated code is delivered at once;
    one that lands elsewhere waits, with the other asynchronous signals
    blocked, for the next boundary: the interpreter and the dispatcher check
    for it between instructions, block entry and helper calls leave
    translated code for it, and translated code in between is single-stepped
    (EFLAGS.TF) to a boundary. A handler's changes are written to the CPU
    struct and the engine resumes from there. A signal arriving during a host
    (native) call is delivered at once with pc in native code, and changes to
    the context are not applied there (blocking calls still return EINTR).
    Handlers for faults (SIGSEGV, SIGBUS) run with their sa_mask applied; a
    signal waiting for a boundary when a fault happens goes back to the
    kernel, pending, and runs once the guest's mask allows it. A signal that
    reaches a thread after its CPU was freed at thread exit is dropped. See
    "Guest signal handlers" in `src/bridge.c`; `tests/async_ctx.c` and
    `tests/jit/sigctx.c` check this.
  - `A64RUN_NOJIT=1` (or `A64RUN_TRACE`) runs the plain interpreter;
    `A64RUN_JIT_STATS=1` (or `A64RUN_JITSTATS=1`) prints block and helper
    counts at exit, with the 40 most executed instruction classes that went
    through the interpreter (count, encoding, symbol).
    `A64RUN_JIT_STATS_LOG=file` writes the same report (120 classes) to
    that file every 10 seconds and at exit, for apps whose stderr is hidden
    (games started by a launcher). `A64RUN_JIT_DUMP=file`
    writes every block's x86-64 code as an assembler file at exit (assemble
    with `clang -c -arch x86_64` and read with `objdump -d`).
    `A64RUN_JIT_NOREGS=1` turns the register cache off and
    `A64RUN_JIT_NOVREGS=1` the V-register cache and the SSE4.1 forms (both
    for debugging).
- **Bridge** (`src/bridge.c`, `src/abi.c`, `src/hostcall.S`): imports are
  bound directly to the native x86_64 functions in macOS's own libraries.
  Jumping outside guest code becomes a native call.
  - Scalar arguments map register-for-register onto the x86_64 System V ABI.
  - Everything else is marshalled from a type signature (Objective-C type
    encoding): structs by value, homogeneous float aggregates (CGRect, CGPoint,
    NSRange), large struct results via x8, `va_list`, `_Complex`. C signatures
    come from `src/csigs.inc`, about 1000 SDK functions, generated by
    `tools/gen_csigs.py` from the SDK headers. Objective-C methods use the
    runtime's own method type encodings.
  - Plain scalar functions of libSystem, CoreFoundation, CoreGraphics,
    CoreText, IOKit, Security, ImageIO, CoreVideo, IOSurface and ColorSync
    (about 5500, in `src/csimple.inc`, also written by `tools/gen_csigs.py`),
    the ARC and Swift retain/release entry points and the `__*_chk` builtins
    get a *call plan* the first time they are bound (`abi_host_plan`,
    `set_plan`): which guest registers and arm64 stack slots (packed by
    natural alignment) go to which x86-64 registers and stack words, and how
    the result is extended. Only arguments declared as "any pointer" (`*`) are
    checked for guest code and blocks; pointers to plain data (`^i`,
    `^{__CFString=}`, `char *`) are passed as they are. A plan without stack
    words also gets a small generated entry stub that loads the argument
    registers straight from the CPU state (`a64_plan_entry` in `src/exc.m`
    catches native exceptions around it). Objective-C methods whose type
    encoding needs no marshalling take a similar short path, and
    `objc_msgSend` keeps a per-(class, selector, IMP) cache of the method's
    guest function and signature, calling a native IMP directly. Hand-written
    entries (`g_csimple_extra` in `src/csigs.c`) win over generated ones.
  - Direct host calls: a translated `BL`/`B` to an import stub (`adrp x16;
    ldr x16; br x16`) whose GOT slot holds a native function becomes a call
    from the translated block itself (the GOT value is compared at run time,
    so a rebound slot falls back to the stub). Calls through a function
    pointer to a native function that become hot get a *host thunk*: a
    translated entry for that native address. String, memory, malloc, ctype
    and libm functions on an allow-list (`g_pure_names`) are called with no
    bridge code at all (the FP environment is synced first for libm). Both
    are invalidated with the translation cache; `A64RUN_JIT_NODIRECT=1` and
    `A64RUN_JIT_NOTHUNKS=1` turn them off, and `A64RUN_HOST_STATS=1` (also
    printed with `A64RUN_JIT_STATS=1`) lists the most called host functions
    and which path each took (calls the JIT makes with no bridge code are not
    counted).
  - Each thread's CPU (and its 8 MiB guest stack) for native threads that
    call into guest code is freed when the thread exits.
  - Variadic functions: Apple arm64 passes all variable arguments on the
    stack. The printf, scanf and err families (narrow and wide), NSLog,
    `-stringWithFormat:` and friends, nil-terminated `arrayWithObjects:`-style
    lists, `open`, `fcntl` and `execl` are handled by format-aware code. Other
    variadic C functions get their variable arguments as integers.
  - Also handled: `setjmp`/`longjmp`, thread-local variables, `long double`
    (64-bit on arm64), `stat`/`dirent` `$INODE64` variants, and C++
    constructors and destructors returning `this`.
- **Callbacks**: guest function pointers handed to native code (comparators,
  thread entry points, IMPs, block invoke and copy/dispose helpers, `__block`
  helpers) get small generated x86_64 stubs that re-enter the interpreter, with
  signature-aware marshalling where the signature is known.
- **Objective-C** (`src/objc.c`): the guest's classes, metaclasses, ivars,
  properties, protocols, categories and selectors are registered with the
  native runtime. `objc_msgSend` to a guest method runs it directly in the
  interpreter, and messages to native methods are marshalled from the method's
  type encoding. `+load` runs, and ARC's `.cxx_destruct` works.
  - Classes are read in place (`objc_readClassPair`), as Swift classes are,
    so a class object keeps its guest address: clang addresses a class
    defined in the same image directly (`_OBJC_CLASS_$_X`, no classref), and
    that pointer must be the runtime's class. A class whose name the native
    runtime already has is copied and merged into the native one instead
    (`A64RUN_OBJC_COPY_CLASSES=1` copies every class, the old behaviour).
- **Exceptions** (`src/exc.m`): Objective-C and C++ exceptions unwind arm64
  frames with the guest libunwind, using a built-in `__objc_personality_v0`.
  Native exceptions (for example `NSRangeException` from Foundation) are
  caught at the call boundary and re-thrown inside the guest.

- **Swift** (`src/bridge.c`, `src/hostcall.S`, `src/macho.c`, `src/objc.c`):
  arm64 Swift code runs against the native x86_64 `libswiftCore` and overlays.
  Calls to native Swift functions map the swiftcc registers (x20 self to r13,
  x21 error to r12 and back, x22 async context to r14, x8 indirect result to
  rax) and take up to four integer and four vector results. Native code that
  calls guest code (witnesses, closures, value witnesses, async partial
  functions) either goes through a stub made for that pointer, or faults on
  the non-executable guest text and is redirected to the same trampoline. The
  convention is C, swiftcc or swifttailcc: async functions (whose callee pops
  its argument area) are the targets of the image's async function pointers
  (`...Tu`) and the functions whose own demangled type is `async` (a closure
  inside an async function is not). Unsignatured native calls get the first
  48 words of the guest stack as stack arguments. `withVaList`/`getVaList`
  work both inlined (the arm64 `__VaListBuilder` gets its own copy of the class
  metadata) and through the native stdlib (its x86_64 `va_list` is recognised
  and passed on as is). Swift classes are realized in place, and the
  image's `__swift5_protos`, `__swift5_proto` and `__swift5_types` sections are
  registered with the native runtime. `CommandLine.arguments` and
  `ProcessInfo.arguments` are the guest's.

- The guest sees an Apple silicon machine: 16 KB pages (`getpagesize`,
  `sysconf(_SC_PAGESIZE)`, `vm_page_size`; anonymous `mmap` and
  `vm_allocate` memory comes 16 KB-aligned in whole pages), the arm64
  `hw.optional.*` feature keys for what the emulator implements (LSE, CRC32,
  AES, SHA1/2/3/512, SM3, SM4, dot product, FP16, ...; `sysctlbyname`), and the 16-bit
  `SSLCipherSuite` of arm64 SecureTransport. `hw.machine` (`sysctl`,
  `sysctlbyname`) and `uname()` say `arm64`, and `hw.pagesize`,
  `hw.pagesize32`, `vm.pagesize` and `CTL_HW`/`HW_PAGESIZE` say 16384; the
  processor count, memory size and brand string are the host's. The generic
  timer (`CNTVCT_EL0`, `CNTPCT_EL0`) reads `mach_absolute_time()` and
  `CNTFRQ_EL0` is its rate (1 GHz on Intel Macs, as `hw.tbfrequency` says), so
  guest and native time stamps agree. A `.app`'s
  main bundle (`NSBundle.mainBundle`, `CFBundleGetMainBundle`) is the app,
  not a64run's directory: a64run starts itself once more with
  `CFProcessPath` set, which CoreFoundation reads while it initializes, and
  removes it before the guest's environment is built
  (`A64RUN_NO_BUNDLE_PATH=1` turns this off). File and shared-memory
  mappings are made at exactly their length inside a 16 KB-aligned range (a
  POSIX shared memory object cannot be mapped past its size).
- Compatibility guards: `CFStringGetCStringPtr`, `CFStringGetCString`,
  `CFStringGetCharactersPtr` and `CFStringGetLength` given something other
  than a CFString return no string (NULL, false with an empty buffer, NULL, 0)
  instead of reading it as one: IORegistry properties such as a PCI device's
  `model` are strings on Apple silicon but data on Intel Macs. A
  `pthread_cond_wait`/`pthread_cond_timedwait` that begins within 50 ms after
  a `pthread_cond_broadcast`/`signal` on the same condition variable, one the
  thread has not yet returned for, returns at once (a spurious wakeup, which
  POSIX allows): code that publishes "ready" and then waits once without a
  predicate loses that race natively only in a window of a few instructions,
  but under emulation the window is long enough to lose it often. Guest code remapped with
  `vm_remap` (.NET NativeAOT thunk pools) runs as guest code at its new
  address. While the JIT holds its lock, asynchronous signals wait, so a guest
  handler that blocks (a GC suspension) cannot deadlock a translating thread.

## Native host libraries

Games and apps often ship their own copies of common libraries (SDL, OpenAL,
Opus, Vorbis, libsodium). Run as arm64 code those are the slow part, and an
x86_64 build of the same library version has the same C ABI. So when a guest
image imports, or `dlopen`s, one of the mapped libraries, a64run loads an
x86_64 build from `~/.a64run/hostlibs/lib` (or `$A64RUN_HOSTLIBS_DIR/lib`)
instead of the arm64 copy, and calls it through the bridge like any native
library (`src/hostlibs.c`).

A library is mapped only if every check passes, otherwise the arm64 copy runs
as before:

- the version rule of its entry: `sdl3` (the host's SDL minor version must be at
  least the guest's; from `LC_ID_DYLIB`), `soname` (the number after the first
  `.` of the install name must match, e.g. `libsodium.26`), or `none`;
- every symbol the guest copy exports exists in the host build (or has an
  alias, e.g. Opus' `opus_encoder_ctl_nv` wrappers go to `opus_encoder_ctl`);
- the host file is x86_64. `"self"` as a host means the x86_64 slice of the
  guest's own universal file.

Built in: SDL3 (`libSDL3.dylib`, `libSDL3.0.dylib`), OpenAL Soft, Opus, Ogg,
Vorbis, VorbisFile, VorbisEnc and libsodium (its own x86_64 slice first, then
`libsodium.26.dylib`). `~/.a64run/hostlibs/map.json` overrides or extends it:

```json
{
  "enabled": true,
  "libs": {
    "libSDL3.dylib": "libSDL3.0.dylib",
    "libfoo.dylib": {"host": ["self", "libfoo.2.dylib"], "version": "soname",
                     "check_exports": true},
    "libopenal.dylib": false
  },
  "aliases": {"foo_old_name": "foo_new_name"}
}
```

A value is `false` (never map), `true` (the built-in entry), a host file name,
a list of candidates, or an object with `host`, `names` (other guest names for
the same entry), `version`, `check_exports` and `enabled`.
`A64RUN_HOSTLIBS=0` turns the mapping off; `A64RUN_HOSTLIBS=verbose` (or
`A64RUN_LOG=1`) prints each decision.

Calls into a mapped library use generated signatures, so they are right for
floats, structs by value, variadic functions and callbacks:
`tools/gen-hostlib-sigs.py` runs clang's JSON AST over the libraries' headers
and writes `src/hostsigs.inc` (committed; regenerate it after changing the
headers or the list). A callback parameter is encoded `^?<signature>`, so a
guest function passed there gets a stub with the right convention. `printf`-
and `scanf`-style functions (`SDL_Log`, `SDL_SetError`, `SDL_snprintf`,
`SDL_vsscanf`, ...) are formatted by a64run from the guest's arguments, and
`*GetProcAddress` results (`SDL_GL_GetProcAddress`, `alGetProcAddress`,
`alcGetProcAddress`, Vulkan) get the signature of the function asked for.

Guest `dlopen` goes through a64run as well: a path (or `@rpath`/`@loader_path`
name, or a leaf name found in `DYLD_LIBRARY_PATH`, the current directory or
`DYLD_FALLBACK_LIBRARY_PATH`) that is an arm64 file is loaded as a guest image
(after the host-library check), anything else natively. `dlsym` on a guest
image's handle searches its exports and dependencies; `RTLD_LOCAL` guest
images are left out of `dlsym(RTLD_DEFAULT, ...)`, and `dladdr` names guest
symbols. A full path to a mapped library's name in another directory is
loaded from that path, not mapped. `dlclose` on a mapped host library does
nothing (it stays loaded, as dyld keeps most libraries), and
`dlopen(..., RTLD_NOLOAD)` finds it after it was opened.

To add a library:

1. build it for x86_64 (same version, or a later ABI-compatible one) and put
   the dylib in `~/.a64run/hostlibs/lib` and its headers in
   `~/.a64run/hostlibs/include`;
2. add it to `LIBS` and `HEADERS` in `tools/gen-hostlib-sigs.py`, run
   `python3 tools/gen-hostlib-sigs.py`, and check the statistics at the top of
   `src/hostsigs.inc` (functions without a signature use the generic register
   mapping, which is right only for integer and pointer arguments);
3. add an entry to the built-in table in `src/hostlibs.c` (or to `map.json`);
4. add a test program to `tests/hostlibs/` (see below).

## Status

| Works | Doesn't yet |
|---|---|
| C programs: stdio, files, dirs, math, strings, qsort, setjmp, pthreads, atomics, `_Thread_local`, signals | Metal / OpenGL rendering |
| Swift: structs, enums, generics, protocols, classes, closures, errors, String, collections, Foundation, GCD, ObjC interop, async/await and actors, AppKit | 128-bit SIMD values passed in registers directly to native Swift functions (only the low 64 bits are carried); Swift macros/plugins and the `Observation` / `SwiftUI` stack are untested |
| C++17 with the arm64 libc++: strings, streams, containers, threads, exceptions, `<filesystem>`, `<regex>` | arm64e binaries; direct `svc` syscalls; self-modifying or run-time generated guest code (the JIT cache is not invalidated) |
| Foundation: strings, collections, NSValue, JSON, files, dates, NSLog, GCD, NSOperationQueue, timers, run loop, notifications, KVO/KVC, `@try/@catch/@finally` | Guest exceptions escaping into native frames (they abort with a message) |
| Objective-C classes, categories, protocols, ARC, weak references, swizzling, forwarding, NSCoding, blocks | Variadic C functions not in the handled list that take floating-point varargs |
| AppKit apps built in code: windows, custom `drawRect:`, Core Graphics, buttons with target/action, text fields, sliders, popups, table views, scroll views, menus, images, NSAlert | Nib/storyboard-heavy apps are untested |
| Universal and arm64-only binaries, `.app` bundles, `@rpath` dylibs | Less common FP/SIMD instructions are still interpreted one at a time inside translated code |

When it hits an instruction it doesn't know, it stops and prints the encoding
and image offset, which makes the gap easy to fill.

## Performance

Best of 5-7 runs (`tests/perf/run.sh`), Intel Core i7-9750H, load average
about 3.5 from other work. Interpreter numbers are from the same session with
`A64RUN_NOJIT=1` (best of 3). Times are seconds.

| benchmark | interpreter | JIT   | speed-up | native | JIT vs native |
|-----------|------------:|------:|---------:|-------:|--------------:|
| fib       | 1.180 | 0.085 |  13.9x | 0.019 | 4.5x |
| hash      | 1.761 | 0.050 |  35.2x | 0.029 | 1.7x |
| nbody     | 1.556 | 0.094 |  16.6x | 0.024 | 3.9x |
| sieve     | 1.549 | 0.067 |  23.1x | 0.059 | 1.1x |
| simdf     | 1.514 | 0.040 |  37.9x | 0.013 | 3.1x |
| sort      | 1.227 | 0.411 |   3.0x | 0.073 | 5.6x |
| strings   | 0.722 | 0.457 |   1.6x | 0.096 | 4.8x |
| threads   | 1.236 | 0.370 |   3.3x | 0.323 | 1.1x |
| cppmap    | 0.852 | 0.293 |   2.9x | 0.048 | 6.1x |
| objcmsg   | 0.533 | 0.301 |   1.8x | 0.033 | 9.1x |
| swiftwork | 0.771 | 0.300 |   2.6x | 0.042 | 7.1x |

The default sizes are short (native runs of 13-60 ms), so start-up and
translation weigh in; with larger inputs (steady state) hash runs at 1.7x
native, nbody at 1.8x, simdf at 3.3x, sieve at 1.0x and fib at about 5x
(fib is all calls and returns: each block entry and exit moves the cached
registers through the CPU struct). `sort` is bounded by the qsort
comparator (each native-to-guest call costs about 50 ns); `strings`,
`objcmsg`, `cppmap` and `swiftwork` spend most of their time crossing into
native libraries. See `tests/perf/BASELINE.md` for details and history.

## Tests

- `tests/*.c`, `tests/*.cpp`: C and C++ programs, run by `tests/run.sh`.
  `tests/a64run_compat.c` checks the Apple silicon view (`hw.machine`,
  `uname`, page size) and the compatibility guards above (CFString accessors
  on a CFData, a condition-variable wakeup just before the wait).
  `tests/many_inits.c` has 500 static initializers that must all run, in order.
- `tests/objc/`: Foundation, Objective-C runtime and two AppKit GUI apps.
  `tests/objc/build.sh` builds each for arm64 and, as a reference, for x86_64.
  `tests/objc/run.sh` runs the arm64 builds under a64run. The GUI apps open a
  window for about 3 seconds, check their own drawing pixels, and quit.
- `tests/swift/`: nineteen Swift programs, from hello-world to async/await,
  task groups, async sequences, C interop and `withVaList`, calls with many
  stack arguments, and AppKit. A `// FLAGS:` line adds compiler flags. `tests/swift/run.sh` builds each for arm64 and x86_64 and passes when
  the arm64 build under a64run prints the same output and exits with the same
  status as the native build (`SWIFTFLAGS=-Onone` to test debug builds). `make
  check` runs it when `swiftc` is installed. A64RUN_LOG=1 reports how many
  native calls into guest code went through the fault path, and where a guest
  trap (`brk`) happened. A trap compiled into guest code ends the process with
  SIGTRAP (exit 133) as on Apple silicon, where the x86_64 build gets SIGILL
  (132); the tests avoid such traps.
- `tests/perf/` (`make perf`, not part of `make check`): eleven benchmarks
  (recursion, sieve, sorting, hashing, double FP, vectorized loops, libc
  strings, C++ containers, objc_msgSend, Swift collections, pthreads), each
  built for arm64 and x86_64. `tests/perf/run.sh [name...]` prints the best
  of `RUNS` (3) times under a64run and natively, the slowdown, and checks the
  outputs match. `tests/perf/BASELINE.md` has the interpreter's numbers.
- `tests/jitfuzz/` (`make jitfuzz`, `JITFUZZ_ARGS="--seed 5 --count 20000"`):
  a differential fuzzer. It runs random AArch64 sequences (integer ALU and
  flags, bitfields, conditional ops, mul/div, loads/stores with every
  addressing mode, pairs, LSE atomics, CAS, LDAR/STLR, barriers, forward
  branches, FP/SIMD) through `cpu_run` twice from the same state, once with
  `g_nojit = 1` (interpreter) and once with `g_nojit = 0` (the JIT), and
  compares registers, flags, vector registers, FPSR and memory. `--repeat N`
  runs the JIT N times on each sequence, so later runs execute linked,
  already-translated blocks. See the comment at the top of `tests/jitfuzz/jitfuzz.c`.
  `tests/jitfuzz/check.sh` (part of `make check`, and what `make jitfuzz`
  runs without `JITFUZZ_ARGS`) runs a fixed set of seeds and options, plus the
  `--inject` self-test.
- `tests/hostlibs/` (part of `make check`; skipped when `~/.a64run/hostlibs`
  is absent): programs for libsodium, SDL3 (logging with float varargs,
  `SDL_SetError`, the string formatters, timers, threads, events, hints, IO
  streams including a custom interface, GUIDs by value), Opus (CTLs, encode and
  decode), Ogg/Vorbis (encode, page walk, `ov_open_callbacks`, seek) and OpenAL
  (a loopback device, `alBufferCallbackSOFT`). Each `dlopen`s its libraries by
  name and is built for arm64 and x86_64; the arm64 build under a64run, calling
  the native libraries, must print exactly what the native build prints. When
  the Hytale client is installed (`HL_APP_DIR` to use another app's
  `Contents/MacOS`), they also run against its bundled arm64 copies, emulated
  (`A64RUN_HOSTLIBS=0`) and mapped; lines starting with `#` (versions,
  floating-point hashes) are not compared there.
- `tests/jit_signals.c`: a fault inside a hot translated loop and a timer
  signal arriving in a tight translated loop must both report the
  interpreter's pc and registers to the guest handler.
- `tests/async_ctx.c` (also under `A64RUN_NOJIT=1`): handlers of asynchronous
  signals read and edit x, fp, lr, sp, pc, NZCV and V registers of hot loops
  (with loads and stores, SIMD, FP slow paths, helper instructions, chained
  blocks), redirect pc to a stub that returns to the interrupted pc, read
  NZCV right after ADDS/SUBS/FCMP, under a signal storm on many threads; and
  signal masks, nesting, SA_NODEFER, SA_RESETHAND, siglongjmp and EINTR.
  Also regressions: FPCR set by the guest or the handler survives a context
  edit, a loop whose NZCV is never read still gets its signals, two signals
  close together leave the mask as it was, async signals racing with NULL
  faults that the SIGSEGV handler redirects, and fork under SIGCHLD and a
  timer. `ASYNC_CTX_ONLY=n` runs only section n (9-13).
- `tests/jit/` (part of `make check`): system-level JIT regression tests, each
  run under the JIT and the interpreter; both must succeed and, where the
  output is deterministic, print the same thing. Signals landing in block
  exits and during host calls and callbacks (`sigexit`, `alarmcall`,
  `sigstorm`), faults and their reported pc (`faults`, `pairfault`,
  `systest`), deep native-to-guest nesting (`deepnest`, `deepblock`), thread
  exit with key destructors (`tsdexit`), C++ exceptions across threads
  (`cppexc`), concurrent translation (`transrace`), `fork()` during
  translation (`forkrace`), run-once code and a full code cache (`cold`,
  `A64RUN_JIT_CACHE_KB`), hash-table collisions (`collide`), control flow and
  atomics (`cflow`, `atomics`), an unallocated encoding (`unalloc`), and the
  register cache (`regcache`: a fault with dirty cached general and V
  registers, a signal handler checking registers at random points of a hot
  loop, longjmp out of a loop, interpreter helpers inside cached blocks).
  `tests/jit/run.sh [name...]` runs some of them; `tests/jit/micro.sh` times
  micro-benchmarks of the JIT's weak spots.

## License

MIT, see [LICENSE](LICENSE). The arm64 libc++, libc++abi and libunwind that the build fetches come from LLVM under the Apache License 2.0 with LLVM Exceptions.

## Opening ARM apps by double-click

`tools/install-auto-wrappers.sh` (run it again after rebuilding) sets up:

- **Wrappers.** For every app whose main executable is arm64-only (no x86_64
  slice; iOS/iPad apps are skipped), a small `<Name> (a64run).app` appears
  next to it, with the same icon. Double-click that one instead of the
  original. Folders that are scanned: `/Applications`, `~/Applications`,
  `~/Downloads` (each with one level of subfolders) and `~/Desktop`. If the
  app's folder isn't writable, the wrapper goes in `~/Applications/a64run/`.
  A LaunchAgent (`local.a64run.scan`) runs `tools/a64run-scan.sh` at login,
  when those folders change, and every 10 minutes. It refreshes wrappers
  when the app's icon or name changes, and removes wrappers whose app is gone.
  It only ever touches bundles it made (bundle id `local.a64run.*` plus a
  marker line in the wrapper's script). `tools/make-wrapper.sh App.app` makes
  one by hand.
- **Quick Action.** In Finder, right-click any `.app` and choose Quick
  Actions > Open with a64run. It works for apps in any folder.

Wrappers and the Quick Action run a copy of a64run in `~/.a64run/bin`. They
don't use `build/`, because macOS asks for consent before an app reads
`~/Documents`. An app kept on the Desktop or in Downloads makes macOS ask once,
the first time its wrapper opens it. Click Allow. The scanner runs as
"a64run Scanner", and macOS asks once whether it may read the Desktop and
Downloads folders. The scan waits for your answer. If you don't allow it,
only the other folders are scanned.

Logs: `~/Library/Logs/a64run/<Name>.log` for each app, and
`~/Library/Logs/a64run/scan.log` for what the scanner created or removed.

`tools/uninstall-auto-wrappers.sh` removes the LaunchAgent and the Quick
Action. Add `--remove-wrappers` to delete the wrappers and the `~/.a64run`
copy as well.
