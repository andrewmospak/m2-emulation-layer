CC      ?= clang
CFLAGS  ?= -O2 -g
CFLAGS  += -std=gnu11 -Wall -Wno-unused-function -mcx16 -arch x86_64
SRC      = src/main.c src/cpu.c src/jit.c src/simd.c src/bridge.c src/macho.c src/abi.c src/objc.c src/csigs.c src/hostlibs.c src/exec.c src/exc.m src/hostcall.S
LDLIBS   = -lobjc -framework Foundation -framework CoreFoundation

TESTS    = $(patsubst tests/%.c,build/tests/%,$(wildcard tests/*.c)) \
           $(patsubst tests/%.cpp,build/tests/%,$(wildcard tests/*.cpp))

all: build/a64run

build/a64run: $(SRC) src/a64.h $(wildcard src/csigs.inc src/hostsigs.inc src/csimple.inc src/glsigs.inc)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDLIBS)

# Test programs are cross-compiled for arm64 (Apple silicon).
build/tests/%: tests/%.c
	@mkdir -p build/tests
	clang -arch arm64 -O2 -o $@ $< -lm $(TLIBS)

build/tests/gl_args: TLIBS = -framework OpenGL
build/tests/call_edge: TLIBS = -framework CoreFoundation

build/tests/%: tests/%.cpp
	@mkdir -p build/tests
	clang++ -arch arm64 -O2 -std=c++17 -o $@ $<

tests: $(TESTS)

objc-tests:
	@./tests/objc/build.sh

check: build/a64run build/jitfuzz tests objc-tests
	@./tests/run.sh
	@./tests/objc/run.sh
	@./tests/jit/run.sh
	@./tests/jitfuzz/check.sh
	@./tests/hostlibs/run.sh
	@if command -v swiftc >/dev/null 2>&1; then ./tests/swift/run.sh; else echo "swift tests skipped (no swiftc)"; fi

# Benchmarks (not part of check): tests/perf/run.sh [name...], RUNS=n, A64RUN_NOJIT=1 passes through
perf: build/a64run
	@./tests/perf/run.sh $(PERF)

# Differential fuzzer: interpreter (g_nojit=1) against the normal engine (g_nojit=0)
build/jitfuzz: tests/jitfuzz/jitfuzz.c $(filter-out src/main.c,$(SRC)) src/a64.h $(wildcard src/csigs.inc src/hostsigs.inc src/csimple.inc src/glsigs.inc)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ tests/jitfuzz/jitfuzz.c $(filter-out src/main.c,$(SRC)) $(LDLIBS)

# make jitfuzz: the fixed-seed set make check runs; JITFUZZ_ARGS="--seed 9 --count 100000 ..." runs that instead
jitfuzz: build/jitfuzz
	@if [ -n "$(JITFUZZ_ARGS)" ]; then ./build/jitfuzz $(JITFUZZ_ARGS); else ./tests/jitfuzz/check.sh; fi

install: build/a64run
	install -m 755 build/a64run /usr/local/bin/a64run

clean:
	rm -rf build

.PHONY: objc-tests all tests check install clean perf jitfuzz
