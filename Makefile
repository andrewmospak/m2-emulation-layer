CC      ?= clang
CFLAGS  ?= -O2 -g
CFLAGS  += -std=gnu11 -Wall -Wno-unused-function -mcx16 -arch x86_64
SRC      = src/main.c src/cpu.c src/simd.c src/bridge.c src/macho.c src/abi.c src/objc.c src/csigs.c src/exec.c src/exc.m src/hostcall.S
LDLIBS   = -lobjc -framework Foundation -framework CoreFoundation

TESTS    = $(patsubst tests/%.c,build/tests/%,$(wildcard tests/*.c)) \
           $(patsubst tests/%.cpp,build/tests/%,$(wildcard tests/*.cpp))

all: build/a64run

build/a64run: $(SRC) src/a64.h $(wildcard src/csigs.inc)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDLIBS)

# Test programs are cross-compiled for arm64 (Apple silicon).
build/tests/%: tests/%.c
	@mkdir -p build/tests
	clang -arch arm64 -O2 -o $@ $< -lm

build/tests/%: tests/%.cpp
	@mkdir -p build/tests
	clang++ -arch arm64 -O2 -std=c++17 -o $@ $<

tests: $(TESTS)

objc-tests:
	@./tests/objc/build.sh

check: build/a64run tests objc-tests
	@./tests/run.sh
	@./tests/objc/run.sh
	@if command -v swiftc >/dev/null 2>&1; then ./tests/swift/run.sh; else echo "swift tests skipped (no swiftc)"; fi

install: build/a64run
	install -m 755 build/a64run /usr/local/bin/a64run

clean:
	rm -rf build

.PHONY: objc-tests all tests check install clean
