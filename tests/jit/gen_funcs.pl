#!/usr/bin/perl
# gen_funcs.pl N [loops] > funcs.inc: N distinct small functions f0..f(N-1) and a table `tab` of them.
# Used by the translation-race, fork and cold-code tests (each function needs its own translation).
# With loops, each function runs its body 1..5 times (a loop the JIT links to itself).
my $n = shift || 1500; my $loops = shift || 0;
print "#include <stdint.h>\ntypedef uint64_t (*F)(uint64_t);\n#define N $n\n";
for my $i (0..$n-1) {
    my ($k, $m, $s, $b) = ((($i * 506952113) % 4294967296), 2 * $i + 1, $i % 7 + 1, 1 << ($i % 8));
    my $body = "x = (x ^ ${k}u) * ${m}u + (x >> $s); if (x & $b) x += $i; else x -= " . 3 * $i . ";";
    $body = "for (int k = 0; k < " . ($i % 5 + 1) . "; k++) { $body }" if $loops;
    print "__attribute__((noinline)) uint64_t f$i(uint64_t x) { $body return x; }\n";
}
print "static F tab[] = {", join(",", map {"f$_"} 0..$n-1), "};\n";
