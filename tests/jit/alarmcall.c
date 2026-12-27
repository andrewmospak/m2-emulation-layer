// SIGALRM every 1 ms (Go's SIGURG preemption is in the same range) while the loop makes host calls.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
static volatile long ticks;
static void on_alrm(int s) { (void)s; ticks++; }
int main(int argc, char **argv) {
    long iters = argc > 1 ? atol(argv[1]) : 30000000;
    signal(SIGALRM, on_alrm);
    struct itimerval it = { { 0, 1000 }, { 0, 1000 } };
    setitimer(ITIMER_REAL, &it, NULL);
    volatile char buf[32]; memset((char *)buf, 'a', 31); buf[31] = 0;
    long sum = 0, expect = 0;
    for (long i = 0; i < iters; i++) { buf[i & 15] = 0; sum += (long)strlen((const char *)buf); buf[i & 15] = 'a'; expect += i & 15; }
    printf("%s ticks %ld\n", sum == expect ? "ok" : "BAD", ticks);
    return sum != expect;
}
