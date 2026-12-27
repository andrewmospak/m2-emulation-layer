// Signal storm: another thread sends SIGUSR1 to the main thread as fast as it can while the main
// thread runs translated code that makes host calls (BR x16 out of __stubs) and callbacks (qsort
// comparator returning to the host). Any wrong control flow shows as a bad checksum or a crash.
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static volatile long g_sigs;
static volatile int g_stop;
static pthread_t g_main;
static void on_usr1(int s) { (void)s; g_sigs++; }

static void *storm(void *arg) {
    (void)arg;
    while (!g_stop) pthread_kill(g_main, SIGUSR1);
    return NULL;
}
static int cmp(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
__attribute__((noinline)) static long leaf(long a) { return a * 3 + 1; }

int main(int argc, char **argv) {
    long iters = argc > 1 ? atol(argv[1]) : 2000000;
    int mode = argc > 2 ? atoi(argv[2]) : 3;   // bit 0: host calls, bit 1: qsort callbacks
    signal(SIGUSR1, on_usr1);
    g_main = pthread_self();
    pthread_t t; pthread_create(&t, NULL, storm, NULL);
    volatile char buf[32]; for (int i = 0; i < 31; i++) buf[i] = 'a'; buf[31] = 0;
    long sum = 0, bad = 0;
    int arr[16];
    for (long i = 0; i < iters; i++) {
        if (mode & 1) {
            buf[i & 15] = 0;
            sum += (long)strlen((const char *)buf);      // host call through a stub
            buf[i & 15] = 'a';
        } else sum += i & 15;
        sum += leaf(i & 1023);
        if ((mode & 2) && (i & 63) == 0) {                             // callbacks returning to the host
            for (int k = 0; k < 16; k++) arr[k] = (int)((i * 7919 + k * 104729) % 1000);
            qsort(arr, 16, sizeof arr[0], cmp);
            for (int k = 1; k < 16; k++) if (arr[k - 1] > arr[k]) bad++;
        }
    }
    g_stop = 1; pthread_join(t, NULL);
    long expect = 0;
    for (long i = 0; i < iters; i++) expect += (i & 15) + (i & 1023) * 3 + 1;
    printf("sum %s (%ld vs %ld), unsorted %ld, signals>0 %d\n", sum == expect ? "ok" : "BAD", sum, expect, bad, g_sigs > 0);
    return sum != expect || bad;
}
