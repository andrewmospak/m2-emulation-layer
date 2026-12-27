// fork() while other threads are translating; each child then runs code nobody has translated yet.
// A child that hangs means a lock (translation, stubs, call sites, TLV) was held at fork time.
#include <pthread.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <signal.h>
#include <unistd.h>
#include <sys/wait.h>
#include FUNCS

static volatile int go;
static void *th(void *a) { int t = (int)(intptr_t)a; uint64_t s = t; while (!go) { } for (int i = 0; i < N / 2; i++) s = tab[(i * 4 + t) % (N / 2)](s); return (void *)(uintptr_t)s; }
int main(void) {
    int hangs = 0, bad = 0, forks = 0;
    for (int round = 0; round < 20; round++) {
        pthread_t t[4]; go = 0;
        for (int i = 0; i < 4; i++) pthread_create(&t[i], NULL, th, (void *)(intptr_t)i);
        go = 1;
        for (int k = 0; k < 3; k++) {
            pid_t p = fork();
            if (p == 0) { uint64_t s = 0; for (int i = N / 2 + round * 3 + k; i < N; i += 7) s = tab[i](s); _exit((int)(s & 1) + 10); }
            forks++;
            int st = 0, w = 0;
            for (int ms = 0; ms < 5000 && !(w = waitpid(p, &st, WNOHANG)); ms++) usleep(1000);
            if (!w) { hangs++; kill(p, SIGKILL); waitpid(p, &st, 0); }
            else if (!WIFEXITED(st) || WEXITSTATUS(st) < 10) bad++;
        }
        for (int i = 0; i < 4; i++) pthread_join(t[i], NULL);
    }
    printf("%s forks %d hangs %d bad %d\n", hangs || bad ? "FAIL" : "ok", forks, hangs, bad);
    return hangs || bad;
}
