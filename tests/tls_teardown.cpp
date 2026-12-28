// thread_local objects with destructors, and a pthread key destructor that sets its key again (more
// destructor rounds) and touches the thread_local after its destructor ran, so the object is made and
// destroyed again during thread teardown. A guest thread-local block must outlive the destructors of
// the objects in it (it is freed by a _tlv_atexit handler, as dyld frees native ones).
#include <pthread.h>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
static std::atomic<long> g_obj{0}, g_key{0}, g_ok{0};
static pthread_key_t key;
struct Obj {
    std::vector<std::string> v; long id = 0;
    Obj() { for (int i = 0; i < 20; i++) v.push_back(std::string(40, 'a' + i)); }
    ~Obj() { long s = 0; for (auto &x : v) s += x[3]; if (s == 20 * 97 + 190) g_ok++; g_obj++; }
};
static thread_local Obj tobj;
static void kd(void *p) {
    long n = (long)p; char b[512]; memset(b, (int)n, sizeof b);
    long s = 0; for (int i = 0; i < 512; i++) s += b[i];
    if (s == 512L * (signed char)n) g_key++;
    if (n < 3) pthread_setspecific(key, (void *)(n + 1));
    tobj.id += n;
}
static void *th(void *a) { tobj.id = (long)a; pthread_setspecific(key, (void *)1); if ((long)a % 3 == 0) pthread_exit(a); return a; }
int main() {
    pthread_key_create(&key, kd);
    int bad = 0;
    for (int r = 0; r < 100; r++) {
        pthread_t t[8];
        for (long i = 0; i < 8; i++) pthread_create(&t[i], 0, th, (void *)(r * 8 + i));
        for (int i = 0; i < 8; i++) { void *v; pthread_join(t[i], &v); if ((long)v != r * 8 + i) bad++; }
    }
    printf("bad=%d objects destroyed=%ld intact=%ld key destructor runs=%ld\n", bad, g_obj.load(), g_ok.load(), g_key.load());
    return bad || g_obj < 800 || g_ok != g_obj || g_key != 2400;
}
