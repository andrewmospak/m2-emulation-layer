// Deeper C++ exception cases through translated frames.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <atomic>

struct Guard { static std::atomic<long> live; Guard() { live++; } ~Guard() { live--; } };
std::atomic<long> Guard::live{0};

__attribute__((noinline)) long deep(int n, long acc) {
    Guard g;
    if (n == 0) throw std::runtime_error("bottom " + std::to_string(acc));
    long r = deep(n - 1, acc * 3 + n);
    return r + 1;   // never reached
}
__attribute__((noinline)) int rethrower(int n) {
    try { deep(n, 1); } catch (std::exception &e) { Guard g; throw; }
    return 0;
}
struct Custom { int code; double d; };
__attribute__((noinline)) void thrower_custom(int i) { if (i % 3 == 0) throw Custom{i, i * 0.5}; if (i % 3 == 1) throw i; throw std::string("s") + std::to_string(i); }

static int ITERS = 3000;
static long work(int tid) {
    long score = 0;
    for (int i = 0; i < ITERS; i++) {
        try { rethrower(20 + (i % 30)); } catch (std::runtime_error &e) { if (!strncmp(e.what(), "bottom ", 7)) score++; }
        try { thrower_custom(i + tid); }
        catch (Custom &c) { score += (c.code == i + tid && c.d == (i + tid) * 0.5); }
        catch (int v) { score += v == i + tid; }
        catch (std::string &s) { score += s == "s" + std::to_string(i + tid); }
        std::function<void()> f = [&] { if (i & 1) throw std::out_of_range("x"); };
        try { f(); score++; } catch (std::logic_error &) { score++; }
        try {
            try { throw std::invalid_argument("inner"); }
            catch (...) { try { throw 5; } catch (int) { } throw; }
        } catch (std::invalid_argument &) { score++; }
    }
    return score;
}

int main(int argc, char **argv) {
    if (argc > 1) ITERS = atoi(argv[1]);
    long one = work(0);
    std::vector<std::thread> ts; std::vector<long> r(8);
    for (int t = 0; t < 8; t++) ts.emplace_back([t, &r] { r[t] = work(t); });
    for (auto &t : ts) t.join();
    int bad = one != ITERS * 4;
    for (int t = 0; t < 8; t++) bad += r[t] != ITERS * 4;
    printf("%s one=%ld live=%ld\n", bad ? "FAIL" : "ok", one, Guard::live.load());
    return bad || Guard::live.load() != 0;
}
