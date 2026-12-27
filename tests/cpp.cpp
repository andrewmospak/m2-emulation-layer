#include <iostream>
#include <vector>
#include <string>
#include <map>
#include <algorithm>
#include <memory>
#include <sstream>
#include <functional>
#include <thread>
#include <mutex>
#include <numeric>
struct Shape { virtual ~Shape() = default; virtual double area() const = 0; virtual std::string name() const = 0; };
struct Circle : Shape { double r; Circle(double r) : r(r) {} double area() const override { return 3.14159 * r * r; } std::string name() const override { return "circle"; } };
struct Rect : Shape { double w, h; Rect(double w, double h) : w(w), h(h) {} double area() const override { return w * h; } std::string name() const override { return "rect"; } };
static int global_ctor = 0;
struct Init { Init() { global_ctor = 42; } } init_obj;
int main() {
    int fails = 0;
    std::vector<std::unique_ptr<Shape>> shapes;
    shapes.push_back(std::make_unique<Circle>(2.0));
    shapes.push_back(std::make_unique<Rect>(3, 4));
    double total = 0; for (auto &s : shapes) total += s->area();
    if (total < 24.56 || total > 24.57) { fails++; std::cout << "FAIL area " << total << "\n"; }
    std::map<std::string, int> wc; std::istringstream in("the quick brown fox jumps over the lazy dog the end");
    std::string w; while (in >> w) wc[w]++;
    if (wc["the"] != 3) { fails++; std::cout << "FAIL map\n"; }
    std::vector<int> v(1000); std::iota(v.begin(), v.end(), 0);
    std::sort(v.begin(), v.end(), [](int a, int b) { return a > b; });
    if (v[0] != 999 || std::accumulate(v.begin(), v.end(), 0L) != 499500) { fails++; std::cout << "FAIL sort\n"; }
    std::function<int(int)> fact = [&](int n) { return n <= 1 ? 1 : n * fact(n - 1); };
    if (fact(10) != 3628800) { fails++; std::cout << "FAIL lambda\n"; }
    if (global_ctor != 42) { fails++; std::cout << "FAIL static ctor\n"; }
    std::mutex m; long shared = 0; std::vector<std::thread> ts;
    for (int i = 0; i < 4; i++) ts.emplace_back([&] { for (int k = 0; k < 1000; k++) { std::lock_guard<std::mutex> g(m); shared++; } });
    for (auto &t : ts) t.join();
    if (shared != 4000) { fails++; std::cout << "FAIL threads " << shared << "\n"; }
    std::string s = "abc"; s += std::to_string(123) + shapes[1]->name();
    if (s != "abc123rect") { fails++; std::cout << "FAIL string " << s << "\n"; }
    std::cout << (fails ? "FAILED" : "ALL PASSED") << ": " << fails << " failure(s)" << std::endl;
    return fails;
}
