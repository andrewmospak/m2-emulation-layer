// C++: std::map, std::unordered_map, std::string, std::vector, std::sort.
#include <cstdio>
#include <cstdlib>
#include <map>
#include <unordered_map>
#include <string>
#include <vector>
#include <algorithm>
int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 60000;
    std::map<std::string, int> m;
    std::unordered_map<int, std::string> u;
    std::vector<std::string> v;
    unsigned x = 1;
    for (int i = 0; i < n; i++) {
        x = x * 1664525u + 1013904223u;
        std::string k = "key" + std::to_string(x % (n / 2 + 1));
        m[k] += i & 7;
        u[(int)(x % 50000)] = k + "/" + std::to_string(i);
        if (!(i % 8)) v.push_back(k);
    }
    std::sort(v.begin(), v.end());
    unsigned long h = 0;
    for (auto &p : m) h = h * 31 + p.second + p.first.size();
    for (auto &s : v) h = h * 7 + s[s.size() - 1];
    size_t ulen = 0; for (int i = 0; i < 50000; i += 3) { auto it = u.find(i); if (it != u.end()) ulen += it->second.size(); }
    printf("map=%zu umap=%zu vec=%zu h=%lx ulen=%zu\n", m.size(), u.size(), v.size(), h, ulen);
    return 0;
}
