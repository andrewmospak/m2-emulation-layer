#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <regex>
#include <unordered_map>
#include <optional>
#include <variant>
#include <thread>
#include <chrono>
#include <cstdio>
static int fails = 0, dtors = 0;
#define CHECK(c, m) do { if (!(c)) { fails++; std::cout << "FAIL " << __LINE__ << ": " << m << "\n"; } } while (0)
struct Guard { ~Guard() { dtors++; } };
struct MyErr : std::exception { int code; MyErr(int c) : code(c) {} const char *what() const noexcept override { return "myerr"; } };
[[gnu::noinline]] static void deep(int n) { Guard g; if (n == 0) throw std::runtime_error("deep failure"); deep(n - 1); }
[[gnu::noinline]] static int thrower(int v) { if (v > 2) throw MyErr(v); return v; }
int main() {
    try { deep(5); CHECK(false, "no throw"); } catch (const std::runtime_error &e) { CHECK(std::string(e.what()) == "deep failure", e.what()); }
    CHECK(dtors == 6, "dtors " << dtors);
    try { thrower(7); } catch (const std::exception &e) { CHECK(dynamic_cast<const MyErr *>(&e) && static_cast<const MyErr &>(e).code == 7, "MyErr"); }
    try { try { throw 42; } catch (int x) { CHECK(x == 42, "int"); throw; } } catch (int y) { CHECK(y == 42, "rethrow"); }
    try { throw std::string("str"); } catch (...) { CHECK(true, ""); }
    try { (void)std::stoi("not a number"); CHECK(false, "stoi"); } catch (const std::invalid_argument &) {}
    try { std::vector<int> v(3); (void)v.at(10); CHECK(false, "at"); } catch (const std::out_of_range &) {}
    try { std::optional<int> o; (void)o.value(); CHECK(false, "optional"); } catch (const std::bad_optional_access &) {}
    try { std::variant<int, std::string> var = 3; (void)std::get<std::string>(var); CHECK(false, "variant"); } catch (const std::bad_variant_access &) {}
    std::exception_ptr ep; try { throw std::logic_error("saved"); } catch (...) { ep = std::current_exception(); }
    try { std::rethrow_exception(ep); } catch (const std::logic_error &e) { CHECK(std::string(e.what()) == "saved", "exception_ptr"); }
    std::thread t([] { try { throw MyErr(1); } catch (const MyErr &e) { CHECK(e.code == 1, "thread exc"); } }); t.join();
    // file streams & filesystem
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / "a64run_fs_test";
    fs::remove_all(dir); fs::create_directories(dir / "sub");
    { std::ofstream f(dir / "a.txt"); f << "alpha\nbeta\n" << 123 << "\n"; }
    { std::ifstream f(dir / "a.txt"); std::string l1, l2; int n; f >> l1 >> l2 >> n; CHECK(l1 == "alpha" && l2 == "beta" && n == 123, "ifstream"); }
    int entries = 0; for (auto &e : fs::directory_iterator(dir)) { (void)e; entries++; }
    CHECK(entries == 2 && fs::file_size(dir / "a.txt") == 15, "filesystem " << entries);
    try { (void)fs::file_size(dir / "missing"); CHECK(false, "fs throw"); } catch (const fs::filesystem_error &) {}
    fs::remove_all(dir);
    std::regex re(R"((\w+)@(\w+)\.com)"); std::smatch m; std::string mail = "contact: bob@example.com!";
    CHECK(std::regex_search(mail, m, re) && m[1] == "bob" && m[2] == "example", "regex");
    std::unordered_map<std::string, std::shared_ptr<int>> um; for (int i = 0; i < 100; i++) um["k" + std::to_string(i)] = std::make_shared<int>(i * i);
    CHECK(*um["k9"] == 81 && um.size() == 100, "unordered_map");
    auto t0 = std::chrono::steady_clock::now(); std::this_thread::sleep_for(std::chrono::milliseconds(20));
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count(); CHECK(ms >= 15 && ms < 2000, "chrono " << ms);
    std::ostringstream os; os.precision(3); os << std::fixed << 3.14159 << " " << std::hex << 255; CHECK(os.str() == "3.142 ff", os.str());
    std::cout << (fails ? "FAILED" : "ALL PASSED") << ": " << fails << " failure(s)" << std::endl;
    return fails;
}
