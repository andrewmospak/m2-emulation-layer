// 05: closures (escaping, capturing), higher-order functions
func makeCounter() -> () -> Int { var c = 0; return { c += 1; return c } }
func makeAdder(_ n: Int) -> (Int) -> Int { { $0 + n } }
func compose<A, B, C>(_ f: @escaping (A) -> B, _ g: @escaping (B) -> C) -> (A) -> C { { g(f($0)) } }
func apply(_ times: Int, _ f: (Int) -> Int, to x: Int) -> Int { var v = x; for _ in 0..<times { v = f(v) }; return v }
var handlers: [() -> String] = []
func register(_ h: @escaping () -> String) { handlers.append(h) }
class Box { var v = 0; lazy var doubler: () -> Int = { [unowned self] in self.v * 2 }; deinit { print("box freed") } }
struct Matrix { var rows: [[Int]]; func map(_ f: (Int) -> Int) -> Matrix { Matrix(rows: rows.map { $0.map(f) }) } }
func memoize<T: Hashable, R>(_ f: @escaping (T) -> R) -> (T) -> R { var cache: [T: R] = [:]; return { x in if let r = cache[x] { return r }; let r = f(x); cache[x] = r; return r } }

let c1 = makeCounter(), c2 = makeCounter()
print(c1(), c1(), c1(), c2())
let add5 = makeAdder(5), times3: (Int) -> Int = { $0 * 3 }
print(add5(10), compose(add5, times3)(1), compose(times3, { "v=\($0)" })(7))
print(apply(4, { $0 * 2 }, to: 1), apply(3, add5, to: 0))
for i in 1...3 { register { "handler \(i)" } }
var captured = "before"
register { captured }
captured = "after"
print(handlers.map { $0() })
let nums = [5, 3, 8, 1, 9, 2]
print(nums.map { $0 * $0 }, nums.filter { $0 % 2 == 1 }, nums.reduce(0, +), nums.reduce(into: [Int]()) { $0.insert($1, at: 0) })
print(nums.sorted(), nums.sorted(by: >), nums.sorted { ($0 % 3, $0) < ($1 % 3, $1) })
print(nums.first { $0 > 6 }!, nums.allSatisfy { $0 > 0 }, nums.contains { $0 == 8 }, nums.min()!, nums.max(by: { $0 % 5 < $1 % 5 })!)
print(nums.enumerated().map { "\($0):\($1)" }.joined(separator: ","), zip(nums, nums.dropFirst()).map(-))
print([[1, 2], [3], []].flatMap { $0 }, ["a", "bb", "ccc"].map(\.count), [1, 2, 3].map(String.init))
print(Array(nums.prefix { $0 != 1 }), nums.split(separator: 1), { var c = nums; let p = c.partition(by: { $0 > 4 }); return (p, c[..<p].sorted(), c[p...].sorted()) }())
do { let b = Box(); b.v = 21; print(b.doubler()) }
print(Matrix(rows: [[1, 2], [3, 4]]).map { $0 * 10 }.rows)
var calls = 0
let slowSquare = memoize { (x: Int) -> Int in calls += 1; return x * x }
print(slowSquare(4), slowSquare(4), slowSquare(5), calls)
var fib: ((Int) -> Int)!
fib = { n in n < 2 ? n : fib(n - 1) + fib(n - 2) }
print(fib(20))
let ops: [String: (Double, Double) -> Double] = ["+": (+), "-": (-), "*": (*), "/": (/)]
print(ops.keys.sorted().map { "\($0)\(ops[$0]!(8, 2))" })
func runLater(_ f: @escaping () -> Void) -> () -> Void { return { print("running later"); f() } }
let later = runLater { print("inner ran") }; later()
let sum = { (xs: Int...) in xs.reduce(0, +) }
print(sum(1, 2, 3))
