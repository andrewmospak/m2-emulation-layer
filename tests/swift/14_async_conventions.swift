// Synchronous code whose mangled name mentions an async type (the enclosing
// function, a parameter) must still be called with swiftcc, not swifttailcc.
func runner(_ op: () async -> Int) -> [Int] { [5, 2, 9].sorted { $0 > $1 } }   // closure inside a sync func taking an async param
print(runner { 1 })
func local() async -> [String] {
  struct P: Hashable, Comparable { let v: Int; static func < (a: P, b: P) -> Bool { a.v < b.v } }
  let s: Set<P> = [P(v: 3), P(v: 1), P(v: 3)]
  return s.sorted().map { "\($0.v)" } + [P(v: 9), P(v: 4)].sorted().map { String($0.v) } }
print(await local())
func nested() async -> Int { let xs = [1, 2, 3, 4]; return xs.filter { x in [x].contains { $0 % 2 == 0 } }.count }
print(await nested())
struct S { func doit(_ f: @escaping () async -> Void) -> String { ["b", "a"].sorted { $0 < $1 }.joined() } }
print(S().doit { })
func cont() async -> String { await withCheckedContinuation { (k: CheckedContinuation<String, Never>) in k.resume(returning: "cont") } }
print(await cont())
func ucont() async -> Int { await withUnsafeContinuation { (k: UnsafeContinuation<Int, Never>) in k.resume(returning: 5) } }
print(await ucont())
func g() async -> [Int] { let xs = [3, 1, 2]; return xs.map { $0 * 10 }.sorted { $0 > $1 } }
print(await g())
func h() async -> Int { [1, 2, 3].reduce(0) { $0 + $1 } }
print(await h())
