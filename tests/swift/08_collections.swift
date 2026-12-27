// 08: collections (Array/Dictionary/Set ops, sorting, lazy)
var a = [5, 3, 9, 1, 7]
a.append(4); a.insert(0, at: 0); a += [8, 8]; a.remove(at: 1); a.removeLast()
print(a, a.count, a.isEmpty, a.first!, a.last!, a.firstIndex(of: 9)!, a.lastIndex(of: 8)!)
a.sort(); print(a, a.reversed() as [Int], Array(a[2..<5]), a.binarySearchish(7))
var rng = DeterministicRNG(seed: 7); a.swapAt(0, 1); a.shuffle(using: &rng); a.sort(by: >); print(a)
print(Array(repeating: "x", count: 3), Array(0..<5), Array(stride(from: 10, to: 0, by: -3)), [Int](unsafeUninitializedCapacity: 3) { b, n in for i in 0..<3 { b[i] = i * i }; n = 3 })
var m = [[Int]](repeating: [0, 0], count: 2); m[1][0] = 5; print(m)
var d: [String: Int] = ["one": 1, "two": 2, "three": 3]
d["four"] = 4; d["one"] = nil; d.updateValue(22, forKey: "two")
print(d.count, d["two"]!, d["zzz"] as Any, d.keys.sorted(), d.values.sorted(), d.sorted { $0.value < $1.value }.map(\.key))
print(d.filter { $0.value > 3 }.keys.sorted(), d.mapValues { $0 * 10 }.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" })
let grouped = Dictionary(grouping: ["apple", "avocado", "banana", "blueberry", "cherry"], by: { $0.first! })
print(grouped.keys.sorted(), grouped["b"]!.sorted())
let merged = d.merging(["two": 200, "five": 5]) { old, new in old + new }
print(merged.sorted { $0.key < $1.key }.map { "\($0.key):\($0.value)" })
let fromPairs = Dictionary(uniqueKeysWithValues: zip(["x", "y"], [1, 2])); print(fromPairs["y"]!)
var s1: Set = [1, 2, 3, 4], s2: Set = [3, 4, 5]
print(s1.union(s2).sorted(), s1.intersection(s2).sorted(), s1.subtracting(s2).sorted(), s1.symmetricDifference(s2).sorted(), s1.isSuperset(of: [1, 2]))
s1.insert(10); s1.remove(1); print(s1.sorted(), s1.contains(10), Set("hello").sorted())
struct P: Hashable, Comparable { var x: Int, y: Int; static func < (a: P, b: P) -> Bool { (a.x, a.y) < (b.x, b.y) } }
let ps: Set<P> = [P(x: 1, y: 2), P(x: 0, y: 5), P(x: 1, y: 2)]
print(ps.count, ps.sorted(), ps.min()!)
let people = [("Ann", 31), ("Bob", 25), ("Cid", 31), ("Dee", 22)]
print(people.sorted { $0.1 != $1.1 ? $0.1 > $1.1 : $0.0 < $1.0 }.map(\.0))
let big = Array(1...100_000)
let lazySum = big.lazy.filter { $0 % 3 == 0 }.map { $0 * 2 }.prefix(5)
print(Array(lazySum), big.lazy.compactMap { $0 % 50_000 == 0 ? $0 : nil }.first!)
var evaluated = 0
let lz = (1...10).lazy.map { x -> Int in evaluated += 1; return x * x }
print(lz[lz.index(lz.startIndex, offsetBy: 3)], evaluated)
print(big.reduce(0, +), big.filter { $0 % 1000 == 0 }.count, big.sorted(by: >).prefix(3), big.shuffled(using: &rng).sorted() == big)
let strs = (0..<2000).map { "item\($0 * 7919 % 2000)" }
print(strs.sorted().prefix(3), Set(strs).count, Dictionary(strs.map { ($0, 1) }, uniquingKeysWith: +).count)
var cs = ContiguousArray<Double>([1.5, 2.5]); cs.append(contentsOf: [3.5]); print(cs, cs.reduce(0, +))
let slice = a[1...3]; print(slice, slice.startIndex, Array(slice))
print([1, 2, 3].elementsEqual([1, 2, 3]), [3, 1].lexicographicallyPrecedes([3, 2]), Array([1, 2, 3, 4].chunked(2)))
var dd: [Int: [String]] = [:]; for (i, w) in ["a", "b", "c", "d"].enumerated() { dd[i % 2, default: []].append(w) }; print(dd.sorted { $0.key < $1.key }.map(\.value))
print(Array(zip([1, 2, 3], ["a", "b", "c"]).map { "\($0)\($1)" }), [3, 1, 2].sorted().reversed().map { $0 })
struct DeterministicRNG: RandomNumberGenerator { var state: UInt64; init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 { state = state &* 6364136223846793005 &+ 1442695040888963407; return state } }
extension Array where Element: Comparable { func binarySearchish(_ v: Element) -> Int? { var lo = 0, hi = count - 1; while lo <= hi { let mid = (lo + hi) / 2; if self[mid] == v { return mid }; if self[mid] < v { lo = mid + 1 } else { hi = mid - 1 } }; return nil } }
extension Array { func chunked(_ n: Int) -> [[Element]] { stride(from: 0, to: count, by: n).map { Array(self[$0..<Swift.min($0 + n, count)]) } } }
