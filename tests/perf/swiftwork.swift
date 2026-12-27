// Swift: Dictionary, String, Array, closures and generics.
let n = CommandLine.arguments.count > 1 ? Int(CommandLine.arguments[1])! : 150000
var dict: [String: Int] = [:]
var arr: [Int] = []
var x: UInt32 = 7
for i in 0..<n {
    x = x &* 1664525 &+ 1013904223
    let k = "k\(x % 5000)"
    dict[k, default: 0] += i & 15
    arr.append(Int(x >> 8))
}
arr.sort()
let evens = arr.filter { $0 & 1 == 0 }.map { $0 / 2 }
var s = ""
for i in stride(from: 0, to: min(arr.count, 3000), by: 1) { s += String(arr[i] % 10) }
var h = 0
for key in dict.keys.sorted() { h = h &* 31 &+ dict[key]! &+ key.utf8.count }
print("dict=\(dict.count) evens=\(evens.count) strlen=\(s.count) h=\(h) first=\(arr.first!) last=\(arr.last!)")
