// 01: print, string interpolation, basic arithmetic and formatting of numbers
let name = "a64run"
let n = 42
let pi = 3.14159
print("hello, world")
print("Hello from \(name): n=\(n) pi=\(pi) sum=\(Double(n) + pi)")
print("multiple", "items", 1, 2.5, true, separator: " | ")
print("no newline", terminator: "")
print(" ... done")
var total = 0
for i in 1...10 { total += i * i }
print("sum of squares 1..10 = \(total)")
print("Int.max = \(Int.max), Int8.min = \(Int8.min), UInt64.max = \(UInt64.max)")
print("float \(Float(1) / 3), double \(1.0 / 3), neg \(-0.0), inf \(Double.infinity), nan \(Double.nan)")
print("big \(1e300 * 10), small \(5e-324), rounding \(0.1 + 0.2)")
let s = "abc" + String(123) + String(repeating: "-", count: 3)
print(s, s.count, s.uppercased())
print(String(255, radix: 16), String(-255, radix: 2), Int("777", radix: 8)!)
debugPrint("debug", 1, [1, 2])
// the guest's own arguments, not a64run's
let argv = CommandLine.arguments
print(argv.count, CommandLine.argc, argv.first.map { $0.hasSuffix(".arm64") || $0.hasSuffix(".x86_64") }!)
