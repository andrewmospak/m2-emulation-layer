// 02: structs, enums with payloads, generics, optionals
struct Point: Equatable, CustomStringConvertible {
    var x: Double, y: Double
    var description: String { "(\(x), \(y))" }
    static func + (a: Point, b: Point) -> Point { Point(x: a.x + b.x, y: a.y + b.y) }
    mutating func scale(_ k: Double) { x *= k; y *= k }
}
struct Rect { var origin: Point; var size: (w: Double, h: Double); var label: String }
enum Shape {
    case circle(center: Point, radius: Double)
    case rect(Rect)
    case polygon([Point])
    case empty
    var area: Double {
        switch self {
        case .circle(_, let r): return 3.0 * r * r
        case .rect(let r): return r.size.w * r.size.h
        case .polygon(let pts): return Double(pts.count)
        case .empty: return 0
        }
    }
}
enum Token: Equatable { case num(Int), word(String), op(Character), end }
indirect enum Expr { case lit(Int); case add(Expr, Expr); case mul(Expr, Expr)
    func eval() -> Int { switch self { case .lit(let v): return v; case .add(let a, let b): return a.eval() + b.eval(); case .mul(let a, let b): return a.eval() * b.eval() } } }
struct Stack<T> {
    private var items: [T] = []
    mutating func push(_ t: T) { items.append(t) }
    mutating func pop() -> T? { items.popLast() }
    var top: T? { items.last }
    var count: Int { items.count }
}
func maxOf<T: Comparable>(_ a: T, _ b: T) -> T { a > b ? a : b }
func pair<A, B>(_ a: A, _ b: B) -> (A, B) { (a, b) }
struct Big { var a, b, c, d, e, f: Int; var s: String }   // returned indirectly
func makeBig(_ k: Int) -> Big { Big(a: k, b: k + 1, c: k + 2, d: k + 3, e: k + 4, f: k + 5, s: "big\(k)") }

var p = Point(x: 1, y: 2)
p.scale(3)
print(p, p + Point(x: 0.5, y: -1), p == Point(x: 3, y: 6))
let shapes: [Shape] = [.circle(center: p, radius: 2), .rect(Rect(origin: p, size: (4, 5), label: "r")), .polygon([p, p, p]), .empty]
for s in shapes { print(s.area, terminator: " ") }
print()
print(shapes[1])
let toks: [Token] = [.num(3), .op("+"), .word("x"), .end]
print(toks, toks.contains(.word("x")), toks.firstIndex(of: .op("+"))!)
print(Expr.add(.lit(2), .mul(.lit(3), .lit(4))).eval())
var st = Stack<String>()
for w in ["a", "b", "c"] { st.push(w) }
print(st.pop()!, st.top ?? "nil", st.count)
var ist = Stack<Point>(); ist.push(p); print(ist.top!)
print(maxOf(3, 9), maxOf("pear", "apple"), maxOf(2.5, -1.0))
print(pair(1, "one"), pair(Point(x: 0, y: 0), [1, 2]))
let b = makeBig(10); print(b.a, b.f, b.s)
var opt: Int? = nil
print(opt ?? -1, opt.map { $0 * 2 } as Any)
opt = 21
print(opt!, opt.map { $0 * 2 }!, opt.flatMap { $0 > 20 ? "big" : nil } ?? "small")
if let v = opt, v > 10 { print("bound", v) }
let nested: Int?? = .some(nil)
print(nested as Any, nested == nil, (nested ?? 0) == nil)
let strs = ["1", "x", "3"].compactMap(Int.init)
print(strs)
let t = (1, "two", 3.0)
print(t.0, t.1, t.2, t)
