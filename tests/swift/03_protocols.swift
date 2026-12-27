// 03: protocols, existentials, extensions, generics with constraints
protocol Animal { var name: String { get }; func sound() -> String; mutating func rename(_ n: String) }
extension Animal { func describe() -> String { "\(name) says \(sound())" } }
struct Dog: Animal { var name: String; func sound() -> String { "woof" }; mutating func rename(_ n: String) { name = n } }
struct Cat: Animal { var name: String; var lives = 9; func sound() -> String { "meow" }; mutating func rename(_ n: String) { name = "cat " + n } }
protocol Container { associatedtype Item; var items: [Item] { get }; func first() -> Item? }
extension Container { func first() -> Item? { items.first }; var size: Int { items.count } }
struct IntBox: Container { var items: [Int] }
struct Wrapper<T>: Container { var items: [T] }
extension Wrapper where T: Numeric { var total: T { items.reduce(0, +) } }
extension Int { var squared: Int { self * self }; func times(_ f: () -> Void) { for _ in 0..<self { f() } } }
extension String { func shout() -> String { uppercased() + "!" } }
protocol Shape { func area() -> Double }
struct Sq: Shape { var s: Double; func area() -> Double { s * s } }
struct Circ: Shape { var r: Double; func area() -> Double { 3 * r * r } }
func totalArea(_ shapes: [any Shape]) -> Double { shapes.reduce(0) { $0 + $1.area() } }
func largest<S: Sequence>(_ s: S) -> S.Element? where S.Element: Comparable { s.max() }
func describeAll<T: Animal>(_ xs: [T]) -> [String] { xs.map { $0.describe() } }
func sumAll<C: Collection>(_ c: C) -> Int where C.Element == Int { c.reduce(0, +) }
protocol Greeter { func greet() -> String }
extension Greeter { func greet() -> String { "hello from default" } }
struct Quiet: Greeter {}
struct Loud: Greeter { func greet() -> String { "HELLO" } }
struct Pair<A: Hashable, B: Hashable>: Hashable { var a: A; var b: B }
protocol P1 { func p1() -> Int }
protocol P2 { func p2() -> Int }
struct Both: P1, P2 { func p1() -> Int { 1 }; func p2() -> Int { 2 } }
func useBoth(_ x: any P1 & P2) -> Int { x.p1() + x.p2() }
func opaque() -> some Shape { Sq(s: 5) }

var animals: [any Animal] = [Dog(name: "Rex"), Cat(name: "Tom")]
for a in animals { print(a.describe()) }
animals[1].rename("Felix")
print(animals[1].name, animals.map { $0.sound() })
print(describeAll([Dog(name: "A"), Dog(name: "B")]))
let ib = IntBox(items: [5, 6]); print(ib.first()!, ib.size)
let w = Wrapper(items: [1.5, 2.5]); print(w.total, w.first()!, Wrapper(items: ["x"]).size)
print(7.squared, "hi".shout())
var cnt = 0; 3.times { cnt += 1 }; print("times", cnt)
let shapes: [any Shape] = [Sq(s: 2), Circ(r: 1), Sq(s: 3)]
print(totalArea(shapes), opaque().area())
print(largest([3, 9, 2])!, largest(["b", "z", "a"])!, sumAll([1, 2, 3]), sumAll(Set([4])))
let gs: [any Greeter] = [Quiet(), Loud()]; print(gs.map { $0.greet() })
let ps: Set<Pair<Int, String>> = [Pair(a: 1, b: "x"), Pair(a: 1, b: "x"), Pair(a: 2, b: "y")]
print(ps.count, ps.contains(Pair(a: 2, b: "y")))
print(useBoth(Both()))
let anyVals: [Any] = [1, "s", 2.5, Dog(name: "D"), [1, 2], Optional<Int>.none as Any]
for v in anyVals {
    switch v {
    case let i as Int: print("int", i)
    case let s as String: print("string", s)
    case let d as Double: print("double", d)
    case let a as any Animal: print("animal", a.name)
    default: print("other", type(of: v))
    }
}
print((Dog(name: "Q") as Any) is any Animal, (5 as Any) is any Animal, type(of: shapes[1]))
