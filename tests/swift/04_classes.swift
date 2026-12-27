// 04: classes, inheritance, deinit/ARC, weak/unowned
var log: [String] = []
class Vehicle {
    let name: String
    var wheels: Int { 0 }
    init(name: String) { self.name = name; log.append("init \(name)") }
    func describe() -> String { "\(name) with \(wheels) wheels" }
    class func kind() -> String { "vehicle" }
    deinit { log.append("deinit \(name)") }
}
class Car: Vehicle {
    var speed = 0
    override var wheels: Int { 4 }
    override func describe() -> String { super.describe() + " at \(speed) km/h" }
    override class func kind() -> String { "car" }
    func accelerate(by d: Int) -> Self { speed += d; return self }
}
final class SportsCar: Car { override func describe() -> String { "fast " + super.describe() } }
class Node {
    var value: Int
    var children: [Node] = []
    weak var parent: Node?
    init(_ v: Int) { value = v }
    func add(_ c: Node) { children.append(c); c.parent = self }
    deinit { log.append("node \(value) freed") }
}
class Owner { var pet: Pet?; let id: Int; init(id: Int) { self.id = id }; deinit { log.append("owner \(id) freed") } }
class Pet { unowned let owner: Owner; init(owner: Owner) { self.owner = owner }; deinit { log.append("pet freed") } }
class Counter { private(set) var count = 0; func inc() { count += 1 }; static var instances = 0; init() { Counter.instances += 1 } }
class Base { func who() -> String { "base" } }
class Mid: Base { override func who() -> String { "mid>" + super.who() } }
class Leaf: Mid { override func who() -> String { "leaf>" + super.who() } }
class Shape { var area: Double { 0 } }
class Square: Shape { let s: Double; init(_ s: Double) { self.s = s }; override var area: Double { s * s } }
class Generic<T> { var items: [T] = []; func add(_ t: T) { items.append(t) }; deinit { log.append("generic freed \(items.count)") } }

do {
    let c = Car(name: "Beetle")
    print(c.accelerate(by: 30).accelerate(by: 20).describe())
    let v: Vehicle = SportsCar(name: "GT")
    print(v.describe(), type(of: v).kind(), v is Car, v is SportsCar, (v as? Car)?.speed ?? -1)
    let vs: [Vehicle] = [c, v, Vehicle(name: "Cart")]
    print(vs.map { $0.wheels }, vs.map { String(describing: type(of: $0)) })
}
print(log); log.removeAll()
do {
    let root = Node(1); let kid = Node(2); root.add(kid); kid.add(Node(3))
    print(kid.parent?.value ?? -1, kid.children[0].parent?.value ?? -1, root.parent == nil)
    weak var w = kid
    print(w != nil)
}
print(log.sorted()); log.removeAll()
var weakRef: Node?
do { let n = Node(9); weakRef = n; print(weakRef?.value ?? -1) }
weak var gone: Node? = { Node(10) }()
print(gone == nil, weakRef?.value ?? -1)
weakRef = nil
print(log); log.removeAll()
do { let o = Owner(id: 7); o.pet = Pet(owner: o); print(o.pet!.owner.id) }
print(log); log.removeAll()
let cnt = Counter(); for _ in 0..<5 { cnt.inc() }; _ = Counter()
print(cnt.count, Counter.instances)
print(Leaf().who(), [Square(2), Shape(), Square(3)].map { $0.area })
let a = Counter(), b = a, d = Counter()
print(a === b, a === d, ObjectIdentifier(a) == ObjectIdentifier(b))
print(isKnownUniquelyReferenced(&weakRef))
do { let g = Generic<String>(); g.add("x"); g.add("y"); let gi = Generic<Int>(); gi.add(1); print(g.items, gi.items) }
print(log)
