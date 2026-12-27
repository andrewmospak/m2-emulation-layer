// 11: ObjC interop (NSObject subclass, @objc methods, selectors, KVO)
import Foundation
import CoreGraphics
@objc protocol Greeting { func greet(_ name: String) -> String; @objc optional func farewell() -> String }
class Greeter: NSObject, Greeting {
    @objc dynamic var count: Int = 0
    @objc var title: String = "Mr"
    func greet(_ name: String) -> String { count += 1; return "Hello, \(title) \(name)" }
    @objc func add(_ a: Int, to b: Int) -> Int { a + b }
    @objc func describeRect(_ r: NSRect) -> String { "\(r.origin.x),\(r.origin.y) \(r.size.width)x\(r.size.height)" }
    @objc func makeRect() -> NSRect { NSRect(x: 1, y: 2, width: 3, height: 4) }
    @objc class func factory() -> Greeter { let g = Greeter(); g.title = "Dr"; return g }
    override var description: String { "<Greeter count=\(count)>" }
    override func isEqual(_ object: Any?) -> Bool { (object as? Greeter)?.title == title }
    override var hash: Int { title.hashValue }
    deinit { print("Greeter deinit") }
}
class Polite: Greeter { override func greet(_ name: String) -> String { "Kindly, " + super.greet(name) }; func farewell() -> String { "bye" } }
class Observer: NSObject {
    var seen: [String] = []
    override func observeValue(forKeyPath keyPath: String?, of object: Any?, change: [NSKeyValueChangeKey: Any]?, context: UnsafeMutableRawPointer?) {
        seen.append("\(keyPath!): \(change?[.oldKey] ?? "nil") -> \(change?[.newKey] ?? "nil")")
    }
}
@objcMembers class Model: NSObject { dynamic var name = "a"; dynamic var value = 0.5 }

do {
    let g = Greeter()
    print(g.greet("Smith"), g.count, g.description)
    let sel = #selector(Greeter.add(_:to:))
    print(g.responds(to: sel), g.responds(to: Selector(("nonexistent"))), NSStringFromSelector(sel))
    let r = g.perform(#selector(Greeter.greet(_:)), with: "Jones")!.takeUnretainedValue() as! String
    print(r, g.count)
    print(g.value(forKey: "title")!, g.value(forKey: "count")!)
    g.setValue("Prof", forKey: "title"); print(g.title)
    print(g.describeRect(g.makeRect()), g.makeRect().size.width)
    let f = Greeter.factory(); print(f.title, f.isEqual(Greeter.factory()), f == g, NSStringFromClass(type(of: f)))
    let p: Greeting = Polite(); print(p.greet("X"), p.farewell?() ?? "none", (g as Greeting).farewell?() ?? "none")
    print(g.conforms(to: Greeting.self), Polite.isSubclass(of: Greeter.self), Polite().isKind(of: Greeter.self), g.isMember(of: Polite.self))
    let obs = Observer()
    let m = Model()
    m.addObserver(obs, forKeyPath: "name", options: [.old, .new], context: nil)
    m.addObserver(obs, forKeyPath: "value", options: [.new], context: nil)
    m.name = "b"; m.value = 2.5; m.setValue("c", forKey: "name")
    m.removeObserver(obs, forKeyPath: "name"); m.removeObserver(obs, forKeyPath: "value")
    m.name = "unobserved"
    print(obs.seen)
    var tokens: [NSKeyValueObservation] = []
    var swiftSeen: [Int] = []
    tokens.append(g.observe(\.count, options: [.new]) { _, ch in swiftSeen.append(ch.newValue!) })
    _ = g.greet("a"); _ = g.greet("b")
    tokens.removeAll()
    _ = g.greet("c")
    print(swiftSeen)
    let arr = NSMutableArray(); arr.add(g); arr.add(Polite())
    print(arr.count, (arr[1] as AnyObject).greet("Arr"))
    let sorted = (["pear", "Apple", "fig"] as NSArray).sortedArray(using: #selector(NSString.caseInsensitiveCompare(_:)))
    print(sorted)
    let nsstr = "bridged" as NSString; print(nsstr.uppercased, (nsstr as String) + "!", NSString(format: "%@-%d", "fmt", 5))
    NotificationCenter.default.addObserver(forName: Notification.Name("ping"), object: nil, queue: nil) { n in print("notified", n.userInfo?["v"] as? Int ?? -1) }
    NotificationCenter.default.post(name: Notification.Name("ping"), object: nil, userInfo: ["v": 3])
    print(String(cString: class_getName(Greeter.self)), Greeter.instancesRespond(to: #selector(Greeter.greet(_:))))
}
print("end")
