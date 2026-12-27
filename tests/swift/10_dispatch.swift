// 10: Dispatch (queues, groups)
import Dispatch
import Foundation
let serial = DispatchQueue(label: "test.serial")
var order: [Int] = []
for i in 0..<5 { serial.async { order.append(i) } }
serial.sync { order.append(99) }
print(order)
let group = DispatchGroup()
let concurrent = DispatchQueue(label: "test.concurrent", attributes: .concurrent)
let lock = NSLock()
var total = 0
for i in 1...100 {
    concurrent.async(group: group) { lock.lock(); total += i; lock.unlock() }
}
group.wait()
print("total", total)
var results = [Int](repeating: 0, count: 8)
results.withUnsafeMutableBufferPointer { buf in
    DispatchQueue.concurrentPerform(iterations: 8) { i in buf[i] = i * i }
}
print(results)
let g2 = DispatchGroup()
var notified = false
g2.enter()
DispatchQueue.global().async { Thread.sleep(forTimeInterval: 0.01); g2.leave() }
let sem = DispatchSemaphore(value: 0)
g2.notify(queue: .global()) { notified = true; sem.signal() }
sem.wait()
print("notified", notified)
let barrierQ = DispatchQueue(label: "test.barrier", attributes: .concurrent)
var shared: [String] = []
for i in 0..<3 { barrierQ.async(flags: .barrier) { shared.append("w\(i)") } }
barrierQ.sync(flags: .barrier) { shared.append("end") }
print(shared)
let s2 = DispatchSemaphore(value: 0)
DispatchQueue.global().asyncAfter(deadline: .now() + 0.02) { print("after delay"); s2.signal() }
s2.wait()
let r = serial.sync { () -> String in "sync result \(Thread.isMainThread)" }
print(r)
var item: DispatchWorkItem!
item = DispatchWorkItem { print("work item ran, cancelled:", item.isCancelled) }
serial.async(execute: item); item.wait()
let cancelled = DispatchWorkItem { print("should not run") }; cancelled.cancel(); serial.async(execute: cancelled); serial.sync {}
print("cancelled", cancelled.isCancelled)
final class Counter: @unchecked Sendable { private let q = DispatchQueue(label: "counter"); private var v = 0
    func inc() { q.sync { v += 1 } }; var value: Int { q.sync { v } } }
let ctr = Counter()
DispatchQueue.concurrentPerform(iterations: 200) { _ in ctr.inc() }
print("counter", ctr.value)
DispatchQueue.main.async { print("main queue block"); exit(0) }
dispatchMain()
