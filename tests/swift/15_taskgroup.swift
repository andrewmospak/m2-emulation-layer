// FLAGS: -parse-as-library
func work(_ i: Int) async -> Int { try? await Task.sleep(nanoseconds: UInt64((5 - i % 5) * 1_000_000)); return i * i }
struct Boom: Error { let i: Int }
func thrower(_ i: Int) async throws -> Int { if i == 3 { throw Boom(i: i) }; return i }
@main struct M { static func main() async {
  let s = await withTaskGroup(of: Int.self) { g in for i in 0..<20 { g.addTask { await work(i) } }; var t = 0; for await v in g { t += v }; return t }
  print("sum", s)
  let all = await withTaskGroup(of: (Int, String).self, returning: [String].self) { g in for i in 0..<5 { g.addTask { (i, "r\(i)") } }; var r = [(Int,String)](); for await x in g { r.append(x) }; return r.sorted { $0.0 < $1.0 }.map { $0.1 } }
  print(all)
  do { _ = try await withThrowingTaskGroup(of: Int.self) { g in for i in 0..<6 { g.addTask { try await thrower(i) } }; var t = 0; for try await v in g { t += v }; return t } } catch let e as Boom { print("caught Boom", e.i) } catch { print("other") }
  let t = Task { () -> Int in var n = 0; for i in 0..<1000 { if Task.isCancelled { return -1 }; n += i; await Task.yield() }; return n }
  print(await t.value)
  let c = Task { () -> Bool in try? await Task.sleep(nanoseconds: 2_000_000_000); return Task.isCancelled }; c.cancel(); print("cancelled:", await c.value)
  async let a = work(2); async let b = work(3); let (x, y) = await (a, b); print(x, y)
  let r = await withDiscardingTaskGroupCompat(); print(r)
  let v = await withCheckedContinuation { (k: CheckedContinuation<String, Never>) in DispatchQueueish.run { k.resume(returning: "cont") } }; print(v)
  do { let _: Int = try await withCheckedThrowingContinuation { k in k.resume(throwing: Boom(i: 9)) } } catch { print("thrown", (error as! Boom).i) }
  print(await TaskLocalTest.run())
}}
func withDiscardingTaskGroupCompat() async -> Int { await withTaskGroup(of: Void.self) { g in let box = Box(); for _ in 0..<10 { g.addTask { await box.inc() } }; await g.waitForAll(); return await box.n } }
actor Box { var n = 0; func inc() { n += 1 } }
import Dispatch
enum DispatchQueueish { static func run(_ f: @escaping @Sendable () -> Void) { DispatchQueue.global().asyncAfter(deadline: .now() + 0.01, execute: f) } }
enum TaskLocalTest { @TaskLocal static var tag = "none"
  static func run() async -> String { await $tag.withValue("outer") { let inner = await Task { tag }.value; let det = await Task.detached { tag }.value; return "\(tag) \(inner) \(det)" } } }
