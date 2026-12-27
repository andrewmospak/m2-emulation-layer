// FLAGS: -parse-as-library
struct Countdown: AsyncSequence { typealias Element = Int; let from: Int
  struct AsyncIterator: AsyncIteratorProtocol { var n: Int; mutating func next() async -> Int? { if n < 0 { return nil }; defer { n -= 1 }; await Task.yield(); return n } }
  func makeAsyncIterator() -> AsyncIterator { AsyncIterator(n: from) } }
@main struct M { static func main() async {
  for await i in Countdown(from: 3) { print("cd", i) }
  let doubled = Countdown(from: 5).map { $0 * 2 }.filter { $0 % 4 == 0 }
  var arr = [Int](); for await x in doubled { arr.append(x) }; print(arr)
  print(await Countdown(from: 10).reduce(0, +), await Countdown(from: 4).contains(2), await Countdown(from: 4).first { $0 < 2 } as Any)
  let (stream, cont) = AsyncStream<String>.makeStream()
  Task { for i in 0..<5 { cont.yield("s\(i)"); try? await Task.sleep(nanoseconds: 1_000_000) }; cont.finish() }
  for await s in stream { print(s) }
  let ts = AsyncThrowingStream<Int, Error> { c in Task { c.yield(1); c.yield(2); c.finish(throwing: CancellationError()) } }
  do { for try await v in ts { print("ts", v) } } catch { print("stream error", type(of: error)) }
  var it = Countdown(from: 1).makeAsyncIterator(); print(await it.next() as Any, await it.next() as Any, await it.next() as Any)
  let buffered = AsyncStream(Int.self, bufferingPolicy: .bufferingNewest(2)) { c in for i in 0..<10 { c.yield(i) }; c.finish() }
  var b = [Int](); for await v in buffered { b.append(v) }; print(b)
}}
