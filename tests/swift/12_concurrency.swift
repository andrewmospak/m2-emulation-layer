// 12: async/await + Task + actors
actor BankAccount {
    private(set) var balance: Int = 0
    var history: [String] = []
    func deposit(_ amount: Int) { balance += amount; history.append("+\(amount)") }
    func withdraw(_ amount: Int) throws -> Int { guard amount <= balance else { throw BankError.insufficient(balance) }; balance -= amount; return balance }
}
enum BankError: Error { case insufficient(Int) }
func slowDouble(_ x: Int) async -> Int { try? await Task.sleep(nanoseconds: 1_000_000); return x * 2 }
func fetchAll(_ xs: [Int]) async -> [Int] {
    await withTaskGroup(of: (Int, Int).self) { group in
        for (i, x) in xs.enumerated() { group.addTask { (i, await slowDouble(x)) } }
        var out = [Int](repeating: 0, count: xs.count)
        for await (i, v) in group { out[i] = v }
        return out
    }
}
func throwingWork(_ fail: Bool) async throws -> String { if fail { throw BankError.insufficient(-1) }; return "worked" }
struct Ticker: AsyncSequence { typealias Element = Int; let n: Int
    struct AsyncIterator: AsyncIteratorProtocol { var i = 0; let n: Int; mutating func next() async -> Int? { guard i < n else { return nil }; i += 1; return i } }
    func makeAsyncIterator() -> AsyncIterator { AsyncIterator(n: n) } }
@MainActor func onMain() -> String { "main actor ok" }

let account = BankAccount()
await account.deposit(100)
await withTaskGroup(of: Void.self) { g in for i in 1...10 { g.addTask { await account.deposit(i) } } }
print("balance", await account.balance)
do { print("after withdraw", try await account.withdraw(55)); _ = try await account.withdraw(1000) } catch { print("error", error) }
print(await account.history.count)
print(await slowDouble(21))
let (a, b) = (await slowDouble(1), await slowDouble(2)); print(a + b)
async let x = slowDouble(10)
async let y = slowDouble(20)
print("async let", await x + y)
print(await fetchAll([1, 2, 3, 4, 5]))
let t = Task { () -> Int in var s = 0; for i in 1...100 { s += i }; return s }
print("task", await t.value)
let failing = Task { try await throwingWork(true) }
do { _ = try await failing.value } catch { print("task failed", error) }
print(try await throwingWork(false))
var collected: [Int] = []
for await v in Ticker(n: 4) { collected.append(v) }
print(collected)
let stream = AsyncStream<Int> { cont in for i in 0..<3 { cont.yield(i * 10) }; cont.finish() }
var sv: [Int] = []; for await v in stream { sv.append(v) }; print(sv)
let cancelled = Task { () -> Bool in try? await Task.sleep(nanoseconds: 1_000_000_000); return Task.isCancelled }
cancelled.cancel(); print("cancelled", await cancelled.value)
print(await onMain())
let detached = Task.detached(priority: .low) { await slowDouble(50) }; print(await detached.value)
let r = await withCheckedContinuation { (c: CheckedContinuation<String, Never>) in c.resume(returning: "continued") }
print(r)
