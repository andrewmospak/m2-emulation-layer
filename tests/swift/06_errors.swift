// 06: errors (throws/try/catch, Result)
enum ParseError: Error, CustomStringConvertible { case empty; case bad(String, at: Int); var description: String { switch self { case .empty: return "empty"; case .bad(let s, let i): return "bad \(s)@\(i)" } } }
struct Failure: Error { let code: Int }
func parse(_ s: String) throws -> Int {
    if s.isEmpty { throw ParseError.empty }
    guard let v = Int(s) else { throw ParseError.bad(s, at: 0) }
    if v < 0 { throw Failure(code: v) }
    return v
}
func sumAll(_ xs: [String]) throws -> Int { try xs.reduce(0) { $0 + (try parse($1)) } }
func rethrowing(_ f: () throws -> Int) rethrows -> Int { try f() * 2 }
class Resource { let n: String; init(_ n: String) { self.n = n }; deinit { print("release \(n)") } }
func withCleanup(_ s: String) throws -> Int { let r = Resource(s); defer { print("defer \(r.n)") }; return try parse(s) }
func typed() throws(ParseError) -> Int { throw .bad("typed", at: 3) }

for input in ["12", "", "abc", "-5"] {
    do { print("ok", try parse(input)) }
    catch ParseError.empty { print("caught empty") }
    catch let ParseError.bad(s, at: i) { print("caught bad", s, i) }
    catch let f as Failure { print("caught failure", f.code) }
    catch { print("other", error) }
}
print(try? parse("7") as Any, try? parse("x") as Any, (try? parse("8")) ?? 0)
do { print(try sumAll(["1", "2", "3"])); print(try sumAll(["1", "oops"])) } catch { print("sum failed:", error) }
print(try! rethrowing { 21 })
do { _ = try rethrowing { try parse("") } } catch { print("rethrown:", error) }
do { _ = try withCleanup("5"); _ = try withCleanup("z") } catch { print("cleanup error:", error) }
do { _ = try typed() } catch { print("typed:", error, error.description) }
let results: [Result<Int, Error>] = ["4", "q", ""].map { s in Result { try parse(s) } }
for r in results {
    switch r { case .success(let v): print("success", v); case .failure(let e): print("failure", e) }
}
let r2: Result<Int, ParseError> = .success(5)
print(r2.map { $0 * 3 }, (try? r2.get()) ?? -1, Result<Int, Failure>.failure(Failure(code: 9)).mapError { ParseError.bad("m", at: $0.code) })
let e: Error = ParseError.bad("x", at: 2)
print(e, e is ParseError, (e as? Failure) == nil, String(describing: type(of: e)))
func optionalChain() -> Int? { guard let v = try? parse("99") else { return nil }; return v + 1 }
print(optionalChain()!)
// an unrecoverable error: the runtime prints it and the process dies of a trap
let attempts = CommandLine.arguments.count + 1
print("trying \(attempts)")
let unwrapped: Int = try! parse(attempts > 1 ? "nope" : "1")
print("not reached", unwrapped)
