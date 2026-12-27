// 09: Foundation from Swift (Date, JSON Codable, String(format:), FileManager temp file, URL, Data)
import Foundation
struct Person: Codable, Equatable { var name: String; var age: Int; var tags: [String]; var email: String? }
struct Team: Codable { var title: String; var members: [Person]; var scores: [String: Double] }
let team = Team(title: "Core", members: [Person(name: "Ann", age: 30, tags: ["a", "b"], email: nil), Person(name: "Bo", age: 25, tags: [], email: "bo@x.y")], scores: ["q1": 1.5, "q2": 2.25])
let enc = JSONEncoder(); enc.outputFormatting = [.sortedKeys]
let data = try! enc.encode(team)
print(String(data: data, encoding: .utf8)!)
let back = try! JSONDecoder().decode(Team.self, from: data)
print(back.members == team.members, back.scores["q2"]!, back.title)
let bad = "{\"title\": 5}".data(using: .utf8)!
do { _ = try JSONDecoder().decode(Team.self, from: bad) } catch { print("decode error:", type(of: error)) }
let obj = try! JSONSerialization.jsonObject(with: "{\"a\":[1,2,{\"b\":null}],\"c\":\"d\"}".data(using: .utf8)!) as! [String: Any]
print((obj["a"] as! [Any]).count, obj["c"] as! String)
print(String(format: "%05.1f %@ %d %@ %%", 3.14159, "str" as NSString, 7, "swift"))
print(String(format: "%.3e|%10.4f|%-8@|", 12345.678, -2.5, "left"))
let d0 = Date(timeIntervalSince1970: 1_000_000_000)
let fmt = DateFormatter(); fmt.locale = Locale(identifier: "en_US_POSIX"); fmt.timeZone = TimeZone(identifier: "UTC"); fmt.dateFormat = "yyyy-MM-dd HH:mm:ss"
print(fmt.string(from: d0), d0.timeIntervalSince1970, d0.addingTimeInterval(86400) > d0)
let iso = ISO8601DateFormatter(); print(iso.string(from: d0))
var cal = Calendar(identifier: .gregorian); cal.timeZone = TimeZone(identifier: "UTC")!
let comps = cal.dateComponents([.year, .month, .day, .weekday], from: d0)
print(comps.year!, comps.month!, comps.day!, comps.weekday!)
let now = Date(); print(now.timeIntervalSinceNow < 1)
let url = URL(string: "https://example.com:8080/path/to/file.txt?q=1&r=two#frag")!
print(url.scheme!, url.host!, url.port!, url.path, url.pathExtension, url.query!, url.fragment!, url.lastPathComponent)
let comps2 = URLComponents(url: url, resolvingAgainstBaseURL: false)!
print(comps2.queryItems!.map { "\($0.name)=\($0.value!)" })
let fileURL = URL(fileURLWithPath: "/tmp/dir/name.json"); print(fileURL.deletingLastPathComponent().path, fileURL.deletingPathExtension().lastPathComponent)
let fm = FileManager.default
let tmp = fm.temporaryDirectory.appendingPathComponent("a64run-swift-\(getpid()).txt")
try! "line1\nline2\n".write(to: tmp, atomically: true, encoding: .utf8)
let readBack = try! String(contentsOf: tmp, encoding: .utf8)
print(readBack.split(separator: "\n"), fm.fileExists(atPath: tmp.path), (try! fm.attributesOfItem(atPath: tmp.path)[.size] as! NSNumber).intValue)
try! fm.removeItem(at: tmp); print(fm.fileExists(atPath: tmp.path))
var bytes = Data([0x48, 0x69, 0x21]); bytes.append(contentsOf: [0x0a]); bytes.append("ok".data(using: .utf8)!)
print(bytes.count, bytes.base64EncodedString(), Array(bytes.prefix(3)), String(decoding: bytes, as: UTF8.self).debugDescription)
print(Data(base64Encoded: "SGVsbG8=")!.map { $0 }, bytes.withUnsafeBytes { $0.load(as: UInt8.self) })
let ns: NSString = "Hello NSString"; print(ns.length, ns.substring(from: 6), ns.range(of: "NS").location, (ns as String).count)
let arr = NSMutableArray(array: [1, "two", 3.0]); arr.add(NSNumber(value: 4)); print(arr.count, arr[1] as! String, (arr[3] as! NSNumber).intValue)
let dict: NSDictionary = ["k": "v", "n": 2]; print(dict["k"] as! String, (dict["n"] as! Int) + 1, dict.count)
print(NSNumber(value: 3.5).doubleValue, NSDecimalNumber(string: "1.25").adding(NSDecimalNumber(string: "2.5")), (42 as NSNumber).stringValue)
print(UUID(uuidString: "E621E1F8-C36C-495A-93FC-0C247A3E6E5F")!.uuidString, ProcessInfo.processInfo.processIdentifier > 0)
let scanner = Scanner(string: "12 apples and 3.5 pears"); print(scanner.scanInt()!, scanner.scanUpToCharacters(from: .decimalDigits)!, scanner.scanDouble()!)
print("a1b22c333".components(separatedBy: CharacterSet.decimalDigits).filter { !$0.isEmpty }, "Swift".range(of: "if") != nil)
let nf = NumberFormatter(); nf.numberStyle = .decimal; nf.locale = Locale(identifier: "en_US"); print(nf.string(from: 1234567.5)!)
print(Measurement(value: 5, unit: UnitLength.kilometers).converted(to: .meters).value)
let pinfo = ProcessInfo.processInfo
print(pinfo.arguments.count, pinfo.arguments.first.map { $0.hasSuffix(".arm64") || $0.hasSuffix(".x86_64") }!, pinfo.processName.hasPrefix("09_foundation"))
