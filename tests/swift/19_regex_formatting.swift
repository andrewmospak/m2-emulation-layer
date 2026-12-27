// FLAGS: -enable-bare-slash-regex
import Foundation
let s = "Order 123 shipped 2024-05-06, order 77 pending 2023-01-02"
let re = /(\d{4})-(\d{2})-(\d{2})/
for m in s.matches(of: re) { print(m.output.0, m.output.1, Int(m.output.2)!) }
print(s.replacing(/\d+/, with: "#"), s.contains(/pending/), s.firstMatch(of: /order (\d+)/.ignoresCase())?.output.1 as Any)
let r2 = try! Regex("(?<word>[a-z]+)@(?<host>[a-z.]+)"); if let m = "mail bob@ex.com now".firstMatch(of: r2) { print(m["word"]!.substring!, m["host"]!.substring!) }
print("a1b22c333".split(separator: /\d+/), "  trim  ".trimmingPrefix(/\s+/))
print(String(localized: "x"), 1234567.89.formatted(.number.locale(Locale(identifier: "en_US"))), 0.256.formatted(.percent.locale(Locale(identifier: "en_US"))))
let nf = NumberFormatter(); nf.numberStyle = .currency; nf.locale = Locale(identifier: "de_DE"); print(nf.string(from: 1234.5)!)
var cal = Calendar(identifier: .gregorian); cal.timeZone = TimeZone(identifier: "UTC")!
let d = cal.date(from: DateComponents(year: 2024, month: 2, day: 29, hour: 13))!
print(cal.component(.weekday, from: d), cal.date(byAdding: .year, value: 1, to: d)!.timeIntervalSince1970, cal.range(of: .day, in: .month, for: d)!)
let df = DateFormatter(); df.locale = Locale(identifier: "en_US_POSIX"); df.timeZone = TimeZone(identifier: "UTC"); df.dateFormat = "EEEE d MMM yyyy HH:mm"; print(df.string(from: d))
print(d.formatted(.iso8601), Measurement(value: 5, unit: UnitLength.kilometers).converted(to: .miles).value.rounded())
print(ByteCountFormatter.string(fromByteCount: 123456789, countStyle: .binary))
let bcf = ListFormatter(); bcf.locale = Locale(identifier: "en_US"); print(bcf.string(from: ["a","b","c"])!)
print(String(format: "%@ %d %5.1f %x %@", "str", 42, 3.14159, 255, NSNumber(value: 7)), String(format: "%3$@ %1$@ %2$@", "a", "b", "c"))
print(NSString(string: "Hello").replacingOccurrences(of: "l", with: "L"), ("a,b,,c" as NSString).components(separatedBy: ","))
print(AttributedString("hi").characters.count, UUID(uuidString: "E621E1F8-C36C-495A-93FC-0C247A3E6E5F")!.uuidString)
