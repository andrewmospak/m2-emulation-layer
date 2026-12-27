// 07: strings, unicode, Character, Substring
import Foundation
let s = "Héllo, wörld! 👋🏽 café"
print(s, s.count, s.utf8.count, s.utf16.count, s.unicodeScalars.count)
print(s.uppercased(), s.lowercased(), s.hasPrefix("Hé"), s.hasSuffix("café"), s.contains("wör"))
let idx = s.firstIndex(of: ",")!
let sub = s[..<idx]
print(sub, type(of: sub), String(sub).count, s[s.index(after: idx)...].trimmingPrefix(" "))
print(s.split(separator: " "), s.split(separator: " ", maxSplits: 1), "a,b,,c".split(separator: ",", omittingEmptySubsequences: false))
for ch in "e\u{301}🇨🇭a" { print(ch, ch.unicodeScalars.count, ch.isLetter, terminator: "; ") }
print()
let flag: Character = "🇯🇵"
print(flag, flag.utf8.count, Character("A").asciiValue!, Character("é").isASCII, Character("7").wholeNumberValue!)
print("é" == "e\u{301}", "straße".count, Array("abc"), String("hello".reversed()), "x".unicodeScalars.first!.value)
var m = "start"
m += " middle"; m.append(" end"); m.insert("!", at: m.endIndex); m.replaceSubrange(m.startIndex..<m.index(m.startIndex, offsetBy: 5), with: "BEGIN")
print(m, m.count)
print(m.replacingOccurrences(of: "middle", with: "MID"), m.components(separatedBy: " "))
print(String(repeating: "ab", count: 3), "abc".map { $0.uppercased() }, "a-b-c".filter { $0 != "-" })
let words = ["banana", "Apple", "cherry", "apple"]
print(words.sorted(), words.sorted { $0.lowercased() < $1.lowercased() }, words.joined(separator: "+"), words.map(\.count))
print("ä" < "z", "Zebra" < "apple", "10" < "9", "abc".compare("abd") == .orderedAscending)
let multi = """
    line one
      indented "quoted"
    tab\there \\ backslash
    """
print(multi)
print(#"raw \n string with "quotes""#, "\u{1F600}", "\t|tab|")
let num = 1234567.891
print(String(format: "%.2f|%5d|%-5@|%x", num, 42, "ab", 255))
var counts: [Character: Int] = [:]
for c in "mississippi" { counts[c, default: 0] += 1 }
print(counts.sorted { $0.key < $1.key }.map { "\($0.key)\($0.value)" }.joined())
print("Hello"[String.Index(utf16Offset: 1, in: "Hello")], "abcdef".dropFirst(2).dropLast(), "abc".utf8.map { $0 }, Array("hi".utf16))
let longStr = String(repeating: "long string over fifteen bytes ", count: 4)
print(longStr.count, longStr.hashValue == longStr.hashValue, longStr.prefix(20))
print("  trim me \n".trimmingCharacters(in: .whitespacesAndNewlines), "CamelCase".first!.isUppercase, "42".allSatisfy(\.isNumber))
print(Int("  12") as Any, Double("3.5e2")!, Int8("200") as Any, String(describing: 3.0), "\(Float(0.1))")
