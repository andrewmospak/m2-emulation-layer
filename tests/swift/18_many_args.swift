// Native Swift calls with many stack arguments (DateComponents' initializer)
struct Big { var a,b,c,d,e,f,g,h,i,j: Int; var s: String; var x: Double }
@inline(never) func mk(_ n: Int) -> Big { Big(a:n,b:n+1,c:n+2,d:n+3,e:n+4,f:n+5,g:n+6,h:n+7,i:n+8,j:n+9,s:"big\(n)",x:Double(n)/4) }
@inline(never) func combine(_ p: Big, _ q: Big, _ k: Int) -> Big { var r = p; r.a += q.j * k; r.s += q.s; r.x += q.x; return r }
let b = combine(mk(1), mk(10), 3); print(b.a, b.j, b.s, b.x)
struct V3 { var x, y, z: Double }
@inline(never) func cross(_ a: V3, _ b: V3) -> V3 { V3(x: a.y*b.z-a.z*b.y, y: a.z*b.x-a.x*b.z, z: a.x*b.y-a.y*b.x) }
print(cross(V3(x:1,y:2,z:3), V3(x:4,y:5,z:6)))
struct M4 { var m: (Float,Float,Float,Float,Float,Float,Float,Float,Float,Float,Float,Float,Float,Float,Float,Float) }
@inline(never) func tr(_ a: M4) -> Float { a.m.0 + a.m.5 + a.m.10 + a.m.15 }
print(tr(M4(m: (1,0,0,0,0,2,0,0,0,0,3,0,0,0,0,4.5))))
@inline(never) func many(_ a: Int, _ b: Double, _ c: Int8, _ d: Float, _ e: Int16, _ f: Int32, _ g: UInt8, _ h: Double, _ i: Int, _ j: Int8, _ k: Float, _ l: Int32, _ m: Double, _ n: Int16, _ o: Bool, _ p: Double, _ q: Float, _ r: Double, _ s: Double, _ t: Int8) -> String {
  "\(a) \(b) \(c) \(d) \(e) \(f) \(g) \(h) \(i) \(j) \(k) \(l) \(m) \(n) \(o) \(p) \(q) \(r) \(s) \(t)" }
print(many(1, 2.5, -3, 4.25, -5, 6, 7, 8.5, 9, -10, 11.5, -12, 13.5, 14, true, 16.5, 17.25, 18.5, 19.5, -20))
let closure: (Int, Int8, Int16, Int32, Int, Int8, Int16, Int32, Int8, Int16, Int32, Float, Float) -> Int = { a,b,c,d,e,f,g,h,i,j,k,l,m in a+Int(b)+Int(c)+Int(d)+e+Int(f)+Int(g)+Int(h)+Int(i)*100+Int(j)*1000+Int(k)*10000+Int(l)+Int(m) }
let arr = [closure]
print(arr[0](1,2,3,4,5,6,7,8,9,10,11,12.0,13.0))
print([3,1,2].map { (x: Int) -> Big in mk(x) }.sorted { $0.a < $1.a }.map { $0.s })
import Foundation
let dc = DateComponents(year: 2024, month: 2, day: 29, hour: 13)
print(dc.year as Any, dc.month as Any, dc.day as Any, dc.hour as Any, dc.minute as Any, dc.second as Any, dc.nanosecond as Any, dc.weekday as Any)
let dc2 = DateComponents(era: 1, year: 2, month: 3, day: 4, hour: 5, minute: 6, second: 7, nanosecond: 8, weekday: 9, weekdayOrdinal: 10, quarter: 11, weekOfMonth: 12, weekOfYear: 13, yearForWeekOfYear: 14)
print(dc2)
