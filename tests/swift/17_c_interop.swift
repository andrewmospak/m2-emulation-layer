import Darwin
var nums: [Int32] = [5, 3, 9, 1, 7, -2]
qsort(&nums, nums.count, MemoryLayout<Int32>.size) { a, b in let x = a!.load(as: Int32.self), y = b!.load(as: Int32.self); return x < y ? -1 : (x > y ? 1 : 0) }
print(nums)
var strs: [UnsafeMutablePointer<CChar>?] = ["pear", "apple", "fig"].map { (s: String) in strdup(s) }
qsort(&strs, strs.count, MemoryLayout<UnsafeMutablePointer<CChar>?>.size) { a, b in strcmp(a!.load(as: UnsafePointer<CChar>.self), b!.load(as: UnsafePointer<CChar>.self)) }
print(strs.map { String(cString: $0!) }); strs.forEach { free($0) }
var dbl: [Double] = [2.5, -1, 3]; qsort_b(&dbl, 3, 8) { a, b in let x = a!.load(as: Double.self), y = b!.load(as: Double.self); return x < y ? 1 : -1 }; print(dbl)
final class Shared { var total = 0; var lock = pthread_mutex_t() }
let sh = Shared(); pthread_mutex_init(&sh.lock, nil)
var threads = [pthread_t]()
for i in 0..<4 { var t: pthread_t? = nil
  let ctx = Unmanaged.passRetained(Box(i: i, s: sh)).toOpaque()
  pthread_create(&t, nil, { p in let b = Unmanaged<Box>.fromOpaque(p).takeRetainedValue(); for _ in 0..<1000 { pthread_mutex_lock(&b.s.lock); b.s.total += b.i; pthread_mutex_unlock(&b.s.lock) }; return nil }, ctx)
  threads.append(t!) }
final class Box { let i: Int; let s: Shared; init(i: Int, s: Shared) { self.i = i; self.s = s } }
for t in threads { pthread_join(t, nil) }; print("total", sh.total)
var key = pthread_key_t(); pthread_key_create(&key, nil); pthread_setspecific(key, UnsafeRawPointer(bitPattern: 0x1234)); print(pthread_getspecific(key) == UnsafeMutableRawPointer(bitPattern: 0x1234))
let buf = UnsafeMutablePointer<CChar>.allocate(capacity: 64); defer { buf.deallocate() }
_ = withVaList([42, 3.5, "x".utf8CString.withUnsafeBufferPointer { _ in 0 }]) { vsnprintf(buf, 64, "%d %.2f %d", $0) }; print(String(cString: buf))
print(String(cString: getenv("HOME") != nil ? "home set" : "no home"), strlen("hello"), abs(Int32(-5)), atoi("123"), strtod("2.5e1", nil))
var tv = timeval(); gettimeofday(&tv, nil); print(tv.tv_sec > 0)
var u = utsname(); uname(&u); print(withUnsafePointer(to: &u.sysname) { $0.withMemoryRebound(to: CChar.self, capacity: 256) { String(cString: $0) } })
let fp = fopen("/dev/null", "w"); fputs("x", fp); fclose(fp)
var arr2 = [3, 1, 2]; arr2.withUnsafeMutableBufferPointer { bp in qsort(bp.baseAddress, bp.count, 8) { ($0!.load(as: Int.self) - $1!.load(as: Int.self)).signum().toI32 } }; print(arr2)
extension Int { var toI32: Int32 { Int32(self) } }
let bs = [1,3,5,7,9]; var k = 7; let r = bsearch(&k, bs, bs.count, 8) { a, b in Int32(a!.load(as: Int.self) - b!.load(as: Int.self)) }; print(r!.load(as: Int.self))
// withVaList/getVaList: inlined into the guest at -O (arm64 __VaListBuilder), native at -Onone
import Foundation
var vtotal = 0
for i in 0..<2000 {
  let n = withVaList([i, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10.25, 11, 12]) { vsnprintf(buf, 64, "%d %.1f %d %d %d %d %d %d %d %d %.2f %d %d", $0) }
  vtotal += Int(n)
}
print(vtotal, String(cString: buf))
withVaList([1, 2.5, 3]) { _ = vprintf("vprintf %d %.1f %d\n", $0) }
fflush(stdout)
print(NSString(format: "%@ %d %.3f", arguments: getVaList(["obj" as NSString, 42, 3.14159])))
print(withVaList([7, 8]) { NSString(format: "%d-%d", arguments: $0) })
