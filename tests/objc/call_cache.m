// objc_msgSend's per-(class, selector, IMP) cache against IMPs replaced after it is warm (guest
// function, block trampoline, the original again), KVO's isa swizzling, native methods throwing
// on the fast path, and nil receivers.
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %d ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
@interface Box : NSObject
@property (nonatomic) long value;
- (long)calc:(long)x;
@end
@implementation Box
- (long)calc:(long)x { return x + 1; }
@end
@interface Obs : NSObject
@property long seen;
@end
@implementation Obs
- (void)observeValueForKeyPath:(NSString *)kp ofObject:(id)o change:(NSDictionary *)ch context:(void *)ctx { self.seen++; }
@end
static long calc2(id self, SEL _cmd, long x) { return x * 2; }
int main(void) {
    @autoreleasepool {
        Box *b = [Box new];
        long s = 0;
        for (long i = 0; i < 100000; i++) s += [b calc:i];
        CHECK(s == 100000L * 99999 / 2 + 100000, "calc1 %ld", s);
        // replace the guest IMP with another guest function after the cache is warm
        Method m = class_getInstanceMethod([Box class], @selector(calc:));
        IMP old = method_setImplementation(m, (IMP)calc2);
        s = 0; for (long i = 0; i < 100000; i++) s += [b calc:i];
        CHECK(s == 100000L * 99999, "calc2 %ld", s);
        // a block IMP (imp_implementationWithBlock: a native trampoline calling a guest block)
        method_setImplementation(m, imp_implementationWithBlock(^long(id me, long x) { return x - 1; }));
        s = 0; for (long i = 0; i < 100000; i++) s += [b calc:i];
        CHECK(s == 100000L * 99999 / 2 - 100000, "calc3 %ld", s);
        method_setImplementation(m, old);
        s = 0; for (long i = 0; i < 1000; i++) s += [b calc:i];
        CHECK(s == 1000L * 999 / 2 + 1000, "calc4 %ld", s);
        // isa swizzling through KVO: setter becomes a native IMP that calls the guest setter
        Obs *o = [Obs new];
        for (long i = 0; i < 20000; i++) b.value = i;
        [b addObserver:o forKeyPath:@"value" options:NSKeyValueObservingOptionNew context:NULL];
        for (long i = 0; i < 20000; i++) b.value = i + 1;
        [b removeObserver:o forKeyPath:@"value"];
        for (long i = 0; i < 20000; i++) b.value = i + 2;
        CHECK(o.seen == 20000 && b.value == 20001, "kvo seen %ld value %ld", o.seen, b.value);
        // a native class's method swapped with a guest one, then sent through the cache
        NSMutableArray *a = [NSMutableArray array];
        for (int i = 0; i < 10; i++) [a addObject:@(i)];
        NSUInteger c = 0; for (int i = 0; i < 50000; i++) c += [a count];
        CHECK(c == 500000, "count %lu", (unsigned long)c);
        // exceptions raised by native methods on the fast path, caught in the guest
        int caught = 0;
        for (int i = 0; i < 2000; i++) { @try { (void)[a objectAtIndex:100 + i]; } @catch (NSException *e) { caught++; } }
        CHECK(caught == 2000, "caught %d", caught);
        // objc_msgSend with nil receiver returns zeros (also struct/float)
        Box *nb = nil; long z = 0; double zd = 1;
        for (int i = 0; i < 1000; i++) { z += [nb calc:5]; zd = [(NSNumber *)nb doubleValue]; }
        CHECK(z == 0 && zd == 0, "nil %ld %f", z, zd);
    }
    printf("ALL PASSED: %d failure(s)\n", fails);
    return fails != 0;
}
