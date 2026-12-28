// Native (ObjC) exceptions thrown by host code and caught by guest code, through each way a
// guest call reaches the host: objc_msgSend (whose cached path calls the method's IMP directly),
// objc_msgSendSuper, an IMP called through a function pointer, a C function with a call plan
// (CFDictionaryApplyFunction calling a guest function that sends a raising message), and from
// inside a guest callback that a host function (qsort) is running. Each is repeated so the JIT's
// direct host calls and host thunks are the ones taken. See tests/callplan.c for the argument
// classes.
//
// Not covered, because a64run does not support it yet (also before the call plans): an exception
// that leaves a guest callback and unwinds through the host frames that called it (a C++ throw or
// an ObjC raise escaping qsort's or CFDictionaryApplyFunction's callback).
#import <Foundation/Foundation.h>
#include <stdlib.h>

static int fails, checks;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

@interface Base : NSObject - (int)value:(int)x; @end
@implementation Base
- (int)value:(int)x { if (x < 0) [NSException raise:@"Negative" format:@"%d", x]; return x * 2; }
@end
@interface Derived : Base @end
@implementation Derived
- (int)value:(int)x { return [super value:x] + 1; }
@end

static NSArray *g_arr;
static int cb_caught;
static int cmp_catching(const void *a, const void *b) {
    @try { (void)[g_arr objectAtIndex:99]; }
    @catch (NSException *e) { if ([e.name isEqualToString:NSRangeException]) cb_caught++; }
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}
static int applied, applied_caught;
static void applier(const void *k, const void *v, void *ctx) {
    (void)k; (void)ctx; applied++;
    @try { (void)[(__bridge NSArray *)v objectAtIndex:5]; }
    @catch (NSException *e) { applied_caught++; }
}

int main(void) {
    @autoreleasepool {
        g_arr = @[@1, @2, @3];
        int caught = 0, sum = 0;
        for (int i = 0; i < 300; i++) {
            @try { sum += [[g_arr objectAtIndex:(NSUInteger)(i % 3)] intValue]; (void)[g_arr objectAtIndex:3 + (NSUInteger)i]; }
            @catch (NSException *e) { if ([e.name isEqualToString:NSRangeException]) caught++; }
        }
        CHECK(caught == 300 && sum == 600, "objc_msgSend: caught %d sum %d", caught, sum);

        // an IMP through a function pointer (a plain host call, no message send)
        id (*oai)(id, SEL, NSUInteger) = (id (*)(id, SEL, NSUInteger))[g_arr methodForSelector:@selector(objectAtIndex:)];
        caught = 0;
        for (int i = 0; i < 300; i++) {
            @try { if ([oai(g_arr, @selector(objectAtIndex:), 1) intValue] == 2) sum++; (void)oai(g_arr, @selector(objectAtIndex:), 7); }
            @catch (NSException *e) { caught++; }
        }
        CHECK(caught == 300 && sum == 900, "IMP pointer: caught %d sum %d", caught, sum);

        // guest methods raising, also through super
        Derived *d = [Derived new];
        caught = 0; sum = 0;
        for (int i = 0; i < 300; i++) {
            @try { sum += [d value:i]; (void)[d value:-1 - i]; }
            @catch (NSException *e) { if ([e.name isEqualToString:@"Negative"]) caught++; }
        }
        CHECK(caught == 300 && sum == 300 * 299 + 300, "guest methods: caught %d sum %d", caught, sum);

        // inside a guest callback a host function runs
        for (int it = 0; it < 20; it++) {
            int a[16]; for (int i = 0; i < 16; i++) a[i] = (i * 7 + it) % 16;
            qsort(a, 16, sizeof *a, cmp_catching);
            int sorted = 1; for (int i = 1; i < 16; i++) sorted &= a[i - 1] <= a[i];
            CHECK(sorted, "qsort with exceptions inside its callback");
        }
        CHECK(cb_caught > 0, "exceptions caught inside the qsort callback: %d", cb_caught);

        // a C function with a call plan calling back into guest code
        NSDictionary *dict = @{@"a": @[@1], @"b": @[@2], @"c": @[@3]};
        for (int it = 0; it < 100; it++) CFDictionaryApplyFunction((__bridge CFDictionaryRef)dict, applier, NULL);
        CHECK(applied == 300 && applied_caught == 300, "CFDictionaryApplyFunction: %d calls %d caught", applied, applied_caught);

        // host calls still work afterwards (no exception left pending)
        NSString *s = [NSString stringWithFormat:@"%d-%@", 5, @"x"];
        CHECK([s isEqualToString:@"5-x"] && strlen(s.UTF8String) == 3, "after the exceptions");
    }
    printf("ALL PASSED: %d failure(s) (%d checks)\n", fails, checks);
    return fails != 0;
}
