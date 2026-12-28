// objc_classes.m - Objective-C language/runtime exercise (no GUI).
// Prints "ALL PASSED: 0 failure(s)" and exits 0 on success.
#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>   // NSRect/NSPoint, NSValue geometry
#import <objc/runtime.h>
#import <objc/message.h>
#include <stdio.h>

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); fflush(stdout); } } while (0)
#define STEP(name) do { printf("-- %s\n", name); fflush(stdout); } while (0)

// ---------------------------------------------------------------- event log
static char eventLog[4096];
static void logEvent(const char *e) {
    if (eventLog[0]) strlcat(eventLog, ",", sizeof eventLog);
    strlcat(eventLog, e, sizeof eventLog);
}
static int loadCalls = 0, initializeCalls = 0, subInitializeCalls = 0;

// ---------------------------------------------------------------- protocol
@protocol Shape <NSObject>
@required
- (CGFloat)area;
- (NSString *)name;
@optional
- (NSUInteger)corners;
- (NSString *)optionalNeverImplemented;
@end

// ---------------------------------------------------------------- struct types
// NSRect / Vec4 (4 doubles) are HFAs on arm64: returned in d0-d3, NOT via x8.
// Big3 (24 bytes of integers) is the arm64 indirect-result case (x8) and
// memory/stret on x86_64. Mixed16 is returned in x0+x1 on arm64 and rax+xmm0
// on x86_64.
typedef struct { long a, b, c; } Big3;
typedef struct { int i; double d; } Mixed16;

// ---------------------------------------------------------------- base class
@interface Base : NSObject <NSCopying, NSSecureCoding, Shape> {
@public
    int _publicIvar;
@protected
    double _scale;
@private
    char _tag[16];
}
@property (atomic, strong) NSString *atomicName;
@property (nonatomic, strong) NSMutableArray *items;
@property (nonatomic, weak) id weakRef;
@property (nonatomic, copy) NSString *copiedName;
@property (nonatomic, assign) NSInteger count;
@property (nonatomic, assign) NSRect frame;
@property (nonatomic, assign, getter=isEnabled) BOOL enabled;
@property (nonatomic, readonly) int readOnlyValue;
@property (nonatomic, copy) int (^adder)(int);
@property (nonatomic, copy) NSRect (^rectMaker)(CGFloat);
@property (nonatomic, copy) NSString *label;
+ (instancetype)baseWithName:(NSString *)n;
+ (int)instancesCreated;
- (NSRect)rectByOffsetting:(NSRect)r by:(NSPoint)p scale:(CGFloat)s flipped:(BOOL)flip;
- (NSRect)boundsRect;
- (long)sum10:(long)a b:(long)b c:(long)c d:(long)d e:(long)e f:(long)f g:(long)g h:(long)h i:(long)i j:(long)j;
- (double)mixed:(int)a d:(double)d f:(float)f l:(long long)l c:(char)c s:(short)s d2:(double)d2 b:(BOOL)b d3:(double)d3 d4:(double)d4;
- (NSString *)who;
- (Big3)big3:(long)s;
- (Mixed16)mixed16:(int)i d:(double)d;
- (void)setTag:(const char *)t;
- (const char *)tag;
@end

static int instances = 0;

@implementation Base
@synthesize readOnlyValue = _readOnlyValue;

+ (void)load { loadCalls++; logEvent("Base+load"); }
+ (void)initialize {
    if (self == [Base class]) { initializeCalls++; logEvent("Base+initialize"); }
}
+ (instancetype)baseWithName:(NSString *)n { Base *b = [[self alloc] init]; b.copiedName = n; return b; }
+ (int)instancesCreated { return instances; }
+ (BOOL)supportsSecureCoding { return YES; }

- (instancetype)init {
    if ((self = [super init])) {
        instances++;
        _publicIvar = 11;
        _scale = 2.0;
        strlcpy(_tag, "untagged", sizeof _tag);
        _items = [NSMutableArray array];
        _readOnlyValue = 77;
        _enabled = YES;
        _label = @"base";
    }
    return self;
}
- (void)setTag:(const char *)t { strlcpy(_tag, t, sizeof _tag); }
- (const char *)tag { return _tag; }
- (CGFloat)area { return _scale * 10; }
- (NSString *)name { return @"Base"; }
- (NSString *)who { return @"Base"; }
- (NSRect)boundsRect { return NSMakeRect(0, 0, _scale * 100, _scale * 50); }
- (Big3)big3:(long)s { Big3 r = { s, s * 2, s * 3 + _publicIvar }; return r; }
- (Mixed16)mixed16:(int)i d:(double)d { Mixed16 r = { i * 2, d * _scale }; return r; }
- (NSRect)rectByOffsetting:(NSRect)r by:(NSPoint)p scale:(CGFloat)s flipped:(BOOL)flip {
    NSRect o = NSMakeRect(r.origin.x + p.x, r.origin.y + p.y, r.size.width * s, r.size.height * s);
    if (flip) o.origin.y = -o.origin.y;
    return o;
}
- (long)sum10:(long)a b:(long)b c:(long)c d:(long)d e:(long)e f:(long)f g:(long)g h:(long)h i:(long)i j:(long)j {
    return a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + g * 7 + h * 8 + i * 9 + j * 10;
}
- (double)mixed:(int)a d:(double)d f:(float)f l:(long long)l c:(char)c s:(short)s d2:(double)d2 b:(BOOL)b d3:(double)d3 d4:(double)d4 {
    return a + d + f + (double)l + c + s + d2 + (b ? 1000 : 0) + d3 * 2 + d4 * 3;
}
- (id)copyWithZone:(NSZone *)zone {
    Base *c = [[[self class] allocWithZone:zone] init];
    c.copiedName = self.copiedName;
    c.count = self.count;
    c.frame = self.frame;
    c->_publicIvar = _publicIvar;
    return c;
}
- (void)encodeWithCoder:(NSCoder *)coder {
    [coder encodeObject:self.copiedName forKey:@"name"];
    [coder encodeInteger:self.count forKey:@"count"];
    [coder encodeRect:self.frame forKey:@"frame"];
    [coder encodeDouble:_scale forKey:@"scale"];
    [coder encodeBool:self.enabled forKey:@"enabled"];
    [coder encodeObject:self.items forKey:@"items"];
}
- (instancetype)initWithCoder:(NSCoder *)coder {
    if ((self = [self init])) {
        _copiedName = [coder decodeObjectOfClass:[NSString class] forKey:@"name"];
        _count = [coder decodeIntegerForKey:@"count"];
        _frame = [coder decodeRectForKey:@"frame"];
        _scale = [coder decodeDoubleForKey:@"scale"];
        _enabled = [coder decodeBoolForKey:@"enabled"];
        _items = [[coder decodeObjectOfClasses:[NSSet setWithObjects:[NSMutableArray class], [NSString class], [NSNumber class], nil] forKey:@"items"] mutableCopy];
    }
    return self;
}
- (NSString *)description {
    return [NSString stringWithFormat:@"<%@ name=%@ count=%ld>", NSStringFromClass([self class]), self.copiedName, (long)self.count];
}
- (BOOL)isEqual:(id)other {
    if (![other isKindOfClass:[Base class]]) return NO;
    Base *o = other;
    return [o.copiedName isEqualToString:self.copiedName] && o.count == self.count;
}
- (NSUInteger)hash { return self.copiedName.hash ^ (NSUInteger)self.count; }
@end

// ---------------------------------------------------------------- subclass
@interface Derived : Base
@property (nonatomic, strong) NSString *extra;
- (NSString *)superWho;
- (NSRect)superBoundsRect;
@end

@implementation Derived
+ (void)load { loadCalls++; logEvent("Derived+load"); }
+ (void)initialize { if (self == [Derived class]) { subInitializeCalls++; logEvent("Derived+initialize"); } }
- (NSString *)name { return @"Derived"; }
- (NSString *)who { return [@"Derived>" stringByAppendingString:[super who]]; }
- (NSString *)superWho { return [super who]; }
- (NSUInteger)corners { return 4; }
- (CGFloat)area { return [super area] + 1.5; }
- (NSRect)boundsRect {
    NSRect r = [super boundsRect];   // objc_msgSendSuper2 with a large struct return
    r.origin.x += 1;
    return r;
}
- (NSRect)superBoundsRect { return [super boundsRect]; }
- (Big3)big3:(long)s { Big3 r = [super big3:s]; r.a += 100; return r; }   // objc_msgSendSuper2 with x8 result
- (NSRect)rectByOffsetting:(NSRect)r by:(NSPoint)p scale:(CGFloat)s flipped:(BOOL)flip {
    NSRect o = [super rectByOffsetting:r by:p scale:s flipped:flip];
    o.size.width += 0.5;
    return o;
}
- (long)sum10:(long)a b:(long)b c:(long)c d:(long)d e:(long)e f:(long)f g:(long)g h:(long)h i:(long)i j:(long)j {
    return [super sum10:a b:b c:c d:d e:e f:f g:g h:h i:i j:j] + 1000000;
}
@end

// ---------------------------------------------------------------- categories
@interface NSString (A64Test)
- (NSString *)a64_reversed;
+ (NSString *)a64_greeting;
@end
@implementation NSString (A64Test)
- (NSString *)a64_reversed {
    NSMutableString *r = [NSMutableString stringWithCapacity:self.length];
    for (NSInteger i = (NSInteger)self.length - 1; i >= 0; i--) [r appendFormat:@"%C", [self characterAtIndex:(NSUInteger)i]];
    return r;
}
+ (NSString *)a64_greeting { return @"hi from category"; }
@end

@interface Base (Extras)
- (NSString *)categoryMethod;
@end
@implementation Base (Extras)
- (NSString *)categoryMethod { return [NSString stringWithFormat:@"cat:%@", [self name]]; }
@end

// ---------------------------------------------------------------- dealloc order
@interface Tracked : NSObject
@property (nonatomic, copy) NSString *ident;
@property (nonatomic, strong) Tracked *child;
+ (instancetype)tracked:(NSString *)i;
- (instancetype)initWithIdent:(NSString *)i;
@end
@implementation Tracked
// Factory returns +0 (autoreleased unless the caller's ARC handshake elides it);
// initWithIdent: returns +1 and never touches the autorelease pool, so
// dealloc timing in the ARC tests below is deterministic.
+ (instancetype)tracked:(NSString *)i { Tracked *t = [self new]; t.ident = i; return t; }
- (instancetype)initWithIdent:(NSString *)i { if ((self = [super init])) _ident = [i copy]; return self; }
- (void)dealloc { logEvent([[@"dealloc:" stringByAppendingString:self.ident] UTF8String]); }
@end

// ---------------------------------------------------------------- forwarding
@interface Helper : NSObject
- (NSString *)helpWith:(NSString *)s;
- (int)invokeMe:(int)x;
@end
@implementation Helper
- (NSString *)helpWith:(NSString *)s { return [@"helped:" stringByAppendingString:s]; }
- (int)invokeMe:(int)x { return x * 3; }
@end

@interface Forwarder : NSObject
@property (nonatomic, strong) Helper *helper;
@end
@implementation Forwarder
- (id)forwardingTargetForSelector:(SEL)sel {
    if (sel == @selector(helpWith:)) return self.helper;
    return [super forwardingTargetForSelector:sel];
}
- (NSMethodSignature *)methodSignatureForSelector:(SEL)sel {
    if (sel == @selector(invokeMe:)) return [self.helper methodSignatureForSelector:sel];
    return [super methodSignatureForSelector:sel];
}
- (void)forwardInvocation:(NSInvocation *)inv {
    if (inv.selector == @selector(invokeMe:)) { [inv invokeWithTarget:self.helper]; return; }
    [super forwardInvocation:inv];
}
@end

// ---------------------------------------------------------------- swizzling target
@interface Swizzle : NSObject
- (NSString *)original;
- (NSString *)replacement;
@end
@implementation Swizzle
- (NSString *)original { return @"original"; }
- (NSString *)replacement { return [@"swizzled+" stringByAppendingString:[self replacement]]; } // calls original after swap
@end

// ---------------------------------------------------------------- selector target
@interface Target : NSObject
@property (nonatomic, strong) id lastArg;
- (id)echo:(id)x;
- (void)noArgs;
- (id)pair:(id)a with:(id)b;
@property int noArgsCalls;
@end
@implementation Target
- (id)echo:(id)x { self.lastArg = x; return [NSString stringWithFormat:@"echo(%@)", x]; }
- (void)noArgs { self.noArgsCalls++; }
- (id)pair:(id)a with:(id)b { return [NSString stringWithFormat:@"%@+%@", a, b]; }
@end

// ---------------------------------------------------------------- C functions taking blocks
typedef struct { double x, y, z, w; } Vec4;     // HFA on arm64 (d0-d3); memory on x86_64
typedef struct { float a, b; } Pair2f;          // HFA on arm64, SSE on x86_64
static int applyTwice(int (^blk)(int), int v) { return blk(blk(v)); }
static Vec4 makeVecWith(Vec4 (^blk)(double), double s) { return blk(s); }
static Big3 makeBig3With(Big3 (^blk)(long), long s) { return blk(s); }
static void callNTimes(int n, void (^blk)(int i)) { for (int i = 0; i < n; i++) blk(i); }
static int cmpBlockCaller(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }

// ---------------------------------------------------------------- dynamic methods
static int dynImpCalls = 0;
static NSString *dynamicIMP(id self, SEL _cmd, NSString *arg) { dynImpCalls++; return [@"dyn:" stringByAppendingString:arg]; }
@interface Dynamic : NSObject
@end
@implementation Dynamic
+ (BOOL)resolveInstanceMethod:(SEL)sel {
    if (sel == NSSelectorFromString(@"lazyMethod:")) {
        class_addMethod(self, sel, (IMP)dynamicIMP, "@@:@");
        return YES;
    }
    return [super resolveInstanceMethod:sel];
}
@end

// ================================================================= tests
static void test_load_initialize(void) {
    STEP("+load / +initialize");
    CHECK(loadCalls == 2, "+load calls %d", loadCalls);
    CHECK(initializeCalls == 0, "+initialize ran before first use (%d)", initializeCalls);
    CHECK(strncmp(eventLog, "Base+load,Derived+load", 22) == 0, "load order '%s'", eventLog);
    (void)[Derived class];
    CHECK(initializeCalls == 1 && subInitializeCalls == 1, "+initialize base=%d sub=%d", initializeCalls, subInitializeCalls);
    CHECK(strstr(eventLog, "Base+initialize,Derived+initialize") != NULL, "initialize order '%s'", eventLog);
    (void)[Base new]; (void)[Derived new];
    CHECK(initializeCalls == 1 && subInitializeCalls == 1, "+initialize once");
    printf("   event log: %s\n", eventLog);
    eventLog[0] = 0;
}

static void test_properties(void) {
    STEP("properties / ivars");
    int before = [Base instancesCreated];
    Base *b = [[Base alloc] init];
    CHECK([Base instancesCreated] == before + 1, "class method counter");
    CHECK(b->_publicIvar == 11, "public ivar");
    b->_publicIvar = 12;
    CHECK(b->_publicIvar == 12, "ivar write");
    b.atomicName = @"atomic";
    CHECK([b.atomicName isEqualToString:@"atomic"], "atomic strong");
    NSMutableString *ms = [NSMutableString stringWithString:@"orig"];
    b.copiedName = ms;
    [ms appendString:@"-changed"];
    CHECK([b.copiedName isEqualToString:@"orig"], "copy semantics '%s'", b.copiedName.UTF8String);
    b.count = -5;
    CHECK(b.count == -5, "assign NSInteger");
    b.frame = NSMakeRect(1, 2, 3, 4);
    NSRect f = b.frame;
    CHECK(NSEqualRects(f, NSMakeRect(1, 2, 3, 4)), "NSRect property {%g %g %g %g}", f.origin.x, f.origin.y, f.size.width, f.size.height);
    CHECK(b.isEnabled, "getter= BOOL");
    b.enabled = NO;
    CHECK(!b.enabled && ![b isEnabled], "BOOL setter");
    CHECK(b.readOnlyValue == 77, "readonly");
    [b.items addObject:@"x"];
    CHECK(b.items.count == 1, "strong mutable array");
    [b setTag:"hello"];
    CHECK(strcmp([b tag], "hello") == 0, "private char ivar");
    [b setValue:@"kvc" forKey:@"copiedName"];
    CHECK([[b valueForKey:@"copiedName"] isEqualToString:@"kvc"], "KVC on property");
    CHECK([[b valueForKey:@"count"] integerValue] == -5, "KVC boxed scalar");
    // Introspection of properties and ivars
    unsigned n = 0;
    objc_property_t *props = class_copyPropertyList([Base class], &n);
    BOOL foundFrame = NO;
    for (unsigned i = 0; i < n; i++) if (!strcmp(property_getName(props[i]), "frame")) foundFrame = YES;
    free(props);
    CHECK(n >= 11 && foundFrame, "class_copyPropertyList n=%u", n);
    Ivar iv = class_getInstanceVariable([Base class], "_scale");
    CHECK(iv && !strcmp(ivar_getTypeEncoding(iv), "d"), "ivar introspection");

    // atomic property under contention
    Base *shared = [Base new];
    dispatch_apply(8, dispatch_get_global_queue(0, 0), ^(size_t k) {
        for (int i = 0; i < 2000; i++) {
            shared.atomicName = [NSString stringWithFormat:@"t%zu-%d", k, i];
            (void)shared.atomicName.length;
        }
    });
    CHECK([shared.atomicName hasPrefix:@"t"], "atomic contention");
}

static void test_inheritance(void) {
    STEP("inheritance / super / struct args");
    Derived *d = [Derived new];
    Base *b = [Base new];
    CHECK([[d who] isEqualToString:@"Derived>Base"], "super who '%s'", [d who].UTF8String);
    CHECK([[d superWho] isEqualToString:@"Base"], "superWho");
    CHECK([d area] == 21.5 && [b area] == 20, "area %f", [d area]);
    NSRect br = [b boundsRect];
    CHECK(NSEqualRects(br, NSMakeRect(0, 0, 200, 100)), "Base boundsRect");
    NSRect dr = [d boundsRect];
    CHECK(NSEqualRects(dr, NSMakeRect(1, 0, 200, 100)), "Derived boundsRect {%g %g %g %g}", dr.origin.x, dr.origin.y, dr.size.width, dr.size.height);
    NSRect sr = [d superBoundsRect];
    CHECK(NSEqualRects(sr, NSMakeRect(0, 0, 200, 100)), "superBoundsRect");
    NSRect in = NSMakeRect(10, 20, 30, 40);
    NSRect o1 = [b rectByOffsetting:in by:NSMakePoint(1, 2) scale:0.5 flipped:YES];
    CHECK(NSEqualRects(o1, NSMakeRect(11, -22, 15, 20)), "rect args {%g %g %g %g}", o1.origin.x, o1.origin.y, o1.size.width, o1.size.height);
    NSRect o2 = [d rectByOffsetting:in by:NSMakePoint(-1, -2) scale:2 flipped:NO];
    CHECK(NSEqualRects(o2, NSMakeRect(9, 18, 60.5, 80)), "super rect args {%g %g %g %g}", o2.origin.x, o2.origin.y, o2.size.width, o2.size.height);
    long s = [b sum10:1 b:2 c:3 d:4 e:5 f:6 g:7 h:8 i:9 j:10];
    CHECK(s == 385, "sum10 %ld", s);
    long s2 = [d sum10:1 b:2 c:3 d:4 e:5 f:6 g:7 h:8 i:9 j:10];
    CHECK(s2 == 1000385, "super sum10 %ld", s2);
    double m = [b mixed:1 d:2.5 f:3.5f l:4000000000LL c:5 s:-6 d2:7.25 b:YES d3:8 d4:9];
    CHECK(m == 1 + 2.5 + 3.5 + 4000000000.0 + 5 - 6 + 7.25 + 1000 + 16 + 27, "mixed %f", m);
    // direct objc_msgSend with a cast, the way much real code does it
#if defined(__x86_64__)
    NSRect (*sendRect)(id, SEL) = (NSRect (*)(id, SEL))objc_msgSend_stret;   // x86_64 needs the _stret variant
#else
    NSRect (*sendRect)(id, SEL) = (NSRect (*)(id, SEL))objc_msgSend;         // arm64: plain objc_msgSend, HFA in d0-d3
#endif
    NSRect viaMsg = sendRect(d, @selector(boundsRect));
    CHECK(NSEqualRects(viaMsg, dr), "objc_msgSend cast struct return");
    // non-HFA 24-byte struct: x8 indirect result on arm64, stret on x86_64
    Big3 bb = [b big3:5];
    CHECK(bb.a == 5 && bb.b == 10 && bb.c == 26, "Big3 return {%ld %ld %ld}", bb.a, bb.b, bb.c);
    Big3 db = [d big3:5];
    CHECK(db.a == 105 && db.b == 10 && db.c == 26, "Big3 via super {%ld %ld %ld}", db.a, db.b, db.c);
#if defined(__x86_64__)
    Big3 (*sendBig)(id, SEL, long) = (Big3 (*)(id, SEL, long))objc_msgSend_stret;
#else
    Big3 (*sendBig)(id, SEL, long) = (Big3 (*)(id, SEL, long))objc_msgSend;
#endif
    Big3 mb = sendBig(d, @selector(big3:), 7);
    CHECK(mb.a == 107 && mb.b == 14 && mb.c == 32, "objc_msgSend cast Big3 {%ld %ld %ld}", mb.a, mb.b, mb.c);
    Mixed16 mx = [b mixed16:21 d:1.25];
    CHECK(mx.i == 42 && mx.d == 2.5, "Mixed16 return {%d %g}", mx.i, mx.d);
    Big3 nilBig = [(Base *)nil big3:5];
    CHECK(nilBig.a == 0 && nilBig.b == 0 && nilBig.c == 0, "message to nil zeroes struct return");
    CGFloat (*sendF)(id, SEL) = (CGFloat (*)(id, SEL))objc_msgSend;
    CHECK(sendF(d, @selector(area)) == 21.5, "objc_msgSend cast double return");
    // NSInvocation with struct return and struct arg
    NSMethodSignature *sig = [d methodSignatureForSelector:@selector(rectByOffsetting:by:scale:flipped:)];
    NSInvocation *inv = [NSInvocation invocationWithMethodSignature:sig];
    inv.target = d; inv.selector = @selector(rectByOffsetting:by:scale:flipped:);
    NSPoint p = NSMakePoint(-1, -2); CGFloat sc = 2; BOOL fl = NO;
    [inv setArgument:&in atIndex:2]; [inv setArgument:&p atIndex:3]; [inv setArgument:&sc atIndex:4]; [inv setArgument:&fl atIndex:5];
    [inv invoke];
    NSRect invR; [inv getReturnValue:&invR];
    CHECK(NSEqualRects(invR, o2), "NSInvocation struct {%g %g %g %g}", invR.origin.x, invR.origin.y, invR.size.width, invR.size.height);
    NSInvocation *inv2 = [NSInvocation invocationWithMethodSignature:[d methodSignatureForSelector:@selector(big3:)]];
    inv2.target = d; inv2.selector = @selector(big3:);
    long arg3 = 3; [inv2 setArgument:&arg3 atIndex:2];
    [inv2 invoke];
    Big3 ib; [inv2 getReturnValue:&ib];
    CHECK(ib.a == 103 && ib.b == 6 && ib.c == 20, "NSInvocation Big3 {%ld %ld %ld}", ib.a, ib.b, ib.c);

    STEP("isKindOfClass / class names / selectors");
    CHECK([d isKindOfClass:[Base class]] && [d isKindOfClass:[NSObject class]], "isKindOfClass");
    CHECK(![d isMemberOfClass:[Base class]] && [d isMemberOfClass:[Derived class]], "isMemberOfClass");
    CHECK(![b isKindOfClass:[Derived class]], "base not derived");
    CHECK([Derived superclass] == [Base class] && [Derived isSubclassOfClass:[Base class]], "superclass");
    CHECK([NSStringFromClass([d class]) isEqualToString:@"Derived"], "NSStringFromClass");
    Class c = NSClassFromString(@"Derived");
    CHECK(c == [Derived class], "NSClassFromString");
    CHECK(NSClassFromString(@"NoSuchClassXYZ") == nil, "NSClassFromString nil");
    id dyn = [[c alloc] init];
    CHECK([[dyn name] isEqualToString:@"Derived"], "dynamic alloc via Class");
    SEL sel = NSSelectorFromString(@"echo:");
    CHECK(sel == @selector(echo:) && [NSStringFromSelector(sel) isEqualToString:@"echo:"], "NSSelectorFromString");
    Target *t = [Target new];
    #pragma clang diagnostic push
    #pragma clang diagnostic ignored "-Warc-performSelector-leaks"
    id r = [t performSelector:sel withObject:@"arg"];
    id r0 = [t performSelector:@selector(pair:with:) withObject:@"A" withObject:@"B"];
    [t performSelector:NSSelectorFromString(@"noArgs")];
    #pragma clang diagnostic pop
    CHECK([r isEqualToString:@"echo(arg)"] && [t.lastArg isEqualToString:@"arg"], "performSelector:withObject:");
    CHECK([r0 isEqualToString:@"A+B"] && t.noArgsCalls == 1, "performSelector 2 args");
    CHECK([t respondsToSelector:@selector(echo:)] && ![t respondsToSelector:@selector(nothing)], "respondsToSelector");
    CHECK([Target instancesRespondToSelector:@selector(noArgs)], "instancesRespondToSelector");
    CHECK(class_getInstanceMethod([Base class], @selector(boundsRect)) != NULL, "class_getInstanceMethod");
    CHECK(class_respondsToSelector([Base class], @selector(sum10:b:c:d:e:f:g:h:i:j:)), "class_respondsToSelector");
}

static void test_protocols_categories(void) {
    STEP("protocols / categories");
    Base *b = [Base new];
    Derived *d = [Derived new];
    CHECK([b conformsToProtocol:@protocol(Shape)] && [d conformsToProtocol:@protocol(Shape)], "conformsToProtocol");
    CHECK([b conformsToProtocol:@protocol(NSCopying)] && ![@"x" conformsToProtocol:@protocol(Shape)], "conformsToProtocol NSCopying");
    CHECK(![b respondsToSelector:@selector(corners)] && [d respondsToSelector:@selector(corners)], "optional method");
    CHECK(![d respondsToSelector:@selector(optionalNeverImplemented)], "optional unimplemented");
    id<Shape> sh = d;
    NSUInteger corners = [sh respondsToSelector:@selector(corners)] ? [sh corners] : 0;
    CHECK(corners == 4, "optional call");
    CHECK(protocol_conformsToProtocol(@protocol(Shape), @protocol(NSObject)), "protocol inheritance");
    CHECK([NSStringFromProtocol(@protocol(Shape)) isEqualToString:@"Shape"], "NSStringFromProtocol");
    CHECK([[@"abc" a64_reversed] isEqualToString:@"cba"], "NSString category");
    CHECK([[NSString a64_greeting] isEqualToString:@"hi from category"], "class category method");
    CHECK([[b categoryMethod] isEqualToString:@"cat:Base"] && [[d categoryMethod] isEqualToString:@"cat:Derived"], "own category");
}

static void test_arc(void) {
    STEP("ARC dealloc order / weak");
    eventLog[0] = 0;
    @autoreleasepool {
        Tracked *a = [[Tracked alloc] initWithIdent:@"A"];
        a.child = [[Tracked alloc] initWithIdent:@"B"];
        a.child.child = [[Tracked alloc] initWithIdent:@"C"];
        Tracked *x = [[Tracked alloc] initWithIdent:@"X"];
        (void)x.ident;
        x = nil;   // X freed right here
        logEvent("mark");
        a = nil;   // A, then B, then C
        logEvent("end");
    }
    CHECK(!strcmp(eventLog, "dealloc:X,mark,dealloc:A,dealloc:B,dealloc:C,end"), "dealloc order '%s'", eventLog);
    eventLog[0] = 0;
    {
        Tracked *s = [[Tracked alloc] initWithIdent:@"S"];
        (void)s;
    }
    CHECK(!strcmp(eventLog, "dealloc:S"), "scope end dealloc '%s'", eventLog);

    // autoreleased factory result: freed immediately (ARC return handshake) or at pool drain
    eventLog[0] = 0;
    @autoreleasepool { Tracked *f = [Tracked tracked:@"F"]; (void)f.ident; f = nil; logEvent("pool"); }
    CHECK(!strcmp(eventLog, "dealloc:F,pool") || !strcmp(eventLog, "pool,dealloc:F"), "autoreleased factory '%s'", eventLog);

    __weak id weakObj = nil;
    Base *holder = [Base new];
    @autoreleasepool {
        NSObject *o = [NSObject new];
        weakObj = o;
        holder.weakRef = o;
        CHECK(weakObj != nil && holder.weakRef == o, "weak set");
        o = nil;
    }
    CHECK(weakObj == nil, "__weak zeroed");
    CHECK(holder.weakRef == nil, "weak property zeroed");

    NSPointerArray *pa = [NSPointerArray weakObjectsPointerArray];
    @autoreleasepool { NSObject *o = [NSObject new]; [pa addPointer:(__bridge void *)o]; o = nil; }
    CHECK(pa.count == 1 && [pa pointerAtIndex:0] == NULL, "NSPointerArray weak entry zeroed");
    NSMapTable *mt = [NSMapTable strongToWeakObjectsMapTable];
    @autoreleasepool { NSObject *o = [NSObject new]; [mt setObject:o forKey:@"k"]; CHECK([mt objectForKey:@"k"] == o, "map table"); o = nil; }
    CHECK([mt objectForKey:@"k"] == nil, "NSMapTable weak value zeroed");

    // retain cycle broken by weak
    eventLog[0] = 0;
    @autoreleasepool {
        Tracked *p = [[Tracked alloc] initWithIdent:@"P"];
        __weak Tracked *wp = p;
        void (^blk)(void) = ^{ @autoreleasepool { Tracked *strong = wp; logEvent(strong ? "alive" : "gone"); } };
        blk();
        p = nil;
        blk();
    }
    CHECK(!strcmp(eventLog, "alive,dealloc:P,gone"), "weak capture '%s'", eventLog);
}

static void test_runtime(void) {
    STEP("swizzling / associated objects / forwarding");
    Swizzle *s = [Swizzle new];
    CHECK([[s original] isEqualToString:@"original"], "pre-swizzle");
    Method m1 = class_getInstanceMethod([Swizzle class], @selector(original));
    Method m2 = class_getInstanceMethod([Swizzle class], @selector(replacement));
    method_exchangeImplementations(m1, m2);
    CHECK([[s original] isEqualToString:@"swizzled+original"], "swizzled '%s'", [s original].UTF8String);
    method_exchangeImplementations(m1, m2);
    CHECK([[s original] isEqualToString:@"original"], "unswizzled");

    // swizzle a Foundation method on a Foundation class (via category method)
    Method u1 = class_getInstanceMethod([NSString class], @selector(a64_reversed));
    IMP oldImp = method_setImplementation(u1, imp_implementationWithBlock(^NSString *(NSString *me) { return @"replaced"; }));
    CHECK([[@"abc" a64_reversed] isEqualToString:@"replaced"], "imp_implementationWithBlock");
    method_setImplementation(u1, oldImp);
    CHECK([[@"abc" a64_reversed] isEqualToString:@"cba"], "restore IMP");

    static char key1, key2;
    Base *b = [Base new];
    objc_setAssociatedObject(b, &key1, @"assoc-value", OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    objc_setAssociatedObject(b, &key2, @42, OBJC_ASSOCIATION_COPY);
    CHECK([objc_getAssociatedObject(b, &key1) isEqualToString:@"assoc-value"], "associated object");
    CHECK([objc_getAssociatedObject(b, &key2) intValue] == 42, "associated copy");
    eventLog[0] = 0;
    @autoreleasepool {
        Base *tmp = [Base new];
        objc_setAssociatedObject(tmp, &key1, [[Tracked alloc] initWithIdent:@"assoc"], OBJC_ASSOCIATION_RETAIN);
        tmp = nil;
    }
    CHECK(!strcmp(eventLog, "dealloc:assoc"), "associated released with owner '%s'", eventLog);
    objc_setAssociatedObject(b, &key1, nil, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    CHECK(objc_getAssociatedObject(b, &key1) == nil, "associated cleared");

    Forwarder *f = [Forwarder new];
    f.helper = [Helper new];
    id fid = f;
    CHECK([[fid helpWith:@"me"] isEqualToString:@"helped:me"], "forwardingTargetForSelector");
    CHECK([fid invokeMe:7] == 21, "forwardInvocation");
    BOOL threw = NO;
    @try { [fid performSelector:@selector(nothingHere)]; } @catch (NSException *e) { threw = [e.name isEqualToString:NSInvalidArgumentException]; }
    CHECK(threw, "unrecognized selector exception");

    Dynamic *dy = [Dynamic new];
    #pragma clang diagnostic push
    #pragma clang diagnostic ignored "-Warc-performSelector-leaks"
    NSString *dr = [dy performSelector:NSSelectorFromString(@"lazyMethod:") withObject:@"q"];
    #pragma clang diagnostic pop
    CHECK([dr isEqualToString:@"dyn:q"] && dynImpCalls == 1, "resolveInstanceMethod");

    // build a class at runtime
    Class rc = objc_allocateClassPair([NSObject class], "A64RuntimeClass", 0);
    class_addMethod(rc, @selector(description), imp_implementationWithBlock(^NSString *(id me) { return @"<runtime class>"; }), "@@:");
    class_addIvar(rc, "_v", sizeof(long), 3, "q");
    objc_registerClassPair(rc);
    id ri = [rc new];
    CHECK([[ri description] isEqualToString:@"<runtime class>"], "objc_allocateClassPair");
    Ivar rv = class_getInstanceVariable(rc, "_v");
    *(long *)((__bridge void *)ri + ivar_getOffset(rv)) = 99;
    CHECK(*(long *)((__bridge void *)ri + ivar_getOffset(rv)) == 99, "runtime ivar");
}

static void test_description_copy_coding(void) {
    STEP("description / NSCopying / NSCoding");
    Base *b = [Base baseWithName:@"bob"];
    b.count = 3;
    NSString *desc = [NSString stringWithFormat:@"%@", b];
    CHECK([desc isEqualToString:@"<Base name=bob count=3>"], "description '%s'", desc.UTF8String);
    NSString *arrDesc = [@[b] description];
    CHECK([arrDesc containsString:@"<Base name=bob count=3>"], "description in array");
    Derived *d = [Derived baseWithName:@"dee"];
    CHECK([[d description] hasPrefix:@"<Derived "], "inherited description uses class");
    CHECK([[d class] isEqual:[Derived class]], "baseWithName instancetype");

    b.frame = NSMakeRect(5, 6, 7, 8);
    Base *c = [b copy];
    CHECK(c != b && [c isEqual:b] && NSEqualRects(c.frame, b.frame) && c->_publicIvar == b->_publicIvar, "NSCopying");
    Derived *dc = [d copy];
    CHECK([dc isMemberOfClass:[Derived class]], "copy preserves subclass");
    NSDictionary *dict = @{c: @"value"};   // needs NSCopying + hash/isEqual
    CHECK([dict[b] isEqualToString:@"value"], "custom key in dictionary");

    [b.items addObject:@"one"]; [b.items addObject:@2];
    NSError *err = nil;
    NSData *data = [NSKeyedArchiver archivedDataWithRootObject:b requiringSecureCoding:YES error:&err];
    CHECK(data.length > 0 && !err, "archive %s", err.description.UTF8String);
    Base *u = [NSKeyedUnarchiver unarchivedObjectOfClass:[Base class] fromData:data error:&err];
    CHECK(u && !err, "unarchive %s", err.description.UTF8String);
    CHECK([u.copiedName isEqualToString:@"bob"] && u.count == 3 && NSEqualRects(u.frame, NSMakeRect(5, 6, 7, 8)), "unarchived fields");
    CHECK(u.items.count == 2 && [u.items[0] isEqualToString:@"one"] && [u.items[1] intValue] == 2 && u.enabled, "unarchived items");
    NSData *arr = [NSKeyedArchiver archivedDataWithRootObject:@[@1, @"s", @{@"k": @[@2.5]}] requiringSecureCoding:YES error:&err];
    NSArray *ua = [NSKeyedUnarchiver unarchivedObjectOfClasses:[NSSet setWithObjects:[NSArray class], [NSDictionary class], [NSString class], [NSNumber class], nil] fromData:arr error:&err];
    CHECK([ua[2][@"k"][0] doubleValue] == 2.5, "archive Foundation graph");
}

static void test_blocks(void) {
    STEP("blocks");
    Base *b = [Base new];
    __block int calls = 0;
    int base = 10;
    b.adder = ^int(int x) { calls++; return x + base; };
    base = 1000;   // captured by value: block still sees 10
    CHECK(b.adder(5) == 15 && calls == 1, "block property");
    b.rectMaker = ^NSRect(CGFloat s) { return NSMakeRect(s, s * 2, s * 3, s * 4); };
    NSRect rr = b.rectMaker(1.5);
    CHECK(NSEqualRects(rr, NSMakeRect(1.5, 3, 4.5, 6)), "block returning NSRect");
    Pair2f (^pp)(float) = ^Pair2f(float f) { Pair2f p = { f, -f }; return p; };
    Pair2f pr = pp(2.5f);
    CHECK(pr.a == 2.5f && pr.b == -2.5f, "block returning small float struct");
    NSRange (^rangeBlk)(NSUInteger) = ^NSRange(NSUInteger n) { return NSMakeRange(n, n * 2); };
    NSRange rg = rangeBlk(4);
    CHECK(rg.location == 4 && rg.length == 8, "block returning NSRange");

    // stored and invoked later, after the creating frame is gone
    NSMutableArray *later = [NSMutableArray array];
    for (int i = 0; i < 5; i++) {
        NSString *tag = [NSString stringWithFormat:@"b%d", i];
        [later addObject:^NSString *{ return [tag stringByAppendingFormat:@"/%d", i * i]; }];
    }
    NSMutableString *joined = [NSMutableString string];
    for (NSString *(^blk)(void) in later) [joined appendString:blk()];
    CHECK([joined isEqualToString:@"b0/0b1/1b2/4b3/9b4/16"], "stored blocks '%s'", joined.UTF8String);

    // __block mutation and object capture
    __block NSMutableArray *acc = [NSMutableArray array];
    void (^push)(id) = ^(id o) { [acc addObject:o]; };
    push(@1); push(@"two");
    CHECK(acc.count == 2, "__block object");
    __block int counter = 0;
    void (^inc)(void) = ^{ counter++; };
    void (^incCopy)(void) = [inc copy];
    inc(); incCopy(); incCopy();
    CHECK(counter == 3, "__block shared after copy %d", counter);

    // recursion through a __block variable
    __block long (^fact)(int);
    __weak __block long (^weakFact)(int);
    fact = ^long(int n) { return n <= 1 ? 1 : n * weakFact(n - 1); };
    weakFact = fact;
    CHECK(fact(10) == 3628800, "recursive block");

    // block passed to a C function defined in this program
    int k = 3;
    CHECK(applyTwice(^int(int v) { return v * k; }, 2) == 18, "block to app C fn");
    Vec4 v = makeVecWith(^Vec4(double s) { Vec4 r = { s, s + 1, s + 2, s + 3 }; return r; }, 10);
    CHECK(v.x == 10 && v.w == 13, "block returning 32-byte HFA struct via C fn");
    Big3 (^big)(long) = ^Big3(long s) { Big3 r = { s, -s, s * k }; return r; };
    Big3 b3 = big(4);
    CHECK(b3.a == 4 && b3.b == -4 && b3.c == 12, "block returning Big3 (x8)");
    Big3 b4 = makeBig3With(big, 6);
    CHECK(b4.a == 6 && b4.b == -6 && b4.c == 18, "block returning Big3 via C fn");
    __block int ncalls = 0;
    callNTimes(4, ^(int i) { ncalls += i; });
    CHECK(ncalls == 6, "callNTimes");

    // block passed to Foundation / libSystem
    NSArray *nums = @[@5, @3, @9, @1];
    NSUInteger idx = [nums indexOfObjectPassingTest:^BOOL(NSNumber *n, NSUInteger i, BOOL *stop) { return n.intValue > 6; }];
    CHECK(idx == 2, "indexOfObjectPassingTest");
    NSIndexSet *is = [nums indexesOfObjectsPassingTest:^BOOL(NSNumber *n, NSUInteger i, BOOL *stop) { return n.intValue < 6; }];
    CHECK(is.count == 3, "indexesOfObjectsPassingTest");
    NSArray *sorted = [nums sortedArrayWithOptions:NSSortConcurrent usingComparator:^NSComparisonResult(id a, id bb) { return [bb compare:a]; }];
    CHECK([sorted[0] intValue] == 9 && [sorted[3] intValue] == 1, "concurrent sort descending");
    int carr[] = { 5, 2, 8, 1 };
    qsort_b(carr, 4, sizeof(int), ^int(const void *a, const void *bb) { return cmpBlockCaller(a, bb); });
    CHECK(carr[0] == 1 && carr[3] == 8, "qsort_b");
    __block int enumCount = 0;
    [@"line1\nline2\nline3" enumerateLinesUsingBlock:^(NSString *line, BOOL *stop) { enumCount++; }];
    CHECK(enumCount == 3, "enumerateLinesUsingBlock");
    __block int mainCount = 0;
    dispatch_sync(dispatch_get_global_queue(0, 0), ^{ mainCount = k * 100; });
    CHECK(mainCount == 300, "dispatch_sync block");

    // NSInvocation of a block-typed property getter, and block as id in a collection
    id blkObj = b.adder;
    CHECK([blkObj isKindOfClass:[NSObject class]] && [NSStringFromClass([blkObj class]) containsString:@"Block"], "block is an object '%s'", NSStringFromClass([blkObj class]).UTF8String);
    NSDictionary *table = @{@"double": ^int(int x) { return x * 2; }, @"neg": ^int(int x) { return -x; }};
    int (^dbl)(int) = table[@"double"];
    int (^neg)(int) = table[@"neg"];
    CHECK(dbl(21) == 42 && neg(5) == -5, "blocks in dictionary");
}

// The class objects the program's own code addresses directly (the _OBJC_CLASS_$_ symbol,
// as compilers emit for classes defined in the same image) are the runtime's classes, not
// copies: an object made from the symbol is a normal instance, the runtime finds the class
// by name, and messages to it work.
extern char DerivedClassSymbol __asm__("_OBJC_CLASS_$_Derived");
extern char BaseMetaSymbol __asm__("_OBJC_METACLASS_$_Base");
static void test_class_identity(void) {
    STEP("class identity");
    Class sym = (__bridge Class)(void *)&DerivedClassSymbol;
    CHECK(sym == [Derived class], "_OBJC_CLASS_$_Derived %p, [Derived class] %p", (void *)&DerivedClassSymbol, (__bridge void *)[Derived class]);
    CHECK(objc_getClass("Derived") == sym, "objc_getClass(\"Derived\") is not the class symbol");
    CHECK(NSClassFromString(@"Derived") == sym, "NSClassFromString");
    CHECK((__bridge Class)(void *)&BaseMetaSymbol == object_getClass([Base class]), "metaclass symbol");
    id o = [[sym alloc] init];
    CHECK(o && object_getClass(o) == [Derived class] && [o isKindOfClass:[Base class]], "instance of the class symbol");
    CHECK([[sym description] isEqualToString:@"Derived"], "class description '%s'", [[sym description] UTF8String]);
    CHECK(class_getSuperclass(sym) == [Base class], "superclass");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IOLBF, 0);
        test_load_initialize();
        test_class_identity();
        test_properties();
        test_inheritance();
        test_protocols_categories();
        test_arc();
        test_runtime();
        test_description_copy_coding();
        test_blocks();
        if (fails) printf("FAILED: %d failure(s)\n", fails);
        else printf("ALL PASSED: 0 failure(s)\n");
    }
    return fails ? 1 : 0;
}
