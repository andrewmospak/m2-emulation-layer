// foundation_basics.m - Foundation / libdispatch / blocks exercise (no GUI).
// Prints "ALL PASSED: 0 failure(s)" and exits 0 on success.
#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>   // NSRect helpers on NSValue (valueWithRect:)
#include <stdio.h>
#include <unistd.h>

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); fflush(stdout); } } while (0)
#define STEP(name) do { printf("-- %s\n", name); fflush(stdout); } while (0)

static void test_strings(void) {
    STEP("NSString");
    NSString *obj = @"obj";
    NSString *s = [NSString stringWithFormat:@"%@ %d %.2f %s %ld %lu %x", obj, -42, 3.25, "cstr", -1234567890123L, 9876543210UL, 0xbeef];
    CHECK([s isEqualToString:@"obj -42 3.25 cstr -1234567890123 9876543210 beef"], "stringWithFormat got '%s'", s.UTF8String);
    NSString *mixed = [NSString stringWithFormat:@"%d|%f|%d|%f|%d|%f|%d|%f|%d|%f|%@", 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, @"end"];
    CHECK([mixed isEqualToString:@"1|1.500000|2|2.500000|3|3.500000|4|4.500000|5|5.500000|end"], "mixed varargs '%s'", mixed.UTF8String);
    CHECK(strcmp(s.UTF8String, "obj -42 3.25 cstr -1234567890123 9876543210 beef") == 0, "UTF8String");
    NSString *h = @"hello, world";
    CHECK(h.length == 12, "length %lu", (unsigned long)h.length);
    CHECK([[h substringFromIndex:7] isEqualToString:@"world"], "substringFromIndex");
    CHECK([[h substringToIndex:5] isEqualToString:@"hello"], "substringToIndex");
    CHECK([[h substringWithRange:NSMakeRange(2, 3)] isEqualToString:@"llo"], "substringWithRange");
    NSArray *parts = [@"a,b,,c" componentsSeparatedByString:@","];
    CHECK(parts.count == 4 && [parts[3] isEqualToString:@"c"] && [parts[2] length] == 0, "componentsSeparatedByString count=%lu", (unsigned long)parts.count);
    CHECK([[parts componentsJoinedByString:@"-"] isEqualToString:@"a-b--c"], "componentsJoinedByString");
    CHECK([h hasPrefix:@"hell"] && [h hasSuffix:@"rld"], "prefix/suffix");
    CHECK([[h uppercaseString] isEqualToString:@"HELLO, WORLD"], "uppercaseString");
    CHECK([@"  x  " stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]].length == 1, "trim");
    CHECK([@"42" intValue] == 42 && [@"2.5" doubleValue] == 2.5, "intValue/doubleValue");
    NSString *uni = @"caf\u00e9 \u2603";
    CHECK(uni.length == 6 && strlen(uni.UTF8String) == 9, "unicode len=%lu utf8=%zu", (unsigned long)uni.length, strlen(uni.UTF8String));
    CHECK([uni characterAtIndex:5] == 0x2603, "characterAtIndex");

    NSMutableString *m = [NSMutableString string];
    for (int i = 0; i < 5; i++) [m appendFormat:@"%d:%@;", i, @(i * i)];
    CHECK([m isEqualToString:@"0:0;1:1;2:4;3:9;4:16;"], "appendFormat '%s'", m.UTF8String);
    [m appendString:@"!"];
    [m insertString:@">" atIndex:0];
    [m replaceOccurrencesOfString:@";" withString:@"," options:0 range:NSMakeRange(0, m.length)];
    CHECK([m isEqualToString:@">0:0,1:1,2:4,3:9,4:16,!"], "mutations '%s'", m.UTF8String);

    STEP("NSRange");
    NSRange r = [h rangeOfString:@"world"];
    CHECK(r.location == 7 && r.length == 5, "rangeOfString {%lu,%lu}", (unsigned long)r.location, (unsigned long)r.length);
    NSRange nf = [h rangeOfString:@"zzz"];
    CHECK(nf.location == NSNotFound && nf.length == 0, "rangeOfString not found");
    NSRange mr = NSMakeRange(3, 9);
    CHECK(NSMaxRange(mr) == 12 && NSLocationInRange(5, mr), "NSMakeRange/NSMaxRange");
    CHECK([NSStringFromRange(mr) isEqualToString:@"{3, 9}"], "NSStringFromRange '%s'", NSStringFromRange(mr).UTF8String);
    NSRange back = NSRangeFromString(@"{4, 6}");
    CHECK(back.location == 4 && back.length == 6, "NSRangeFromString");
    NSRange inter = NSIntersectionRange(NSMakeRange(0, 10), NSMakeRange(5, 10));
    CHECK(inter.location == 5 && inter.length == 5, "NSIntersectionRange");
}

static void test_collections(void) {
    STEP("NSArray");
    NSArray *a = [NSArray arrayWithObjects:@"pear", @"apple", @"fig", @"banana", nil];
    CHECK(a.count == 4, "arrayWithObjects count %lu", (unsigned long)a.count);
    NSArray *lit = @[@3, @1, @2, @10, @-5];
    CHECK(lit.count == 5 && [lit[3] intValue] == 10, "literal array");
    int sum = 0;
    for (NSNumber *n in lit) sum += n.intValue;
    CHECK(sum == 11, "for-in sum %d", sum);
    __block int bsum = 0;
    __block NSUInteger lastIdx = 0;
    [lit enumerateObjectsUsingBlock:^(NSNumber *n, NSUInteger idx, BOOL *stop) { bsum += n.intValue * (int)(idx + 1); lastIdx = idx; }];
    CHECK(bsum == 3 + 2 + 6 + 40 - 25 && lastIdx == 4, "enumerateObjectsUsingBlock %d", bsum);
    __block int stopped = 0;
    [lit enumerateObjectsUsingBlock:^(id n, NSUInteger idx, BOOL *stop) { stopped++; if (idx == 1) *stop = YES; }];
    CHECK(stopped == 2, "enumerate stop %d", stopped);
    NSArray *sorted = [lit sortedArrayUsingComparator:^NSComparisonResult(NSNumber *x, NSNumber *y) { return [x compare:y]; }];
    CHECK([[sorted componentsJoinedByString:@","] isEqualToString:@"-5,1,2,3,10"], "sortedArrayUsingComparator '%s'", [sorted componentsJoinedByString:@","].UTF8String);
    NSArray *ssorted = [a sortedArrayUsingSelector:@selector(compare:)];
    CHECK([ssorted[0] isEqualToString:@"apple"] && [ssorted[3] isEqualToString:@"pear"], "sortedArrayUsingSelector");
    NSArray *filt = [a filteredArrayUsingPredicate:[NSPredicate predicateWithFormat:@"length > 3"]];
    CHECK(filt.count == 3 && ![filt containsObject:@"fig"], "predicate length>3 count %lu", (unsigned long)filt.count);
    NSArray *filt2 = [lit filteredArrayUsingPredicate:[NSPredicate predicateWithFormat:@"SELF >= %d", 2]];
    CHECK(filt2.count == 3, "predicate SELF>=2 count %lu", (unsigned long)filt2.count);
    NSArray *filt3 = [a filteredArrayUsingPredicate:[NSPredicate predicateWithBlock:^BOOL(NSString *o, NSDictionary *b) { return [o containsString:@"an"]; }]];
    CHECK(filt3.count == 1 && [filt3[0] isEqualToString:@"banana"], "predicateWithBlock");
    CHECK([a indexOfObject:@"fig"] == 2, "indexOfObject");
    NSArray *mapped = [a valueForKey:@"uppercaseString"];
    CHECK([mapped[1] isEqualToString:@"APPLE"], "valueForKey on array (KVC)");
    NSNumber *maxv = [lit valueForKeyPath:@"@max.self"];
    CHECK(maxv.intValue == 10, "@max KVC");
    NSMutableArray *ma = [NSMutableArray array];
    for (int i = 0; i < 1000; i++) [ma addObject:@(i)];
    [ma removeObjectsInRange:NSMakeRange(0, 500)];
    [ma insertObject:@"x" atIndex:0];
    CHECK(ma.count == 501 && [ma[1] intValue] == 500, "NSMutableArray");

    STEP("NSDictionary");
    NSDictionary *d = @{@"one": @1, @"two": @2.0, @"three": @"3", @"list": @[@1, @2]};
    CHECK(d.count == 4 && [d[@"one"] intValue] == 1 && [d[@"two"] doubleValue] == 2.0, "dict literal");
    CHECK([d[@"list"] count] == 2 && d[@"missing"] == nil, "dict lookup");
    NSDictionary *d2 = [NSDictionary dictionaryWithObjectsAndKeys:@"v1", @"k1", @"v2", @"k2", @42, @"k3", nil];
    CHECK(d2.count == 3 && [d2[@"k3"] intValue] == 42 && [d2[@"k1"] isEqualToString:@"v1"], "dictionaryWithObjectsAndKeys");
    NSArray *keys = [d2.allKeys sortedArrayUsingSelector:@selector(compare:)];
    CHECK([[keys componentsJoinedByString:@""] isEqualToString:@"k1k2k3"], "allKeys");
    __block int kc = 0;
    [d enumerateKeysAndObjectsUsingBlock:^(id k, id v, BOOL *stop) { kc++; }];
    CHECK(kc == 4, "enumerateKeysAndObjectsUsingBlock");
    NSMutableDictionary *md = [NSMutableDictionary dictionary];
    for (int i = 0; i < 100; i++) md[[NSString stringWithFormat:@"k%d", i]] = @(i);
    [md removeObjectForKey:@"k5"];
    CHECK(md.count == 99 && [md[@"k77"] intValue] == 77, "NSMutableDictionary");
    NSSet *set = [NSSet setWithArray:@[@1, @2, @2, @3]];
    CHECK(set.count == 3 && [set containsObject:@2], "NSSet");

    STEP("NSNumber");
    NSNumber *f = @(3.5);
    CHECK(f.doubleValue == 3.5 && f.intValue == 3, "@(3.5)");
    int iv = 7; NSNumber *bi = @(iv * 6);
    CHECK(bi.intValue == 42, "boxed expr");
    NSNumber *ll = @(0x123456789ALL);
    CHECK(ll.longLongValue == 0x123456789ALL, "long long");
    NSNumber *bo = @YES; CHECK(bo.boolValue, "@YES");
    NSNumber *ch = @'A'; CHECK(ch.charValue == 'A', "@'A'");
    NSNumber *fl = @2.5f; CHECK(fl.floatValue == 2.5f, "@2.5f");
    CHECK([@1 compare:@2] == NSOrderedAscending, "compare");
    NSString *nf = [NSString stringWithFormat:@"%@", @(1.25)];
    CHECK([nf isEqualToString:@"1.25"], "%%@ number");
    NSDecimalNumber *dn = [NSDecimalNumber decimalNumberWithString:@"1.10"];
    NSDecimalNumber *dsum = [dn decimalNumberByAdding:[NSDecimalNumber decimalNumberWithString:@"2.20"]];
    CHECK([dsum.stringValue isEqualToString:@"3.3"], "NSDecimalNumber '%s'", dsum.stringValue.UTF8String);
}

static void test_values(void) {
    STEP("NSValue / geometry");
    NSRect r = NSMakeRect(10.5, 20, 300, 400.25);
    NSValue *v = [NSValue valueWithRect:r];
    NSRect r2 = v.rectValue;
    CHECK(NSEqualRects(r, r2), "rectValue {%g,%g,%g,%g}", r2.origin.x, r2.origin.y, r2.size.width, r2.size.height);
    NSValue *pv = [NSValue valueWithPoint:NSMakePoint(-1.5, 2.75)];
    NSPoint p = pv.pointValue;
    CHECK(p.x == -1.5 && p.y == 2.75, "pointValue");
    NSValue *sv = [NSValue valueWithSize:NSMakeSize(8, 9)];
    CHECK(sv.sizeValue.width == 8 && sv.sizeValue.height == 9, "sizeValue");
    NSValue *rv = [NSValue valueWithRange:NSMakeRange(11, 22)];
    CHECK(rv.rangeValue.location == 11 && rv.rangeValue.length == 22, "rangeValue");
    CHECK([v isEqualToValue:[NSValue valueWithRect:r]], "isEqualToValue");
    NSString *rs = NSStringFromRect(r);
    CHECK([rs isEqualToString:@"{{10.5, 20}, {300, 400.25}}"], "NSStringFromRect '%s'", rs.UTF8String);
    NSRect r3 = NSRectFromString(@"{{1, 2}, {3, 4}}");
    CHECK(r3.origin.x == 1 && r3.origin.y == 2 && r3.size.width == 3 && r3.size.height == 4, "NSRectFromString");
    CHECK([NSStringFromPoint(NSMakePoint(1, 2)) isEqualToString:@"{1, 2}"], "NSStringFromPoint");
    CHECK([NSStringFromSize(NSMakeSize(5, 6)) isEqualToString:@"{5, 6}"], "NSStringFromSize");
    NSRect ins = NSInsetRect(r, 10, 20);
    CHECK(ins.origin.x == 20.5 && ins.size.height == 360.25, "NSInsetRect");
    NSRect u = NSUnionRect(NSMakeRect(0, 0, 1, 1), NSMakeRect(5, 5, 1, 1));
    CHECK(NSEqualRects(u, NSMakeRect(0, 0, 6, 6)), "NSUnionRect");
    CHECK(NSPointInRect(NSMakePoint(15, 25), r) && !NSPointInRect(NSMakePoint(0, 0), r), "NSPointInRect");
    CHECK(NSMidX(r) == 160.5 && NSMaxY(r) == 420.25, "NSMidX/NSMaxY");
    CGRect cg = CGRectMake(1, 2, 3, 4);
    CHECK(CGRectGetMaxX(cg) == 4 && CGRectContainsPoint(cg, CGPointMake(2, 3)), "CGRect fns");
    CGAffineTransform t = CGAffineTransformMakeScale(2, 3);
    CGPoint tp = CGPointApplyAffineTransform(CGPointMake(1, 1), t);
    CHECK(tp.x == 2 && tp.y == 3, "CGAffineTransform");
}

static void test_data_files(void) {
    STEP("NSData / NSFileManager");
    const char bytes[] = "binary\0data\x01\x02\xff";
    NSData *d = [NSData dataWithBytes:bytes length:sizeof bytes];
    CHECK(d.length == sizeof bytes && memcmp(d.bytes, bytes, sizeof bytes) == 0, "NSData bytes");
    NSMutableData *md = [NSMutableData dataWithData:d];
    [md appendBytes:"tail" length:4];
    CHECK(md.length == sizeof bytes + 4, "NSMutableData");
    NSData *b64 = [[d base64EncodedStringWithOptions:0] dataUsingEncoding:NSUTF8StringEncoding];
    NSData *dec = [[NSData alloc] initWithBase64EncodedData:b64 options:0];
    CHECK([dec isEqualToData:d], "base64 round trip");
    NSString *dir = NSTemporaryDirectory();
    CHECK(dir.length > 0, "NSTemporaryDirectory");
    NSString *path = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"a64run_objc_%d.txt", getpid()]];
    NSString *content = @"line1\nline2 \u00e9\n";
    NSError *err = nil;
    BOOL ok = [content writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:&err];
    CHECK(ok && err == nil, "writeToFile %s", err.description.UTF8String);
    NSFileManager *fm = [NSFileManager defaultManager];
    CHECK([fm fileExistsAtPath:path], "fileExistsAtPath");
    NSDictionary *attrs = [fm attributesOfItemAtPath:path error:&err];
    CHECK([attrs fileSize] == strlen(content.UTF8String), "fileSize %llu", [attrs fileSize]);
    NSString *readBack = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
    CHECK([readBack isEqualToString:content], "read back");
    NSData *fd = [NSData dataWithContentsOfFile:path];
    CHECK(fd.length == strlen(content.UTF8String), "dataWithContentsOfFile");
    NSString *sub = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"a64run_objc_dir_%d", getpid()]];
    CHECK([fm createDirectoryAtPath:sub withIntermediateDirectories:YES attributes:nil error:&err], "createDirectory");
    CHECK([fm copyItemAtPath:path toPath:[sub stringByAppendingPathComponent:@"copy.txt"] error:&err], "copyItem %s", err.description.UTF8String);
    NSArray *listing = [fm contentsOfDirectoryAtPath:sub error:&err];
    CHECK(listing.count == 1 && [listing[0] isEqualToString:@"copy.txt"], "contentsOfDirectory");
    CHECK([fm removeItemAtPath:sub error:&err] && [fm removeItemAtPath:path error:&err], "removeItem");
    CHECK(![fm fileExistsAtPath:path], "removed");
    CHECK([[path lastPathComponent] hasPrefix:@"a64run_objc_"] && [[path pathExtension] isEqualToString:@"txt"], "path utils");
    NSURL *url = [NSURL URLWithString:@"https://example.com/a/b?q=1#f"];
    CHECK([url.host isEqualToString:@"example.com"] && [url.path isEqualToString:@"/a/b"] && [url.query isEqualToString:@"q=1"], "NSURL");
}

static void test_dates_json(void) {
    STEP("NSDate / NSDateFormatter");
    NSDate *d = [NSDate dateWithTimeIntervalSince1970:1700000000];
    NSDateFormatter *fmt = [[NSDateFormatter alloc] init];
    fmt.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
    fmt.timeZone = [NSTimeZone timeZoneForSecondsFromGMT:0];
    fmt.dateFormat = @"yyyy-MM-dd HH:mm:ss";
    NSString *ds = [fmt stringFromDate:d];
    CHECK([ds isEqualToString:@"2023-11-14 22:13:20"], "stringFromDate '%s'", ds.UTF8String);
    NSDate *parsed = [fmt dateFromString:@"2000-01-01 00:00:00"];
    CHECK(parsed && parsed.timeIntervalSince1970 == 946684800, "dateFromString %f", parsed.timeIntervalSince1970);
    NSDate *now = [NSDate date];
    CHECK(now.timeIntervalSince1970 > 1700000000, "NSDate date");
    CHECK([[d dateByAddingTimeInterval:60] timeIntervalSinceDate:d] == 60, "dateByAddingTimeInterval");
    NSCalendar *cal = [NSCalendar calendarWithIdentifier:NSCalendarIdentifierGregorian];
    cal.timeZone = fmt.timeZone;
    NSDateComponents *c = [cal components:NSCalendarUnitYear | NSCalendarUnitMonth | NSCalendarUnitDay fromDate:d];
    CHECK(c.year == 2023 && c.month == 11 && c.day == 14, "NSCalendar components");
    NSISO8601DateFormatter *iso = [[NSISO8601DateFormatter alloc] init];
    CHECK([[iso stringFromDate:d] isEqualToString:@"2023-11-14T22:13:20Z"], "ISO8601");

    STEP("NSJSONSerialization");
    NSDictionary *obj = @{@"name": @"a64run", @"n": @42, @"pi": @3.5, @"ok": @YES, @"arr": @[@1, @"two", [NSNull null]], @"nested": @{@"k": @"v"}};
    NSError *err = nil;
    NSData *json = [NSJSONSerialization dataWithJSONObject:obj options:NSJSONWritingSortedKeys error:&err];
    CHECK(json && !err, "dataWithJSONObject");
    NSString *js = [[NSString alloc] initWithData:json encoding:NSUTF8StringEncoding];
    CHECK([js isEqualToString:@"{\"arr\":[1,\"two\",null],\"n\":42,\"name\":\"a64run\",\"nested\":{\"k\":\"v\"},\"ok\":true,\"pi\":3.5}"], "json text '%s'", js.UTF8String);
    id back = [NSJSONSerialization JSONObjectWithData:json options:0 error:&err];
    CHECK([back isKindOfClass:[NSDictionary class]] && [back isEqual:obj], "JSON round trip");
    id bad = [NSJSONSerialization JSONObjectWithData:[@"{bad" dataUsingEncoding:NSUTF8StringEncoding] options:0 error:&err];
    CHECK(bad == nil && err != nil, "JSON parse error reported");
    NSData *plist = [NSPropertyListSerialization dataWithPropertyList:@{@"a": @[@1]} format:NSPropertyListBinaryFormat_v1_0 options:0 error:&err];
    id pback = [NSPropertyListSerialization propertyListWithData:plist options:0 format:NULL error:&err];
    CHECK([pback[@"a"][0] intValue] == 1, "plist round trip");

    STEP("NSLog (stderr)");
    NSLog(@"NSLog test: %@ %d %.1f", @"str", 5, 2.5);
}

static void test_exceptions(void) {
    STEP("exceptions");
    int caught = 0, fin = 0;
    @try {
        [NSException raise:@"TestException" format:@"value %d %@", 7, @"x"];
        CHECK(0, "not reached after raise");
    } @catch (NSException *e) {
        caught++;
        CHECK([e.name isEqualToString:@"TestException"] && [e.reason isEqualToString:@"value 7 x"], "raise:format: name/reason '%s'", e.reason.UTF8String);
    } @finally { fin++; }
    CHECK(caught == 1 && fin == 1, "caught=%d fin=%d", caught, fin);
    @try {
        @throw [NSException exceptionWithName:@"Custom" reason:@"r" userInfo:@{@"k": @1}];
    } @catch (NSException *e) {
        caught++;
        CHECK([e.userInfo[@"k"] intValue] == 1, "userInfo");
    }
    @try {
        NSArray *a = @[@1];
        (void)[a objectAtIndex:5];
    } @catch (NSException *e) {
        caught++;
        CHECK([e.name isEqualToString:NSRangeException], "Foundation-thrown range exception '%s'", e.name.UTF8String);
    }
    @try {
        @try { @throw @"a string object"; }
        @finally { fin++; }
    } @catch (NSString *s) {
        caught++;
        CHECK([s isEqualToString:@"a string object"], "throw non-NSException");
    }
    // rethrow through a nested frame
    @try {
        @try { [NSException raise:@"Inner" format:@"i"]; }
        @catch (NSException *e) { @throw; }
    } @catch (NSException *e) { caught++; CHECK([e.name isEqualToString:@"Inner"], "rethrow"); }
    CHECK(caught == 5 && fin == 2, "exception totals caught=%d fin=%d", caught, fin);
}

static int once_count = 0;
static void test_dispatch(void) {
    STEP("dispatch");
    __block int counter = 0;
    __block long total = 0;
    int captured = 100;
    dispatch_group_t g = dispatch_group_create();
    dispatch_queue_t q = dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0);
    dispatch_queue_t serial = dispatch_queue_create("a64run.test.serial", DISPATCH_QUEUE_SERIAL);
    for (int i = 0; i < 50; i++) {
        dispatch_group_async(g, q, ^{
            long v = captured + i;
            dispatch_sync(serial, ^{ counter++; total += v; });
        });
    }
    long w = dispatch_group_wait(g, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
    CHECK(w == 0, "dispatch_group_wait timed out");
    CHECK(counter == 50 && total == 50 * 100 + 49 * 50 / 2, "group counter=%d total=%ld", counter, total);

    __block int asyncDone = 0;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    dispatch_async(q, ^{ asyncDone = captured + 1; dispatch_semaphore_signal(sem); });
    CHECK(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0 && asyncDone == 101, "dispatch_async + semaphore");

    __block long applySum = 0;
    dispatch_apply(100, q, ^(size_t idx) { dispatch_sync(serial, ^{ applySum += (long)idx; }); });
    CHECK(applySum == 4950, "dispatch_apply %ld", applySum);

    static dispatch_once_t once;
    for (int i = 0; i < 3; i++) dispatch_once(&once, ^{ once_count++; });
    CHECK(once_count == 1, "dispatch_once %d", once_count);

    STEP("NSOperationQueue");
    NSOperationQueue *oq = [[NSOperationQueue alloc] init];
    oq.maxConcurrentOperationCount = 4;
    __block int ops = 0;
    NSLock *lock = [[NSLock alloc] init];
    for (int i = 0; i < 20; i++) [oq addOperationWithBlock:^{ [lock lock]; ops++; [lock unlock]; }];
    NSBlockOperation *bop = [NSBlockOperation blockOperationWithBlock:^{ [lock lock]; ops += 100; [lock unlock]; }];
    [oq addOperation:bop];
    [oq waitUntilAllOperationsAreFinished];
    CHECK(ops == 120, "NSOperationQueue ops=%d", ops);

    STEP("NSThread");
    __block BOOL ranOnThread = NO;
    NSCondition *cond = [[NSCondition alloc] init];
    NSThread *th = [[NSThread alloc] initWithBlock:^{ [cond lock]; ranOnThread = ![NSThread isMainThread]; [cond signal]; [cond unlock]; }];
    [cond lock];
    [th start];
    while (!ranOnThread) if (![cond waitUntilDate:[NSDate dateWithTimeIntervalSinceNow:5]]) break;
    [cond unlock];
    CHECK(ranOnThread, "NSThread block");
}

static void test_runloop(void) {
    STEP("NSTimer / run loop / notifications");
    __block int fired = 0;
    NSTimer *t = [NSTimer timerWithTimeInterval:0.02 repeats:YES block:^(NSTimer *timer) {
        fired++;
        if (fired >= 5) [timer invalidate];
    }];
    [[NSRunLoop currentRunLoop] addTimer:t forMode:NSDefaultRunLoopMode];
    NSDate *until = [NSDate dateWithTimeIntervalSinceNow:3];
    while (fired < 5 && [until timeIntervalSinceNow] > 0)
        [[NSRunLoop currentRunLoop] runMode:NSDefaultRunLoopMode beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.05]];
    CHECK(fired == 5, "NSTimer fired %d", fired);

    __block BOOL mainAsync = NO;
    dispatch_async(dispatch_get_main_queue(), ^{ mainAsync = YES; });
    until = [NSDate dateWithTimeIntervalSinceNow:3];
    while (!mainAsync && [until timeIntervalSinceNow] > 0)
        [[NSRunLoop currentRunLoop] runMode:NSDefaultRunLoopMode beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.05]];
    CHECK(mainAsync, "dispatch_async(main) drained by run loop");

    __block BOOL afterFired = NO;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 50 * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{ afterFired = YES; });
    until = [NSDate dateWithTimeIntervalSinceNow:3];
    while (!afterFired && [until timeIntervalSinceNow] > 0)
        [[NSRunLoop currentRunLoop] runMode:NSDefaultRunLoopMode beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.05]];
    CHECK(afterFired, "dispatch_after on main");

    NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
    __block int notes = 0;
    __block NSString *payload = nil;
    id obs = [nc addObserverForName:@"A64TestNote" object:nil queue:nil usingBlock:^(NSNotification *n) {
        notes++;
        payload = n.userInfo[@"v"];
    }];
    [nc postNotificationName:@"A64TestNote" object:nil userInfo:@{@"v": @"hello"}];
    [nc postNotificationName:@"OtherNote" object:nil];
    CHECK(notes == 1 && [payload isEqualToString:@"hello"], "notification notes=%d", notes);
    __block int mainQNotes = 0;
    id obs2 = [nc addObserverForName:@"A64TestNote" object:nil queue:[NSOperationQueue mainQueue] usingBlock:^(NSNotification *n) { mainQNotes++; }];
    [nc postNotificationName:@"A64TestNote" object:nil];
    until = [NSDate dateWithTimeIntervalSinceNow:3];
    while (mainQNotes == 0 && [until timeIntervalSinceNow] > 0)
        [[NSRunLoop currentRunLoop] runMode:NSDefaultRunLoopMode beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.05]];
    CHECK(mainQNotes == 1 && notes == 2, "notification on main queue %d", mainQNotes);
    [nc removeObserver:obs];
    [nc removeObserver:obs2];
    [nc postNotificationName:@"A64TestNote" object:nil];
    CHECK(notes == 2, "removeObserver");
}

// Optional KVO
@interface KVOTarget : NSObject
@property (nonatomic) int value;
@end
@implementation KVOTarget
@end
@interface KVOWatcher : NSObject
@property int seen;
@property int lastNew;
@end
@implementation KVOWatcher
- (void)observeValueForKeyPath:(NSString *)kp ofObject:(id)o change:(NSDictionary *)ch context:(void *)ctx {
    self.seen++;
    self.lastNew = [ch[NSKeyValueChangeNewKey] intValue];
}
@end

static void test_kvo(void) {
    STEP("KVO / KVC");
    KVOTarget *t = [KVOTarget new];
    KVOWatcher *w = [KVOWatcher new];
    [t addObserver:w forKeyPath:@"value" options:NSKeyValueObservingOptionNew context:NULL];
    t.value = 5;
    [t setValue:@9 forKey:@"value"];
    CHECK(w.seen == 2 && w.lastNew == 9 && t.value == 9, "KVO seen=%d last=%d", w.seen, w.lastNew);
    CHECK([[t valueForKey:@"value"] intValue] == 9, "KVC valueForKey");
    [t removeObserver:w forKeyPath:@"value"];
    t.value = 1;
    CHECK(w.seen == 2, "KVO removed");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IOLBF, 0);
        test_strings();
        test_collections();
        test_values();
        test_data_files();
        test_dates_json();
        test_exceptions();
        test_dispatch();
        test_runloop();
        test_kvo();
        if (fails) printf("FAILED: %d failure(s)\n", fails);
        else printf("ALL PASSED: 0 failure(s)\n");
    }
    return fails ? 1 : 0;
}
