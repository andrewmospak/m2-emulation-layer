// Objective-C message sends: NSMutableArray / NSNumber / NSMutableDictionary / a custom class.
#import <Foundation/Foundation.h>
@interface Acc : NSObject { long _v; }
- (void)add:(long)x;
- (long)value;
@end
@implementation Acc
- (void)add:(long)x { _v += x ^ (_v >> 3); }
- (long)value { return _v; }
@end
int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 300000;
    @autoreleasepool {
        NSMutableArray *a = [NSMutableArray array];
        NSMutableDictionary *d = [NSMutableDictionary dictionary];
        Acc *acc = [Acc new];
        for (int i = 0; i < n; i++) {
            NSNumber *num = [NSNumber numberWithInt:i * 3];
            [a addObject:num];
            if (!(i % 16)) d[@(i % 1000)] = num;
            [acc add:[num longValue]];
            for (int k = 0; k < 4; k++) [acc add:k];
        }
        long s = 0;
        for (NSNumber *num in a) s += [num intValue];
        for (NSUInteger i = 0; i < [a count]; i += 2) s ^= [[a objectAtIndex:i] longValue];
        printf("count=%lu dict=%lu sum=%ld acc=%ld\n", (unsigned long)[a count], (unsigned long)[d count], s, [acc value]);
    }
    return 0;
}
