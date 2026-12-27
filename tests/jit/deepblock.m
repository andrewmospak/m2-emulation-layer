// Recursive walk of nested NSArrays with -enumerateObjectsUsingBlock: (native -> guest block at each level).
#import <Foundation/Foundation.h>
static long walk(id o) {
    if (![o isKindOfClass:[NSArray class]]) return [o longValue];
    __block long s = 0;
    [(NSArray *)o enumerateObjectsUsingBlock:^(id x, NSUInteger i, BOOL *stop) { s += walk(x); }];
    return s;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        int d = argc > 1 ? atoi(argv[1]) : 100;
        id t = @1;
        for (int i = 0; i < d; i++) t = @[t, @(i)];
        printf("depth %d sum %ld\n", d, walk(t));
    }
    return 0;
}
