// gui_hello.m - minimal AppKit app without a nib.
// Exits by itself after ~2 s. Prints window/content frames, drawRect: count
// and "GUI OK". With GUI_TEST_CLICK=1 it clicks the button programmatically
// and expects "ACTION FIRED".
#import <Cocoa/Cocoa.h>
#include <stdio.h>
#include <stdlib.h>

static int drawCount = 0;
static int actionCount = 0;
static int exitStatus = 1;

// Pixel probe: renders the view offscreen and returns RGB at (x, y), y measured
// from the TOP of the bitmap. Catches drawing calls that "run" but draw garbage.
static void pixelAt(NSView *v, NSBitmapImageRep *rep, int x, int y, CGFloat rgb[3]) {
    NSColor *c = [[rep colorAtX:x y:y] colorUsingColorSpace:[NSColorSpace sRGBColorSpace]];
    rgb[0] = c.redComponent; rgb[1] = c.greenComponent; rgb[2] = c.blueComponent;
}

@interface CircleView : NSView
@end
@implementation CircleView
- (void)drawRect:(NSRect)dirty {
    drawCount++;
    [[NSColor colorWithCalibratedRed:0.15 green:0.35 blue:0.6 alpha:1] setFill];
    NSRectFill(self.bounds);
    NSRect r = NSInsetRect(self.bounds, 20, 20);
    CGFloat d = MIN(r.size.width, r.size.height);
    NSRect circle = NSMakeRect(NSMidX(r) - d / 2, NSMidY(r) - d / 2, d, d);
    NSBezierPath *path = [NSBezierPath bezierPathWithOvalInRect:circle];
    [[NSColor orangeColor] setFill];
    [path fill];
    [[NSColor whiteColor] setStroke];
    path.lineWidth = 3;
    [path stroke];
    NSDictionary *attrs = @{NSFontAttributeName: [NSFont boldSystemFontOfSize:18],
                            NSForegroundColorAttributeName: [NSColor whiteColor]};
    NSString *s = @"Hello from arm64";
    NSSize sz = [s sizeWithAttributes:attrs];
    [s drawAtPoint:NSMakePoint(NSMidX(self.bounds) - sz.width / 2, NSMidY(self.bounds) - sz.height / 2) withAttributes:attrs];
}
@end

@interface Controller : NSObject
@property (nonatomic, weak) NSTextField *label;
- (void)buttonPressed:(id)sender;
@end
@implementation Controller
- (void)buttonPressed:(id)sender {
    actionCount++;
    self.label.stringValue = [NSString stringWithFormat:@"Clicked %d time(s)", actionCount];
    printf("ACTION FIRED (sender=%s)\n", [NSStringFromClass([sender class]) UTF8String]);
    fflush(stdout);
}
@end

@interface AppDelegate : NSObject <NSApplicationDelegate>
@property (nonatomic, strong) NSWindow *window;
@property (nonatomic, strong) Controller *controller;
@property (nonatomic, strong) NSButton *button;
@property (nonatomic, strong) CircleView *circle;
@property (nonatomic) BOOL didFinishLaunching;
@end

@implementation AppDelegate
- (void)applicationDidFinishLaunching:(NSNotification *)note {
    self.didFinishLaunching = YES;
    printf("applicationDidFinishLaunching\n");
    fflush(stdout);
    NSRect frame = NSMakeRect(200, 200, 480, 360);
    self.window = [[NSWindow alloc] initWithContentRect:frame
                                              styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
                                                backing:NSBackingStoreBuffered
                                                  defer:NO];
    self.window.title = @"a64run GUI hello";
    self.window.releasedWhenClosed = NO;
    NSView *content = self.window.contentView;

    NSTextField *label = [NSTextField labelWithString:@"Not clicked yet"];
    label.frame = NSMakeRect(20, 320, 300, 24);
    [content addSubview:label];

    self.controller = [Controller new];
    self.controller.label = label;
    self.button = [NSButton buttonWithTitle:@"Click me" target:self.controller action:@selector(buttonPressed:)];
    self.button.frame = NSMakeRect(340, 316, 120, 32);
    [content addSubview:self.button];

    self.circle = [[CircleView alloc] initWithFrame:NSMakeRect(20, 20, 440, 280)];
    [content addSubview:self.circle];

    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];

    const char *click = getenv("GUI_TEST_CLICK");
    if (click && *click == '1') {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
            [self.button performClick:nil];
        });
    }
    [NSTimer scheduledTimerWithTimeInterval:2.0 repeats:NO block:^(NSTimer *t) { [self finish]; }];
}

- (void)finish {
    int naturalDraws = drawCount;
    // Make sure at least one draw happened even if the window server is slow.
    [self.circle display];
    NSWindow *w = self.window;
    // Offscreen render + pixel checks (bounds 440x280; circle centre (220,140) r=120).
    NSBitmapImageRep *rep = [self.circle bitmapImageRepForCachingDisplayInRect:self.circle.bounds];
    [self.circle cacheDisplayInRect:self.circle.bounds toBitmapImageRep:rep];
    int sx = (int)(rep.pixelsWide / self.circle.bounds.size.width);   // backing scale
    CGFloat bg[3], orange[3];
    pixelAt(self.circle, rep, 3 * sx, 3 * sx, bg);
    pixelAt(self.circle, rep, 220 * sx, (140 - 90) * sx, orange);
    int white = 0;
    for (int y = 125; y < 155; y++)
        for (int x = 160; x < 280; x++) {
            CGFloat px[3]; pixelAt(self.circle, rep, x * sx, y * sx, px);
            if (px[0] > 0.9 && px[1] > 0.9 && px[2] > 0.9) white++;
        }
    printf("pixels: background=(%.2f,%.2f,%.2f) circle=(%.2f,%.2f,%.2f) text white px=%d\n",
           bg[0], bg[1], bg[2], orange[0], orange[1], orange[2], white);
    int pixOK = bg[2] > 0.45 && bg[0] < 0.35 && orange[0] > 0.85 && orange[2] < 0.3 && white > 20;
    if (!pixOK) printf("FAIL: drawn pixels are wrong (NSRectFill / NSBezierPath / drawAtPoint)\n");
    printf("window frame: %s\n", NSStringFromRect(w.frame).UTF8String);
    printf("content view frame: %s\n", NSStringFromRect(w.contentView.frame).UTF8String);
    printf("content layout rect: %s\n", NSStringFromRect(w.contentLayoutRect).UTF8String);
    printf("window visible: %d, title: %s\n", w.isVisible, w.title.UTF8String);
    printf("drawRect: called %d time(s) (%d before forced display)\n", drawCount, naturalDraws);
    printf("button action fired %d time(s)\n", actionCount);
    int ok = pixOK && self.didFinishLaunching && drawCount > 0 && w.isVisible && [w.title isEqualToString:@"a64run GUI hello"] && w.contentView.frame.size.width == 480 && w.contentView.frame.size.height == 360;
    const char *click = getenv("GUI_TEST_CLICK");
    if (click && *click == '1' && actionCount != 1) { printf("FAIL: expected button action to fire once\n"); ok = 0; }
    if (ok) printf("GUI OK\n");
    else printf("GUI FAILED\n");
    fflush(stdout);
    exitStatus = ok ? 0 : 1;
    [NSApp terminate:nil];
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)sender { return NSTerminateNow; }
- (void)applicationWillTerminate:(NSNotification *)note { exit(exitStatus); }
@end

int main(int argc, const char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IOLBF, 0);
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        AppDelegate *delegate = [AppDelegate new];
        app.delegate = delegate;
        // Safety net: never hang a test run.
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 15 * NSEC_PER_SEC), dispatch_get_global_queue(0, 0), ^{
            printf("GUI TIMEOUT: did not terminate\n"); fflush(stdout); _exit(2);
        });
        [app run];
    }
    return 0;
}
