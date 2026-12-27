// gui_controls.m - a slightly bigger AppKit app without a nib.
// Exercises text fields, slider, popup, table view in a scroll view, menu bar,
// Core Graphics drawing, NSImage/NSImageView, a sheet-less NSAlert object,
// then terminates itself after ~3 s with a summary and "GUI OK".
#import <Cocoa/Cocoa.h>
#include <stdio.h>
#include <stdlib.h>

static int exitStatus = 1;
static int cgDrawCount = 0;
static int sliderActions = 0;
static int popupActions = 0;
static int tableRowsRequested = 0;
static int tableViewsMade = 0;

static void rgbAt(NSBitmapImageRep *rep, int x, int y, CGFloat rgb[3]) {   // y from top
    NSColor *c = [[rep colorAtX:x y:y] colorUsingColorSpace:[NSColorSpace sRGBColorSpace]];
    rgb[0] = c.redComponent; rgb[1] = c.greenComponent; rgb[2] = c.blueComponent;
}

// ------------------------------------------------------------ CG drawing view
@interface CGView : NSView
@end
@implementation CGView
- (BOOL)isFlipped { return YES; }
- (void)drawRect:(NSRect)dirty {
    cgDrawCount++;
    CGContextRef ctx = [[NSGraphicsContext currentContext] CGContext];
    CGRect b = NSRectToCGRect(self.bounds);
    CGContextSetRGBFillColor(ctx, 0.95, 0.95, 0.9, 1);
    CGContextFillRect(ctx, b);
    CGContextSetRGBFillColor(ctx, 0.2, 0.6, 0.3, 1);
    CGContextFillRect(ctx, CGRectMake(10, 10, 60, 40));
    CGContextSetRGBStrokeColor(ctx, 0.8, 0.1, 0.1, 1);
    CGContextSetLineWidth(ctx, 4);
    CGContextBeginPath(ctx);
    CGContextAddArc(ctx, CGRectGetMidX(b), CGRectGetMidY(b), MIN(b.size.width, b.size.height) / 3, 0, 2 * M_PI, 0);
    CGContextStrokePath(ctx);
    CGContextMoveToPoint(ctx, 0, 0);
    CGContextAddLineToPoint(ctx, b.size.width, b.size.height);
    CGContextSetLineDash(ctx, 0, (CGFloat[]){4, 2}, 2);
    CGContextStrokePath(ctx);
    CGContextSaveGState(ctx);
    CGContextTranslateCTM(ctx, b.size.width - 50, 10);
    CGContextRotateCTM(ctx, M_PI / 8);
    CGContextSetRGBFillColor(ctx, 0.1, 0.1, 0.8, 0.7);
    CGContextFillEllipseInRect(ctx, CGRectMake(0, 0, 40, 30));
    CGContextRestoreGState(ctx);
}
@end

// ------------------------------------------------------------ controller
@interface AppController : NSObject <NSApplicationDelegate, NSTableViewDataSource, NSTableViewDelegate, NSTextFieldDelegate>
@property (nonatomic, strong) NSWindow *window;
@property (nonatomic, strong) NSTextField *input;
@property (nonatomic, strong) NSTextField *sliderLabel;
@property (nonatomic, strong) NSSlider *slider;
@property (nonatomic, strong) NSPopUpButton *popup;
@property (nonatomic, strong) NSTableView *table;
@property (nonatomic, strong) NSScrollView *scroll;
@property (nonatomic, strong) CGView *cgView;
@property (nonatomic, strong) NSImageView *imageView;
@property (nonatomic, strong) NSAlert *alert;
@property (nonatomic, strong) NSArray<NSString *> *rows;
@property (nonatomic) BOOL launched;
@end

@implementation AppController

- (void)buildMenu {
    NSMenu *bar = [[NSMenu alloc] init];
    NSMenuItem *appItem = [[NSMenuItem alloc] init];
    [bar addItem:appItem];
    NSMenu *appMenu = [[NSMenu alloc] initWithTitle:@"GuiControls"];
    [appMenu addItemWithTitle:@"About GuiControls" action:@selector(orderFrontStandardAboutPanel:) keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *quit = [appMenu addItemWithTitle:@"Quit GuiControls" action:@selector(terminate:) keyEquivalent:@"q"];
    quit.keyEquivalentModifierMask = NSEventModifierFlagCommand;
    appItem.submenu = appMenu;
    NSMenuItem *editItem = [[NSMenuItem alloc] init];
    [bar addItem:editItem];
    NSMenu *edit = [[NSMenu alloc] initWithTitle:@"Edit"];
    [edit addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [edit addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [edit addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    editItem.submenu = edit;
    [NSApp setMainMenu:bar];
}

- (NSImage *)makeImage {
    NSImage *img = [NSImage imageWithSize:NSMakeSize(64, 64) flipped:NO drawingHandler:^BOOL(NSRect r) {
        [[NSColor systemPurpleColor] setFill];
        [[NSBezierPath bezierPathWithRoundedRect:NSInsetRect(r, 4, 4) xRadius:10 yRadius:10] fill];
        [[NSColor whiteColor] setFill];
        [[NSBezierPath bezierPathWithOvalInRect:NSInsetRect(r, 20, 20)] fill];
        return YES;
    }];
    return img;
}

- (void)applicationDidFinishLaunching:(NSNotification *)note {
    self.launched = YES;
    [self buildMenu];
    self.rows = ({
        NSMutableArray *m = [NSMutableArray array];
        for (int i = 0; i < 20; i++) [m addObject:[NSString stringWithFormat:@"Row %02d", i]];
        m;
    });

    self.window = [[NSWindow alloc] initWithContentRect:NSMakeRect(150, 150, 640, 480)
                                              styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskResizable
                                                backing:NSBackingStoreBuffered defer:NO];
    self.window.title = @"a64run GUI controls";
    self.window.releasedWhenClosed = NO;
    NSView *content = self.window.contentView;

    // Left column: NSStackView with the simple controls
    self.input = [NSTextField textFieldWithString:@"editable text"];
    self.input.editable = YES;
    self.input.delegate = self;
    self.sliderLabel = [NSTextField labelWithString:@"Slider: 50"];
    self.slider = [NSSlider sliderWithValue:50 minValue:0 maxValue:100 target:self action:@selector(sliderMoved:)];
    self.slider.continuous = YES;
    self.popup = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
    [self.popup addItemsWithTitles:@[@"Red", @"Green", @"Blue"]];
    self.popup.target = self;
    self.popup.action = @selector(popupChanged:);
    self.imageView = [NSImageView imageViewWithImage:[self makeImage]];
    NSButton *check = [NSButton checkboxWithTitle:@"A checkbox" target:nil action:nil];
    check.state = NSControlStateValueOn;

    NSStackView *stack = [NSStackView stackViewWithViews:@[self.input, self.sliderLabel, self.slider, self.popup, check, self.imageView]];
    stack.orientation = NSUserInterfaceLayoutOrientationVertical;
    stack.alignment = NSLayoutAttributeLeading;
    stack.spacing = 10;
    stack.frame = NSMakeRect(20, 160, 260, 300);
    stack.autoresizingMask = NSViewMaxXMargin | NSViewMinYMargin;
    [content addSubview:stack];

    // Right column: table in scroll view (view-based)
    self.table = [[NSTableView alloc] initWithFrame:NSZeroRect];
    NSTableColumn *col = [[NSTableColumn alloc] initWithIdentifier:@"name"];
    col.title = @"Name";
    col.width = 200;
    [self.table addTableColumn:col];
    NSTableColumn *col2 = [[NSTableColumn alloc] initWithIdentifier:@"square"];
    col2.title = @"n²";
    col2.width = 80;
    [self.table addTableColumn:col2];
    self.table.dataSource = self;
    self.table.delegate = self;
    self.scroll = [[NSScrollView alloc] initWithFrame:NSMakeRect(300, 160, 320, 300)];
    self.scroll.documentView = self.table;
    self.scroll.hasVerticalScroller = YES;
    self.scroll.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [content addSubview:self.scroll];
    [self.table reloadData];

    // Bottom: CG drawing view
    self.cgView = [[CGView alloc] initWithFrame:NSMakeRect(20, 20, 600, 120)];
    self.cgView.autoresizingMask = NSViewWidthSizable;
    [content addSubview:self.cgView];

    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];

    // NSAlert: configure but do not run modally.
    self.alert = [[NSAlert alloc] init];
    self.alert.messageText = @"Non-modal alert object";
    self.alert.informativeText = @"Built but not run modally (tests skip modal loops).";
    [self.alert addButtonWithTitle:@"OK"];
    [self.alert addButtonWithTitle:@"Cancel"];

    // Programmatic interaction
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 600 * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
        self.slider.doubleValue = 75;
        [self.slider sendAction:self.slider.action to:self.slider.target];
        [self.popup selectItemAtIndex:2];
        [self.popup sendAction:self.popup.action to:self.popup.target];
        [self.table selectRowIndexes:[NSIndexSet indexSetWithIndex:5] byExtendingSelection:NO];
        [self.table scrollRowToVisible:19];
        self.input.stringValue = @"changed programmatically";
    });
    [NSTimer scheduledTimerWithTimeInterval:3.0 target:self selector:@selector(finish:) userInfo:nil repeats:NO];
}

- (void)sliderMoved:(NSSlider *)s {
    sliderActions++;
    self.sliderLabel.stringValue = [NSString stringWithFormat:@"Slider: %d", (int)s.intValue];
}
- (void)popupChanged:(NSPopUpButton *)p { popupActions++; }
- (void)controlTextDidChange:(NSNotification *)n { }

// NSTableViewDataSource / Delegate
- (NSInteger)numberOfRowsInTableView:(NSTableView *)tv { return (NSInteger)self.rows.count; }
- (NSView *)tableView:(NSTableView *)tv viewForTableColumn:(NSTableColumn *)col row:(NSInteger)row {
    tableRowsRequested++;
    NSTextField *cell = [tv makeViewWithIdentifier:col.identifier owner:self];
    if (!cell) {
        tableViewsMade++;
        cell = [NSTextField labelWithString:@""];
        cell.identifier = col.identifier;
    }
    if ([col.identifier isEqualToString:@"name"]) cell.stringValue = self.rows[(NSUInteger)row];
    else cell.stringValue = [NSString stringWithFormat:@"%ld", (long)(row * row)];
    return cell;
}

- (void)finish:(NSTimer *)t {
    [self.cgView display];
    // Pixel checks of the CG drawing (flipped view, 600x120): green rect at
    // (10,10,60,40), beige background, red arc of radius 40 around (300,60).
    NSBitmapImageRep *rep = [self.cgView bitmapImageRepForCachingDisplayInRect:self.cgView.bounds];
    [self.cgView cacheDisplayInRect:self.cgView.bounds toBitmapImageRep:rep];
    int sx = (int)(rep.pixelsWide / self.cgView.bounds.size.width);
    CGFloat green[3], beige[3], red[3];
    rgbAt(rep, 40 * sx, 30 * sx, green);
    rgbAt(rep, 150 * sx, 100 * sx, beige);
    rgbAt(rep, 340 * sx, 60 * sx, red);
    printf("CG pixels: rect=(%.2f,%.2f,%.2f) bg=(%.2f,%.2f,%.2f) arc=(%.2f,%.2f,%.2f)\n",
           green[0], green[1], green[2], beige[0], beige[1], beige[2], red[0], red[1], red[2]);
    // NSImage drawingHandler output: white centre, purple ring.
    NSBitmapImageRep *irep = [[NSBitmapImageRep alloc] initWithCGImage:
        [self.imageView.image CGImageForProposedRect:NULL context:nil hints:nil]];
    int isx = (int)(irep.pixelsWide / 64);
    CGFloat icentre[3], iring[3];
    rgbAt(irep, 32 * isx, 32 * isx, icentre);
    rgbAt(irep, 10 * isx, 32 * isx, iring);
    printf("image pixels: centre=(%.2f,%.2f,%.2f) ring=(%.2f,%.2f,%.2f)\n",
           icentre[0], icentre[1], icentre[2], iring[0], iring[1], iring[2]);
    NSString *popupTitle = self.popup.titleOfSelectedItem;
    NSMenuItem *quit = [[[NSApp mainMenu] itemAtIndex:0].submenu itemWithTitle:@"Quit GuiControls"];
    printf("window frame: %s\n", NSStringFromRect(self.window.frame).UTF8String);
    printf("content view frame: %s\n", NSStringFromRect(self.window.contentView.frame).UTF8String);
    printf("text field: '%s'\n", self.input.stringValue.UTF8String);
    printf("slider: value=%.0f actions=%d label='%s'\n", self.slider.doubleValue, sliderActions, self.sliderLabel.stringValue.UTF8String);
    printf("popup: selected='%s' actions=%d\n", popupTitle.UTF8String, popupActions);
    printf("table: rows=%ld selected=%ld cells requested=%d views made=%d\n", (long)self.table.numberOfRows, (long)self.table.selectedRow, tableRowsRequested, tableViewsMade);
    printf("scroll view: documentVisibleRect=%s\n", NSStringFromRect(self.scroll.documentVisibleRect).UTF8String);
    printf("menu: items=%ld quit key='%s'\n", (long)[NSApp mainMenu].numberOfItems, quit.keyEquivalent.UTF8String);
    printf("CG view drawRect: %d time(s)\n", cgDrawCount);
    printf("image view: image size=%s\n", NSStringFromSize(self.imageView.image.size).UTF8String);
    printf("alert: buttons=%lu message='%s'\n", (unsigned long)self.alert.buttons.count, self.alert.messageText.UTF8String);

    int ok = 1;
#define REQUIRE(c, msg) do { if (!(c)) { printf("FAIL: %s\n", msg); ok = 0; } } while (0)
    REQUIRE(self.launched, "did not launch");
    REQUIRE(sliderActions >= 1 && [self.sliderLabel.stringValue isEqualToString:@"Slider: 75"], "slider action");
    REQUIRE(popupActions == 1 && [popupTitle isEqualToString:@"Blue"], "popup action");
    REQUIRE(self.table.numberOfRows == 20 && self.table.selectedRow == 5, "table rows/selection");
    REQUIRE(tableRowsRequested > 0, "table never asked for cells");
    REQUIRE(quit && [quit.keyEquivalent isEqualToString:@"q"], "menu quit item");
    REQUIRE(cgDrawCount > 0, "CG view never drew");
    REQUIRE(green[1] > 0.5 && green[1] > green[0] + 0.15 && green[1] > green[2] + 0.15, "CGContextFillRect pixels");
    REQUIRE(beige[0] > 0.85 && beige[1] > 0.85 && beige[2] > 0.8, "CG background pixels");
    REQUIRE(red[0] > 0.6 && red[1] < 0.4, "CGContextAddArc/StrokePath pixels");
    REQUIRE(icentre[0] > 0.9 && icentre[1] > 0.9 && icentre[2] > 0.9, "NSImage centre pixel");
    REQUIRE(iring[2] > 0.5 && iring[1] < 0.5, "NSImage purple pixel");
    REQUIRE(self.window.isVisible && self.imageView.window == self.window && self.scroll.documentView == self.table, "view hierarchy");
    REQUIRE(self.imageView.image.size.width == 64, "image view");
    REQUIRE(self.alert.buttons.count == 2, "alert buttons");
    REQUIRE([self.input.stringValue isEqualToString:@"changed programmatically"], "text field");
    printf("exercised: NSWindow NSStackView NSTextField NSSlider NSPopUpButton NSButton(checkbox) NSTableView NSScrollView NSMenu NSAlert(non-modal) NSImage NSImageView CoreGraphics\n");
    printf(ok ? "GUI OK\n" : "GUI FAILED\n");
    fflush(stdout);
    exitStatus = ok ? 0 : 1;
    [NSApp terminate:nil];
}
- (void)applicationWillTerminate:(NSNotification *)note { exit(exitStatus); }
@end

int main(int argc, const char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IOLBF, 0);
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        AppController *c = [AppController new];
        app.delegate = c;
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 15 * NSEC_PER_SEC), dispatch_get_global_queue(0, 0), ^{
            printf("GUI TIMEOUT: did not terminate\n"); fflush(stdout); _exit(2);
        });
        [app run];
    }
    return 0;
}
