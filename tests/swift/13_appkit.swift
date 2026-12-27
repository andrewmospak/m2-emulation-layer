// 13: a minimal AppKit app (window + button + custom view), quits by itself
import AppKit
final class ColorView: NSView {
    override func draw(_ dirtyRect: NSRect) { NSColor(calibratedRed: 0.2, green: 0.6, blue: 0.9, alpha: 1).setFill(); bounds.fill() }
}
final class AppDelegate: NSObject, NSApplicationDelegate {
    var window: NSWindow!
    var button: NSButton!
    var fired = false
    func applicationDidFinishLaunching(_ n: Notification) {
        window = NSWindow(contentRect: NSRect(x: 200, y: 200, width: 320, height: 200), styleMask: [.titled, .closable], backing: .buffered, defer: false)
        window.title = "a64run Swift"
        let content = ColorView(frame: NSRect(x: 0, y: 0, width: 320, height: 200))
        button = NSButton(title: "Press me", target: self, action: #selector(pressed(_:)))
        button.frame = NSRect(x: 100, y: 80, width: 120, height: 32)
        content.addSubview(button)
        let label = NSTextField(labelWithString: "Swift on a64run"); label.frame = NSRect(x: 20, y: 150, width: 280, height: 20)
        content.addSubview(label)
        window.contentView = content
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        print("window shown:", window.title, window.isVisible)
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) { self.check() }
    }
    @objc func pressed(_ sender: NSButton) { fired = true; print("ACTION FIRED", sender.title) }
    func check() {
        button.performClick(nil)
        content()
        print(fired ? "GUI OK" : "GUI FAIL (action not fired)")
        NSApp.terminate(nil)
    }
    func content() {
        guard let v = window.contentView, let rep = v.bitmapImageRepForCachingDisplay(in: v.bounds) else { print("no bitmap"); return }
        v.cacheDisplay(in: v.bounds, to: rep)
        let c = rep.colorAt(x: 5, y: 5)!.usingColorSpace(.genericRGB)!
        print(String(format: "pixel %.1f %.1f %.1f", c.redComponent, c.greenComponent, c.blueComponent))
    }
}
let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
