import AppKit
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    var onQuit: (() -> Void)?
    weak var engine: EngineClient?

    func applicationDidFinishLaunching(_ n: Notification) {
        signal(SIGPIPE, SIG_IGN)  // a dead engine must never take the app down with it
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    /// Don't lose a recording on Cmd-Q: end it (without the final pass) and quit once it's saved.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated {
            guard let engine, engine.phase.inSession else { return .terminateNow }
            let alert = NSAlert()
            if engine.phase.isRecording {
                alert.messageText = "A recording is in progress"
                alert.informativeText = "Murmur will save the audio and live transcript, then quit. "
                    + "The final pass is skipped. You can't run it later from the app yet."
                alert.addButton(withTitle: "Save and Quit")
            } else {
                alert.messageText = "The last session is still being processed"
                alert.informativeText = "Its audio and live transcript are already saved. "
                    + "Quitting now skips the final transcript."
                alert.addButton(withTitle: "Quit")
            }
            alert.addButton(withTitle: "Cancel")
            guard alert.runModal() == .alertFirstButtonReturn else { return .terminateCancel }
            if !engine.phase.isRecording { return .terminateNow }
            engine.onStopped = { NSApp.reply(toApplicationShouldTerminate: true) }
            engine.endForQuit()
            // Safety net: never hang quitting if the engine doesn't answer.
            DispatchQueue.main.asyncAfter(deadline: .now() + 60) { NSApp.reply(toApplicationShouldTerminate: true) }
            return .terminateLater
        }
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ s: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ n: Notification) { onQuit?() }
}

@main
struct MurmurApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @StateObject private var engine = EngineClient()

    var body: some Scene {
        Window("Murmur", id: "main") {
            RootView()
                .environmentObject(engine)
                .onAppear {
                    delegate.engine = engine
                    delegate.onQuit = { [engine] in MainActor.assumeIsolated { engine.quit() } }
                }
        }
        .defaultSize(width: 900, height: 700)
        .windowToolbarStyle(.unifiedCompact)
        .commands {
            CommandGroup(after: .appInfo) {
                Button("Check for Updates…") { engine.update() }
                    .disabled(engine.updating || engine.phase.blocksUpdate)
            }
            CommandGroup(replacing: .newItem) {}
        }
    }
}
