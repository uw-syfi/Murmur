import AppKit
import Foundation
import SwiftUI

struct Turn: Identifiable, Equatable {
    let id = UUID()
    var start: Double
    var speaker: String   // raw engine label
    var text: String
}

struct InputDevice: Identifiable, Hashable {
    let id: Int
    let name: String
}

enum Phase: Equatable {
    case loading, needsSetup, offline, ready, starting, recording, pausing, paused, resuming, ending, finalizing

    var inSession: Bool {
        switch self {
        case .starting, .recording, .pausing, .paused, .resuming, .ending, .finalizing: return true
        default: return false
        }
    }
    var canStop: Bool { self == .recording || self == .paused }
    /// Actively recording (the "New session" pane owns it).
    var isRecording: Bool {
        switch self {
        case .starting, .recording, .pausing, .paused, .resuming: return true
        default: return false
        }
    }
    /// Ended, but the last chunk / final pass is still running (shown as a History row).
    var isFinishing: Bool { self == .ending || self == .finalizing }
    var blocksUpdate: Bool { inSession }
}

/// Runs the Python engine as a child process and speaks JSON lines over its stdin/stdout.
@MainActor
final class EngineClient: ObservableObject {
    @Published var phase: Phase = .loading
    @Published var status = "Starting engine…"
    @Published var isError = false
    @Published var devices: [InputDevice] = []
    @Published var deviceID: Int? = nil
    @Published var level: Double = 0
    @Published var elapsed: Double = 0
    @Published var live: [Turn] = []
    @Published var final: [Turn] = []
    @Published var sessionDir: String? = nil
    @Published var speakerOrder: [String] = []
    /// Names the user gave speakers during this session (live labels and "F"-prefixed final labels).
    @Published var names: [String: String] = [:]

    private var process: Process?
    private var stdin: FileHandle?
    private var buffer = Data()
    @Published private(set) var restartPending = false
    private var lastStart: [String: Any] = [:]
    /// Set before we stop the engine on purpose (update, quit), so its exit isn't reported as a failure.
    private var expectingExit = false
    /// Called once when the current session has stopped (used to finish quitting).
    var onStopped: (() -> Void)?

    nonisolated static let home = FileManager.default.homeDirectoryForCurrentUser
    /// Everything the installer sets up lives here (venv, engine scripts, logs).
    nonisolated static let root = home.appendingPathComponent("Library/Application Support/Murmur")
    nonisolated static let python = root.appendingPathComponent(".venv/bin/python").path
    nonisolated static let server = root.appendingPathComponent("engine/engine_server.py").path
    nonisolated static let installer = root.appendingPathComponent("install.sh").path
    nonisolated static let log = root.appendingPathComponent("app.log")
    nonisolated static let sessions = home.appendingPathComponent("Documents/Murmur")

    @Published var updateLog = ""
    @Published var updating = false

    /// Preview/screenshot mode: no engine process; state is filled in by the caller.
    init(preview: Bool) { phase = .ready; status = "Ready" }

    init() {
        if FileManager.default.isExecutableFile(atPath: Self.python),
           FileManager.default.fileExists(atPath: Self.server) {
            launch()
        } else {
            phase = .needsSetup
            status = "Not set up yet. Run apps/mac/install.sh from your Murmur checkout."
        }
    }

    /// Pull the latest Murmur (the checkout the app was installed from) and reinstall the backend, then restart the engine.
    func update() {
        guard !updating, FileManager.default.isExecutableFile(atPath: Self.installer) else {
            fail("Installer not found at \(Self.installer)"); return
        }
        updating = true; updateLog = ""
        expectingExit = true
        send(["cmd": "quit"]); process?.terminate(); process = nil; stdin = nil
        phase = .loading; status = "Updating from GitHub…"
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/bash")
        p.arguments = [Self.installer, "--update", "--backend-only"]
        let out = Pipe(); p.standardOutput = out; p.standardError = out
        out.fileHandleForReading.readabilityHandler = { [weak self] h in
            let d = h.availableData
            guard !d.isEmpty, let s = String(data: d, encoding: .utf8) else { return }
            Task { @MainActor in self?.updateLog += s }
        }
        p.terminationHandler = { [weak self] proc in
            Task { @MainActor in
                guard let self else { return }
                self.updating = false
                if proc.terminationStatus == 0 {
                    self.status = "Updated. Restarting engine…"; self.launch()
                } else {
                    self.fail("Update failed (\(proc.terminationStatus)). Previous version is still installed."); self.launch()
                }
            }
        }
        do { try p.run() } catch { updating = false; fail("Couldn't run installer: \(error.localizedDescription)") }
    }

    func launch() {
        isError = false
        expectingExit = false
        if phase == .offline { phase = .loading; status = "Restarting engine…" }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: Self.python)
        p.arguments = ["-u", Self.server, "--sessions", Self.sessions.path]
        p.currentDirectoryURL = Self.root
        let inPipe = Pipe(), outPipe = Pipe()
        p.standardInput = inPipe
        p.standardOutput = outPipe
        if !FileManager.default.fileExists(atPath: Self.log.path) {
            FileManager.default.createFile(atPath: Self.log.path, contents: nil)
        }
        if let logHandle = try? FileHandle(forWritingTo: Self.log) {
            logHandle.seekToEndOfFile()
            p.standardError = logHandle
        }
        outPipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            guard !data.isEmpty else { return }
            // One serial queue keeps chunks in order (separate Tasks aren't guaranteed to run in order).
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.consume(data) } }
        }
        p.terminationHandler = { [weak self] proc in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.process === proc else { return }
                    self.engineExited(status: proc.terminationStatus)
                }
            }
        }
        do {
            try p.run()
            process = p
            stdin = inPipe.fileHandleForWriting
        } catch {
            fail("Couldn't start engine: \(error.localizedDescription)")
        }
    }

    func quit() {
        expectingExit = true
        send(["cmd": "quit"])
        process?.terminate()
    }

    /// The engine process ended. If it wasn't on purpose, keep what was recorded and offer a restart.
    private func engineExited(status code: Int32) {
        process = nil; stdin = nil
        if expectingExit { return }
        let dir = sessionDir, wasInSession = phase.inSession, kept = names
        phase = .offline; isError = true; level = 0; restartPending = false
        status = "Engine stopped unexpectedly (\(code))" + (wasInSession ? ". Audio recorded so far was saved." : ".")
            + " Log: ~/Library/Application Support/Murmur/app.log"
        if wasInSession {
            live = []; final = []; speakerOrder = []; elapsed = 0; sessionDir = nil; names = [:]
            onSessionSaved?(dir, kept)   // the partial session shows up in History
            onStopped?(); onStopped = nil
        }
    }

    private func send(_ obj: [String: Any]) {
        guard let stdin, let data = try? JSONSerialization.data(withJSONObject: obj) else { return }
        do {
            try stdin.write(contentsOf: data + Data("\n".utf8))  // throws instead of raising on a closed pipe
        } catch {
            engineExited(status: -1)
        }
    }

    private func fail(_ msg: String) {
        status = msg; isError = true
        if phase != .loading { phase = .ready }
    }

    // MARK: commands
    /// Called when a session has been written to disk, with its folder.
    var onSessionSaved: ((_ dir: String?, _ names: [String: String]) -> Void)?

    func record(chunk: Int, finalPass: Bool, cutMode: String) {
        live = []; final = []; speakerOrder = []; elapsed = 0; isError = false; names = [:]
        var cmd: [String: Any] = ["cmd": "start", "chunk_s": chunk, "final_pass": finalPass, "cut_mode": cutMode]
        cmd["device"] = deviceID ?? NSNull()
        if let sim = ProcessInfo.processInfo.environment["LT_SIMULATE"] { cmd["simulate"] = sim }
        lastStart = cmd
        phase = .starting
        send(cmd)
    }
    func pause() { phase = .pausing; send(["cmd": "pause"]) }
    func resume() { phase = .resuming; send(["cmd": "resume"]) }
    func end() { phase = .ending; send(["cmd": "end"]) }
    /// End quickly without the final pass (quitting the app). Audio and live transcript are saved.
    func endForQuit() { phase = .ending; send(["cmd": "end", "skip_final": true]) }
    func restart() { restartPending = true; phase = .ending; send(["cmd": "restart"]) }

    // MARK: events
    /// Feed one recorded engine event (used to render previews and the demo video).
    func replay(_ e: [String: Any]) { handle(e) }

    private func consume(_ data: Data) {
        buffer.append(data)
        while let nl = buffer.firstIndex(of: 0x0A) {
            let line = buffer.subdata(in: buffer.startIndex..<nl)
            buffer.removeSubrange(buffer.startIndex...nl)
            if let obj = try? JSONSerialization.jsonObject(with: line) as? [String: Any] { handle(obj) }
        }
    }

    private func handle(_ e: [String: Any]) {
        switch e["type"] as? String ?? "" {
        case "status":
            status = e["text"] as? String ?? ""; isError = false
            if status.hasPrefix("Final pass") { phase = .finalizing }
        case "error":
            fail(e["text"] as? String ?? "Error"); restartPending = false
        case "devices":
            let list = (e["devices"] as? [[String: Any]] ?? []).compactMap { d -> InputDevice? in
                guard let id = d["id"] as? Int, let name = d["name"] as? String else { return nil }
                return InputDevice(id: id, name: name)
            }
            devices = list
            if deviceID == nil || !list.contains(where: { $0.id == deviceID }) {
                deviceID = list.first(where: { $0.name.contains("Aggregate") || $0.name.contains("BlackHole") })?.id
                    ?? (e["default"] as? Int) ?? list.first?.id
            }
        case "ready":
            phase = .ready
        case "started":
            sessionDir = e["dir"] as? String; phase = .recording
        case "level":
            level = min(1, (e["rms"] as? Double ?? 0) * 8)
            elapsed = e["t"] as? Double ?? elapsed
        case "line":
            add(to: &live, start: e["start"] as? Double ?? 0, speaker: e["speaker"] as? String ?? "?",
                text: e["text"] as? String ?? "")
        case "paused":
            phase = .paused; level = 0
        case "resumed":
            phase = .recording
        case "final":
            for s in e["segments"] as? [[String: Any]] ?? [] {
                add(to: &final, start: s["start"] as? Double ?? 0, speaker: "F" + (s["speaker"] as? String ?? "?"),
                    text: s["text"] as? String ?? "")
            }
        case "stopped":
            level = 0
            phase = .ready
            let done = sessionDir, doneNames = names
            // The finished session now lives in History; the New session pane starts clean.
            live = []; final = []; speakerOrder = []; elapsed = 0; sessionDir = nil; names = [:]
            onSessionSaved?(done, doneNames)
            onStopped?(); onStopped = nil
            if restartPending {
                restartPending = false
                live = []; final = []; speakerOrder = []; elapsed = 0; names = [:]
                phase = .starting
                send(lastStart)
            }
        default: break
        }
    }

    private func add(to list: inout [Turn], start: Double, speaker: String, text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        if !speakerOrder.contains(speaker) { speakerOrder.append(speaker) }
        if var last = list.last, last.speaker == speaker {
            last.text += " " + t
            list[list.count - 1] = last
        } else {
            list.append(Turn(start: start, speaker: speaker, text: t))
        }
    }

    /// Display names for the current session: user names, carried from live to final speakers.
    func displayNames() -> [String: String] { HistoryStore.carryNames(names, live: live, final: final) }

    func rename(_ raw: String, to name: String) {
        let n = name.trimmingCharacters(in: .whitespaces)
        if n.isEmpty { names.removeValue(forKey: raw) } else { names[raw] = n }
    }
}

func clock(_ t: Double) -> String {
    let s = Int(t)
    return String(format: "%d:%02d:%02d", s / 3600, (s / 60) % 60, s % 60)
}
