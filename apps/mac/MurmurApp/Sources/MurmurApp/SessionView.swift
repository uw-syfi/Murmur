import AppKit
import SwiftUI

// MARK: - current session
struct SessionView: View {
    @EnvironmentObject var engine: EngineClient
    private var settings = LiveSettingsStorage()
    @State private var confirmRestart = false
    @State private var renaming: String? = nil

    private var style: SpeakerStyle { SpeakerStyle(turns, names: engine.displayNames()) }

    private var turns: [Turn] {
        guard engine.phase.isRecording else { return [] }  // a finishing session is shown under History
        return engine.live
    }
    private var inSession: Bool { engine.phase.inSession }

    var body: some View {
        VStack(spacing: 0) {
            Header(trailing: AnyView(clockView))
            controls.padding(.horizontal, 24).padding(.bottom, 14)
            LevelBar(level: engine.level, active: engine.phase == .recording)
                .frame(height: 3).padding(.horizontal, 24)
            HStack {
                VersionLabel(final: false, note: engine.phase.isRecording ? "Murmur re-checks it when you end" : nil)
                Spacer()
                ExportButtons(turns: turns, style: style, name: exportName)
            }
            .padding(.horizontal, 24).padding(.top, 14).padding(.bottom, 8)
            TranscriptCard(turns: turns, style: style, onRename: { renaming = $0 }) {
                EmptyState(view: .live, phase: engine.phase)
            }
            .padding(.horizontal, 24)
            .renameSpeaker($renaming, style: style) { raw, name in engine.rename(raw, to: name) }
            if engine.phase.isFinishing {
                FinishingBanner().padding(.horizontal, 24).padding(.top, 10)
            }
            statusBar
        }
        .frame(minWidth: 640, minHeight: 520)
        .confirmationDialog("Discard this session and start a new one?", isPresented: $confirmRestart) {
            Button("Restart", role: .destructive) { engine.restart() }
        } message: { Text("The audio recorded so far is still kept in the session folder.") }
    }

    private var exportName: String {
        let stamp = engine.sessionDir.map { URL(fileURLWithPath: $0).lastPathComponent } ?? "transcript"
        return "transcript-\(stamp)-live.txt"
    }

    private var clockView: some View {
        HStack(spacing: 8) {
            RecordingDot(phase: engine.phase)
            Text(clock(engine.phase.isRecording ? engine.elapsed : 0))
                .font(.system(size: 15, weight: .medium, design: .monospaced))
                .foregroundStyle(engine.phase == .recording ? Color.primary : Color.secondary)
        }
    }

    private var controls: some View {
        HStack(spacing: 12) {
            Picker("Input", selection: $engine.deviceID) {
                ForEach(engine.devices) { d in Text(d.name).tag(Optional(d.id)) }
            }
            .labelsHidden().frame(maxWidth: 260).disabled(inSession)

            Spacer(minLength: 8)

            if !settings.isDefault { ExperimentalTag() }
            SettingsButton().disabled(inSession)

            if inSession {
                Button { confirmRestart = true } label: { Image(systemName: "arrow.counterclockwise") }
                    .help("Restart").disabled(!engine.phase.canStop)
                Button { engine.end() } label: { Label("End", systemImage: "stop.fill") }
                    .disabled(!engine.phase.canStop)
            }
            mainButton
        }
        .controlSize(.large)
    }

    @ViewBuilder private var mainButton: some View {
        switch engine.phase {
        case .recording:
            Button { engine.pause() } label: { Label("Pause", systemImage: "pause.fill").frame(minWidth: 88) }
                .buttonStyle(.borderedProminent).tint(.primary)
        case .paused:
            Button { engine.resume() } label: { Label("Continue", systemImage: "play.fill").frame(minWidth: 88) }
                .buttonStyle(.borderedProminent).tint(.red)
        case .offline:
            Button { engine.launch() } label: {
                Label("Restart engine", systemImage: "arrow.clockwise").frame(minWidth: 88)
            }
            .buttonStyle(.borderedProminent)
        case .ready:
            Button { engine.record(chunk: settings.chunk, finalPass: settings.finalPass, cutMode: settings.cutMode) } label: {
                Label("Record", systemImage: "record.circle").frame(minWidth: 88)
            }
            .buttonStyle(.borderedProminent).tint(.red).keyboardShortcut("r", modifiers: .command)
        default:
            Button {} label: {
                HStack(spacing: 6) { ProgressView().controlSize(.small); Text(busyLabel) }.frame(minWidth: 88)
            }
            .buttonStyle(.borderedProminent).disabled(true)
        }
    }

    private var busyLabel: String {
        switch engine.phase {
        case .loading: return "Loading"
        case .needsSetup: return "Not set up"
        case .starting: return "Starting"
        case .pausing: return "Pausing"
        case .resuming: return "Resuming"
        case .ending: return "Ending"
        case .finalizing: return "Final pass"
        default: return ""
        }
    }

    private var statusBar: some View {
        HStack(spacing: 6) {
            if engine.isError { Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.red) }
            Text(engine.status).lineLimit(1).truncationMode(.middle)
                .foregroundStyle(engine.isError ? Color.red : Color.secondary)
            Spacer()
            if engine.phase.isRecording, let dir = engine.sessionDir {
                Button { NSWorkspace.shared.open(URL(fileURLWithPath: dir)) } label: {
                    Label("Session folder", systemImage: "folder")
                }
                .buttonStyle(.link)
            }
        }
        .font(.caption)
        .padding(.horizontal, 24).padding(.vertical, 12)
    }
}
