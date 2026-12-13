import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - shared pieces
/// Which transcript is on screen: live (while recording) or Murmur's final pass.
struct VersionLabel: View {
    let final: Bool
    var note: String? = nil
    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: final ? "checkmark.seal.fill" : "waveform")
                .foregroundStyle(final ? Color.green : Color.red)
            Text(final ? "Final transcript" : "Live transcript").font(.callout.weight(.semibold))
            if let note { Text(note).font(.caption).foregroundStyle(.secondary) }
        }
    }
}

struct RenameSpeakerAlert: ViewModifier {
    @Binding var raw: String?
    let style: SpeakerStyle
    let commit: (String, String) -> Void
    @State private var text = ""
    func body(content: Content) -> some View {
        content
            .onChange(of: raw) { _, r in text = r.map { style.name($0) == style.defaultName($0) ? "" : style.name($0) } ?? "" }
            .alert("Rename speaker", isPresented: Binding(get: { raw != nil }, set: { if !$0 { raw = nil } })) {
                TextField(raw.map { style.defaultName($0) } ?? "", text: $text)
                Button("Rename") { if let r = raw { commit(r, text) }; raw = nil }
                Button("Cancel", role: .cancel) { raw = nil }
            } message: { Text("Updates every line by this speaker. Leave empty to reset.") }
    }
}

extension View {
    func renameSpeaker(_ raw: Binding<String?>, style: SpeakerStyle, commit: @escaping (String, String) -> Void) -> some View {
        modifier(RenameSpeakerAlert(raw: raw, style: style, commit: commit))
    }
}

struct ExportButtons: View {
    let turns: [Turn]
    let style: SpeakerStyle
    let name: String
    @State private var copied = false
    var body: some View {
        HStack(spacing: 8) {
            Button { copy() } label: {
                Label(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc")
            }
            .keyboardShortcut("c", modifiers: [.command, .shift])
            Button { save() } label: { Label("Save…", systemImage: "square.and.arrow.down") }
                .keyboardShortcut("s", modifiers: .command)
        }
        .disabled(turns.isEmpty)
    }
    private func copy() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(style.plain(turns), forType: .string)
        copied = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copied = false }
    }
    private func save() {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.plainText]
        panel.nameFieldStringValue = name
        panel.directoryURL = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
        if panel.runModal() == .OK, let url = panel.url {
            try? style.plain(turns).write(to: url, atomically: true, encoding: .utf8)
        }
    }
}

struct TranscriptCard<Empty: View>: View {
    let turns: [Turn]
    let style: SpeakerStyle
    var onRename: ((String) -> Void)? = nil
    @ViewBuilder var empty: () -> Empty

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                if turns.isEmpty {
                    empty().frame(maxWidth: .infinity).padding(.top, 110)
                } else {
                    LazyVStack(alignment: .leading, spacing: 18) {
                        ForEach(turns) { t in TurnRow(turn: t, style: style, onRename: onRename).id(t.id) }
                        Color.clear.frame(height: 1).id("bottom")
                    }
                    .padding(24)
                    .textSelection(.enabled)
                }
            }
            .onChange(of: turns.last?.text) { _, _ in
                withAnimation(.easeOut(duration: 0.25)) { proxy.scrollTo("bottom", anchor: .bottom) }
            }
        }
        .background(.background, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(.separator.opacity(0.6)))
        .shadow(color: .black.opacity(0.04), radius: 8, y: 2)
    }
}

struct TurnRow: View {
    let turn: Turn
    let style: SpeakerStyle
    var onRename: ((String) -> Void)? = nil
    @State private var hover = false
    var body: some View {
        let color = Color(nsColor: style.color(turn.speaker))
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Circle().fill(color).frame(width: 8, height: 8)
                if let onRename {
                    Button { onRename(turn.speaker) } label: {
                        HStack(spacing: 4) {
                            Text(style.name(turn.speaker)).font(.system(size: 13, weight: .semibold))
                            Image(systemName: "pencil").font(.system(size: 10, weight: .semibold)).opacity(hover ? 1 : 0)
                        }
                        .foregroundStyle(color)
                    }
                    .buttonStyle(.plain).onHover { hover = $0 }.help("Rename this speaker")
                } else {
                    Text(style.name(turn.speaker)).font(.system(size: 13, weight: .semibold)).foregroundStyle(color)
                }
                Text(clock(turn.start)).font(.system(size: 11, design: .monospaced)).foregroundStyle(.tertiary)
            }
            Text(turn.text).font(.system(size: 15)).lineSpacing(3).padding(.leading, 16)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

struct EmptyState: View {
    let view: View_
    let phase: Phase
    var body: some View {
        VStack(spacing: 10) {
            Image(systemName: icon).font(.system(size: 34, weight: .light)).foregroundStyle(.tertiary)
            Text(title).font(.headline).foregroundStyle(.secondary)
            Text(subtitle).font(.subheadline).foregroundStyle(.tertiary).multilineTextAlignment(.center)
        }
    }
    private var icon: String {
        if view == .final { return "text.badge.checkmark" }
        return phase == .recording ? "waveform" : "mic"
    }
    private var title: String {
        if phase == .needsSetup { return "Not set up yet" }
        if phase.isFinishing { return "Ready for the next session" }
        if view == .final { return phase == .finalizing ? "Re-transcribing…" : "No final transcript yet" }
        return phase == .recording ? "Listening…" : "Ready when you are"
    }
    private var subtitle: String {
        if phase.isFinishing { return "Record unlocks when the previous session finishes processing." }
        if phase == .needsSetup { return "Run apps/mac/install.sh from your Murmur checkout, then reopen Murmur." }
        if view == .final { return "After you end a session, the whole recording is\nre-transcribed here with consistent speakers." }
        return phase == .recording ? "Text appears here as each piece is transcribed." : "Pick an input and press Record."
    }
}

struct RecordingDot: View {
    let phase: Phase
    @State private var on = false
    var body: some View {
        Circle()
            .fill(color)
            .frame(width: 10, height: 10)
            .opacity(phase == .recording && on ? 0.35 : 1)
            .animation(phase == .recording ? .easeInOut(duration: 0.7).repeatForever() : .default, value: on)
            .onAppear { on = true }
    }
    private var color: Color {
        switch phase {
        case .paused: return .orange
        case .recording: return .red
        default: return Color.secondary.opacity(0.3)
        }
    }
}

struct LevelBar: View {
    let level: Double
    let active: Bool
    var body: some View {
        GeometryReader { g in
            ZStack(alignment: .leading) {
                Capsule().fill(.quaternary)
                Capsule().fill(active ? Color.red : Color.secondary)
                    .frame(width: max(0, g.size.width * CGFloat(level)))
                    .animation(.linear(duration: 0.1), value: level)
            }
        }
    }
}

struct UpdateSheet: View {
    @EnvironmentObject var engine: EngineClient
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack { ProgressView().controlSize(.small); Text("Updating from GitHub…").font(.headline) }
            ScrollView {
                Text(engine.updateLog).font(.system(size: 11, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled)
            }
            .frame(height: 220)
            .background(.background.secondary, in: RoundedRectangle(cornerRadius: 8))
        }
        .padding(20).frame(width: 560)
    }
}
