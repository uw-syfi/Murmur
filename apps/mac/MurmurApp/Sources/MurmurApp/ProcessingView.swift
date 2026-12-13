import AppKit
import SwiftUI

// MARK: - a session that has ended but is still being processed
struct FinishingBanner: View {
    @EnvironmentObject var engine: EngineClient
    var body: some View {
        HStack(spacing: 10) {
            ProgressView().controlSize(.small)
            VStack(alignment: .leading, spacing: 1) {
                Text("Previous session is finishing").font(.callout.weight(.medium))
                Text("Its recording is saved. It'll appear in History when processing is done.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
        }
        .padding(12)
        .background(Color.accentColor.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
    }
}

struct ProcessingView: View {
    @EnvironmentObject var engine: EngineClient
    @State private var renaming: String? = nil
    private var hasFinal: Bool { !engine.final.isEmpty }
    /// Live text until Murmur's final pass arrives, then the final text replaces it in place.
    private var turns: [Turn] { hasFinal ? engine.final : engine.live }
    private var style: SpeakerStyle { SpeakerStyle(turns, names: engine.displayNames()) }

    var body: some View {
        VStack(spacing: 0) {
            Header()
            HStack(spacing: 10) {
                if hasFinal {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                    Text("Updated with Murmur's final transcript. Saving…").font(.callout)
                } else {
                    ProgressView().controlSize(.small)
                    Text(engine.phase == .finalizing ? "Murmur is checking the whole recording…"
                                                     : "Transcribing the last few seconds…")
                        .font(.callout)
                }
                Spacer()
                Label("Recording saved", systemImage: "checkmark.circle.fill")
                    .font(.caption).foregroundStyle(.green)
            }
            .padding(12)
            .background(Color.accentColor.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
            .padding(.horizontal, 24).padding(.bottom, 12)
            HStack {
                VersionLabel(final: hasFinal, note: hasFinal ? nil : "final check in progress")
                Spacer()
                ExportButtons(turns: turns, style: style, name: hasFinal ? "transcript-final.txt" : "transcript-live.txt")
            }
            .padding(.horizontal, 24).padding(.bottom, 8)
            TranscriptCard(turns: turns, style: style, onRename: { renaming = $0 }) {
                Text("No speech was transcribed.").foregroundStyle(.secondary)
            }
            .id(hasFinal)                       // fade from live to final text
            .transition(.opacity)
            .animation(.easeInOut(duration: 0.35), value: hasFinal)
            .padding(.horizontal, 24).padding(.bottom, 20)
            .renameSpeaker($renaming, style: style) { raw, name in engine.rename(raw, to: name) }
        }
    }
}
