import AppKit
import SwiftUI

// MARK: - header shared by both panes
struct Header: View {
    var title: String = "Murmur"
    var subtitle: String = "Live meeting transcription"
    /// Replaces the title text (e.g. a TextField while editing).
    var titleView: AnyView? = nil
    var trailing: AnyView = AnyView(EmptyView())
    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                if let titleView { titleView } else {
                    Text(title).font(.system(size: 24, weight: .bold)).lineLimit(1).truncationMode(.tail)
                }
                Text(subtitle).font(.system(size: 13)).foregroundStyle(.secondary).lineLimit(1)
            }
            PrivacyBadge().padding(.leading, 4)
            Spacer()
            trailing
        }
        .padding(.horizontal, 24).padding(.top, 18).padding(.bottom, 14)
    }
}

struct PrivacyBadge: View {
    @State private var hovering = false
    @State private var pinned = false
    var body: some View {
        HStack(spacing: 5) {
            Image(systemName: "lock.shield.fill")
            Text("On-device")
            Image(systemName: "info.circle").foregroundStyle(.secondary)
        }
        .font(.system(size: 11.5, weight: .medium))
        .foregroundStyle(.green)
        .padding(.horizontal, 9).padding(.vertical, 4)
        .background(Color.green.opacity(0.12), in: Capsule())
        .onHover { hovering = $0 }
        .onTapGesture { pinned.toggle() }
        .popover(isPresented: .constant(hovering || pinned), arrowEdge: .bottom) { PrivacyInfo() }
        .accessibilityLabel("On-device. Audio never leaves this Mac.")
    }
}

struct PrivacyInfo: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Private by design", systemImage: "lock.shield.fill").font(.headline).foregroundStyle(.green)
            row("cpu", "Speech-to-text runs locally on your Mac's Apple silicon. No cloud service is involved.")
            row("wifi.slash", "Audio and transcripts never leave this Mac. It works offline once models are downloaded.")
            row("externaldrive", "Everything is saved only in ~/Documents/Murmur.")
            Divider()
            Text("Powered by Murmur (UW SyFI) · MOSS-Transcribe-Diarize · pyannote · Nemotron")
                .font(.caption2).foregroundStyle(.tertiary)
        }
        .padding(16).frame(width: 330)
    }
    private func row(_ icon: String, _ text: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: icon).frame(width: 18).foregroundStyle(.secondary)
            Text(text).font(.callout).fixedSize(horizontal: false, vertical: true)
        }
    }
}
