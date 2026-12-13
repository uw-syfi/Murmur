import SwiftUI

/// Live-session settings. The default is Murmur's own setup; everything else is experimental.
enum LiveDefaults {
    static let chunk = 30          // live chunk length (s)
    static let cutMode = "fixed"   // cut every `chunk` seconds
    static let finalPass = true    // after End: offline Murmur (5.5-min chunks, pyannote)
}

/// The settings, persisted. New keys, so everyone starts on the Murmur default.
struct LiveSettingsStorage: DynamicProperty {
    @AppStorage("live.chunk") var chunk = LiveDefaults.chunk
    @AppStorage("live.cutMode") var cutMode = LiveDefaults.cutMode
    @AppStorage("live.finalPass") var finalPass = LiveDefaults.finalPass

    var isDefault: Bool {
        chunk == LiveDefaults.chunk && cutMode == LiveDefaults.cutMode && finalPass == LiveDefaults.finalPass
    }
    func reset() {
        chunk = LiveDefaults.chunk; cutMode = LiveDefaults.cutMode; finalPass = LiveDefaults.finalPass
    }
}

/// Gear button next to Record; opens the settings popover.
struct SettingsButton: View {
    @State private var show = false
    var body: some View {
        Button { show.toggle() } label: { Image(systemName: "gearshape") }
            .help("Transcription settings")
            .popover(isPresented: $show, arrowEdge: .bottom) { SettingsPanel() }
    }
}

/// Shown next to Record only when something differs from the Murmur default.
struct ExperimentalTag: View {
    var body: some View {
        Label("Experimental", systemImage: "flask")
            .font(.caption.weight(.semibold))
            .foregroundStyle(.orange)
            .padding(.horizontal, 8).padding(.vertical, 3)
            .background(Color.orange.opacity(0.12), in: Capsule())
            .help("Using experimental settings. Open the gear menu to reset to the Murmur default.")
    }
}

struct SettingsPanel: View {
    private var s = LiveSettingsStorage()
    @State private var showExperimental = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            // Default
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: s.isDefault ? "checkmark.circle.fill" : "circle")
                    .font(.title3).foregroundStyle(s.isDefault ? Color.green : Color.secondary)
                VStack(alignment: .leading, spacing: 3) {
                    Text("Murmur default").font(.headline)
                    Text("Live text every 30 s with streaming speaker tracking. When you end, Murmur re-transcribes "
                         + "the whole recording (5.5-min chunks, pyannote speakers) for the final transcript.")
                        .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    Text("Benchmarked on AMI: 17.3 tcpWER final, 18.3 live.")
                        .font(.caption).foregroundStyle(.tertiary)
                }
                Spacer(minLength: 0)
                if !s.isDefault {
                    Button("Use default") { withAnimation { s.reset() } }.controlSize(.small)
                }
            }

            Divider()

            // Experimental
            DisclosureGroup(isExpanded: $showExperimental) {
                VStack(alignment: .leading, spacing: 12) {
                    row("Chunk length", "Longer is a little more accurate but text appears later.") {
                        Picker("", selection: s.$chunk) {
                            Text("15 s").tag(15); Text("30 s").tag(30); Text("60 s").tag(60)
                        }
                        .pickerStyle(.segmented).labelsHidden().frame(width: 170)
                    }
                    row("Cut chunks at", "Speaker turns: cut in a pause where someone finishes (Silero VAD + Smart Turn), "
                        + "so sentences aren't split. Same accuracy on AMI.") {
                        Picker("", selection: s.$cutMode) {
                            Text("Fixed length").tag("fixed")
                            Text("Speaker turns").tag("turns")
                        }
                        .labelsHidden().frame(width: 170)
                    }
                    row("Final pass", "Off: keep only the live transcript. Faster to finish, slightly less accurate.") {
                        Toggle("", isOn: s.$finalPass).toggleStyle(.switch).labelsHidden()
                    }
                }
                .padding(.top, 10)
            } label: {
                HStack(spacing: 6) {
                    Text("Experimental").font(.headline)
                    if !s.isDefault {
                        Text("in use").font(.caption.weight(.semibold)).foregroundStyle(.orange)
                    }
                }
            }
        }
        .padding(18)
        .frame(width: 420)
        .onAppear { showExperimental = !s.isDefault }
    }

    private func row<C: View>(_ title: String, _ help: String, @ViewBuilder control: () -> C) -> some View {
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.callout.weight(.medium))
                Text(help).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 12)
            control()
        }
    }
}
