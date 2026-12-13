import AppKit
import SwiftUI

enum View_: String, CaseIterable, Identifiable { case live = "Live", final = "Final"; var id: String { rawValue } }

enum SidebarItem: Hashable { case current; case processing; case past(URL) }

// MARK: - root
struct RootView: View {
    @EnvironmentObject var engine: EngineClient
    @StateObject private var history: HistoryStore
    @State private var selection: SidebarItem?

    /// Opaque sidebar for offscreen rendering (translucent materials don't draw into a bitmap).
    private let opaqueSidebar: Bool

    init(historyRoot: URL = EngineClient.sessions, selection: SidebarItem? = .current, opaqueSidebar: Bool = false) {
        _history = StateObject(wrappedValue: HistoryStore(root: historyRoot))
        _selection = State(initialValue: selection)
        self.opaqueSidebar = opaqueSidebar
    }

    var body: some View {
        NavigationSplitView {
            Sidebar(history: history, selection: $selection)
                .navigationSplitViewColumnWidth(min: 210, ideal: 240, max: 320)
                .scrollContentBackground(opaqueSidebar ? .hidden : .automatic)
                .background(opaqueSidebar ? Color(nsColor: NSColor(white: 0.93, alpha: 1)) : Color.clear)
        } detail: {
            if case .past(let url) = selection, let s = history.record(for: url) {
                HistoryDetail(session: s, history: history, selection: $selection).id(url)
            } else if selection == .processing && engine.phase.isFinishing {
                ProcessingView()
            } else {
                SessionView()
            }
        }
        .onAppear {
            engine.onSessionSaved = { dir, names in
                history.reload()
                if let dir, !names.isEmpty, var rec = history.record(for: URL(fileURLWithPath: dir)) {
                    rec.names = HistoryStore.carryNames(names, live: rec.live, final: rec.final)
                    history.save(rec, liveEdited: false, finalEdited: false)
                }
                // If the user was watching the final pass, show the saved session.
                if selection == .processing {
                    if let dir, history.record(for: URL(fileURLWithPath: dir)) != nil {
                        selection = .past(URL(fileURLWithPath: dir))
                    } else {
                        selection = .current
                    }
                }
            }
        }
        .onChange(of: engine.phase) { old, new in
            // Pressing End moves the session into History while it finishes.
            if new == .ending && old.isRecording && !engine.restartPending && selection == .current {
                selection = .processing
            }
        }
        .sheet(isPresented: .constant(engine.updating)) { UpdateSheet().environmentObject(engine) }
    }
}

// MARK: - sidebar
struct Sidebar: View {
    @EnvironmentObject var engine: EngineClient
    @ObservedObject var history: HistoryStore
    @Binding var selection: SidebarItem?

    var body: some View {
        List(selection: $selection) {
            Section {
                Label {
                    Text(engine.phase.isRecording ? "Recording…" : "New session")
                } icon: {
                    Image(systemName: engine.phase.isRecording ? "record.circle.fill" : "plus.circle")
                        .foregroundStyle(engine.phase.isRecording ? Color.red : Color.accentColor)
                }
                .tag(SidebarItem.current)
            }
            Section("History") {
                if engine.phase.isFinishing && !engine.restartPending {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Finishing…").font(.callout.weight(.medium))
                            Text(engine.phase == .finalizing ? "Final pass · saved" : "Transcribing last part · saved")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    .padding(.vertical, 3)
                    .tag(SidebarItem.processing)
                }
                if history.sessions.isEmpty && !engine.phase.isFinishing {
                    Text("Past sessions appear here.").font(.callout).foregroundStyle(.tertiary)
                }
                ForEach(history.sessions.filter { s in
                    !(engine.phase.inSession && engine.sessionDir.map {
                        URL(fileURLWithPath: $0).standardizedFileURL.path == s.url.standardizedFileURL.path } == true)
                }) { s in
                    VStack(alignment: .leading, spacing: 3) {
                        Text(s.displayTitle).font(.callout.weight(.medium)).lineLimit(1)
                        Text(s.preview).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                        Text(durationText(s.duration) + (s.incomplete ? " · interrupted" : (s.final.isEmpty ? " · live only" : "")))
                            .font(.caption2).foregroundStyle(.tertiary)
                    }
                    .padding(.vertical, 3)
                    .tag(SidebarItem.past(s.url))
                    .contextMenu {
                        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([s.url]) }
                        Divider()
                        Button("Move to Trash", role: .destructive) {
                            if selection == .past(s.url) { selection = .current }
                            history.trash(s)
                        }
                    }
                }
            }
        }
        .listStyle(.sidebar)
        .toolbar {
            ToolbarItem {
                Button { history.reload() } label: { Label("Refresh", systemImage: "arrow.clockwise") }
                    .help("Reload history")
            }
        }
    }
}

func durationText(_ s: Double) -> String {
    let m = Int(s) / 60
    return m >= 60 ? "\(m / 60) h \(m % 60) min" : (m > 0 ? "\(m) min" : "\(Int(s)) s")
}
