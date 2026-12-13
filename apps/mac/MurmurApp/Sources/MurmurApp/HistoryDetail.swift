import AppKit
import SwiftUI

// MARK: - past session (view + edit)
struct HistoryDetail: View {
    let session: SessionRecord
    @ObservedObject var history: HistoryStore
    @Binding var selection: SidebarItem?
    @State private var view: View_ = .final
    @State private var confirmTrash = false
    @State private var confirmRevert = false
    @State private var editing = false
    @State private var draft: SessionRecord? = nil
    @State private var liveTouched = false
    @State private var finalTouched = false
    @State private var renaming: String? = nil
    @State private var quickRename: String? = nil
    @State private var newName = ""

    private var shown: SessionRecord { draft ?? session }
    private var showingFinal: Bool { view == .final && !shown.final.isEmpty }
    private var turns: [Turn] { showingFinal ? shown.final : shown.live }
    private var style: SpeakerStyle {
        SpeakerStyle(turns, names: HistoryStore.carryNames(shown.names, live: shown.live, final: shown.final))
    }

    var body: some View {
        VStack(spacing: 0) {
            Header(title: session.displayTitle,
                   subtitle: session.date.formatted(date: .complete, time: .shortened) + " · "
                       + durationText(session.duration) + (session.edited ? " · edited" : ""),
                   titleView: editing ? AnyView(titleEditor) : nil)
            HStack(spacing: 8) {
                VersionLabel(final: showingFinal,
                             note: showingFinal ? nil : (shown.final.isEmpty ? "no final pass" : "for comparison"))
                Spacer()
                if editing {
                    Button("Cancel") { cancel() }.keyboardShortcut(.escape, modifiers: [])
                    Button { save() } label: { Label("Done", systemImage: "checkmark") }
                        .buttonStyle(.borderedProminent).keyboardShortcut(.return, modifiers: .command)
                } else {
                    Button { begin() } label: { Label("Edit", systemImage: "pencil") }
                        .keyboardShortcut("e", modifiers: .command)
                    Menu {
                        if !session.final.isEmpty {
                            Button(view == .final ? "Show Live Version" : "Show Final Version") {
                                view = (view == .final) ? .live : .final
                            }
                            Divider()
                        }
                        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([session.url]) }
                        if session.edited { Button("Revert Text Edits…") { confirmRevert = true } }
                        Divider()
                        Button("Move to Trash…", role: .destructive) { confirmTrash = true }
                    } label: { Image(systemName: "ellipsis.circle") }
                    .menuStyle(.borderlessButton).fixedSize()
                    ExportButtons(turns: turns, style: style,
                                  name: exportName)
                }
            }
            .padding(.horizontal, 24).padding(.bottom, 8)
            if editing {
                EditableTranscript(turns: binding(), style: style, rename: { raw in
                    renaming = raw; newName = shown.names[raw] ?? ""
                })
                .padding(.horizontal, 24).padding(.bottom, 20)
            } else {
                TranscriptCard(turns: turns, style: style, onRename: { quickRename = $0 }) {
                    Text("No speech in this session.").foregroundStyle(.secondary)
                }
                .padding(.horizontal, 24).padding(.bottom, 20)
                .renameSpeaker($quickRename, style: style) { raw, name in history.rename(session, raw: raw, to: name) }
            }
        }
        .onAppear { view = session.final.isEmpty ? .live : .final }
        .confirmationDialog("Move this session to the Trash?", isPresented: $confirmTrash) {
            Button("Move to Trash", role: .destructive) { selection = .current; history.trash(session) }
        } message: { Text("You can restore it from the Trash in Finder.") }
        .confirmationDialog("Revert all text edits?", isPresented: $confirmRevert) {
            Button("Revert", role: .destructive) { history.revertText(session) }
        } message: { Text("The transcript goes back to what Murmur produced. Title and speaker names are kept.") }
        .alert("Rename speaker", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField(renaming.map { style.defaultName($0) } ?? "", text: $newName)
            Button("Rename") { applyRename() }
            Button("Cancel", role: .cancel) { renaming = nil }
        } message: { Text("Applies to every turn by this speaker. Leave empty to reset.") }
    }

    private var exportName: String {
        let base = shown.title.map { $0.replacingOccurrences(of: "/", with: "-") } ?? "transcript-\(session.url.lastPathComponent)"
        return "\(base)-\(view.rawValue.lowercased()).txt"
    }

    private var titleEditor: some View {
        TextField(session.date.formatted(date: .abbreviated, time: .shortened), text: Binding(
            get: { draft?.title ?? "" },
            set: { draft?.title = $0.isEmpty ? nil : $0 }))
            .textFieldStyle(.plain)
            .font(.system(size: 24, weight: .bold))
            .padding(.horizontal, 6).padding(.vertical, 2)
            .background(Color.secondary.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
            .frame(maxWidth: 420)
            .help("Session title")
    }

    private func binding() -> Binding<[Turn]> {
        Binding(
            get: { showingFinal ? (draft?.final ?? []) : (draft?.live ?? []) },
            set: { new in
                if showingFinal { draft?.final = new; finalTouched = true } else { draft?.live = new; liveTouched = true }
            })
    }

    private func begin() { draft = session; liveTouched = false; finalTouched = false; editing = true }
    private func cancel() { draft = nil; editing = false }
    private func save() {
        // End text editing first so the field's pending text is committed to `draft`,
        // then save on the next run-loop turn (a click on Done otherwise races the commit).
        NSApp.keyWindow?.makeFirstResponder(nil)
        DispatchQueue.main.async {
            guard let d = draft else { editing = false; return }
            func changed(_ a: [Turn], _ b: [Turn]) -> Bool {
                a.count != b.count || zip(a, b).contains { $0.text != $1.text || $0.speaker != $1.speaker }
            }
            history.save(d, liveEdited: liveTouched || changed(d.live, session.live),
                         finalEdited: finalTouched || changed(d.final, session.final))
            draft = nil; editing = false
        }
    }
    private func applyRename() {
        guard let raw = renaming else { return }
        let n = newName.trimmingCharacters(in: .whitespaces)
        if n.isEmpty { draft?.names.removeValue(forKey: raw) } else { draft?.names[raw] = n }
        renaming = nil
    }
}

/// Edit mode: rename/reassign speakers, edit text, delete turns.
struct EditableTranscript: View {
    @Binding var turns: [Turn]
    let style: SpeakerStyle
    let rename: (String) -> Void

    // Look rows up by id each time, so deleting a paragraph can't leave a binding pointing past the array.
    private func update(_ id: UUID, _ change: (inout Turn) -> Void) {
        guard let i = turns.firstIndex(where: { $0.id == id }) else { return }
        change(&turns[i])
    }
    private func textBinding(_ id: UUID) -> Binding<String> {
        Binding(get: { turns.first { $0.id == id }?.text ?? "" },
                set: { new in update(id) { $0.text = new } })
    }

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 14) {
                ForEach(turns) { turn in
                    let color = Color(nsColor: style.color(turn.speaker))
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 8) {
                            Circle().fill(color).frame(width: 8, height: 8)
                            Menu {
                                Button("Rename \(style.name(turn.speaker))…") { rename(turn.speaker) }
                                Section("Change speaker to") {
                                    ForEach(style.speakers, id: \.self) { raw in
                                        Button(style.name(raw)) { update(turn.id) { $0.speaker = raw } }
                                            .disabled(raw == turn.speaker)
                                    }
                                }
                            } label: {
                                Text(style.name(turn.speaker)).font(.system(size: 13, weight: .semibold)).foregroundStyle(color)
                            }
                            .menuStyle(.borderlessButton).fixedSize()
                            Text(clock(turn.start)).font(.system(size: 11, design: .monospaced)).foregroundStyle(.tertiary)
                            Spacer()
                            Button(role: .destructive) {
                                turns.removeAll { $0.id == turn.id }
                            } label: { Image(systemName: "trash") }
                            .buttonStyle(.borderless).foregroundStyle(.secondary).help("Delete this paragraph")
                        }
                        TextField("", text: textBinding(turn.id), axis: .vertical)
                            .textFieldStyle(.plain).font(.system(size: 15)).lineSpacing(3)
                            .padding(8)
                            .background(Color.secondary.opacity(0.07), in: RoundedRectangle(cornerRadius: 8))
                            .padding(.leading, 8)
                    }
                }
            }
            .padding(20)
        }
        .background(.background, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Color.accentColor.opacity(0.5)))
    }
}
