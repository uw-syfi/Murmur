import AppKit
import Foundation

/// A past session on disk (~/Documents/Murmur/<yyyyMMdd-HHmmss>/).
struct SessionRecord: Identifiable, Hashable {
    var id: String { url.path }
    let url: URL
    let date: Date
    var duration: Double
    var live: [Turn]
    var final: [Turn]
    var title: String? = nil
    var names: [String: String] = [:]   // raw speaker label -> user's name
    var edited = false                  // transcript text has user edits
    var incomplete = false              // engine stopped mid-session (crash / forced quit)
    var displayTitle: String {
        if let t = title, !t.trimmingCharacters(in: .whitespaces).isEmpty { return t }
        return date.formatted(date: .abbreviated, time: .shortened)
    }
    var preview: String {
        let t = (final.first ?? live.first)?.text ?? "No speech"
        return t.count > 80 ? String(t.prefix(80)) + "…" : t
    }
    var best: [Turn] { final.isEmpty ? live : final }
    static func == (a: SessionRecord, b: SessionRecord) -> Bool { a.url == b.url }
    func hash(into h: inout Hasher) { h.combine(url) }
}

@MainActor
final class HistoryStore: ObservableObject {
    @Published var sessions: [SessionRecord] = []
    let root: URL

    init(root: URL) { self.root = root; reload() }

    func reload() {
        let fm = FileManager.default
        let dirs = (try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        sessions = dirs.compactMap(Self.load).sorted { $0.date > $1.date }
    }

    func trash(_ s: SessionRecord) {
        try? FileManager.default.trashItem(at: s.url, resultingItemURL: nil)
        reload()
    }

    static let stampFormat: DateFormatter = {
        let f = DateFormatter(); f.dateFormat = "yyyyMMdd-HHmmss"; f.locale = Locale(identifier: "en_US_POSIX"); return f
    }()

    static func load(_ dir: URL) -> SessionRecord? {
        guard let date = stampFormat.date(from: dir.lastPathComponent) else { return nil }
        let fm = FileManager.default
        // Preferred: structured session.json written by the engine.
        if let data = try? Data(contentsOf: dir.appendingPathComponent("session.json")),
           let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if j["discarded"] as? Bool == true { return nil }
            var live = turns(j["live"] as? [[String: Any]] ?? [], prefix: "")
            var final = turns(j["final"] as? [[String: Any]] ?? [], prefix: "F")
            if live.isEmpty && final.isEmpty { return nil }
            var rec = SessionRecord(url: dir, date: date, duration: j["duration_s"] as? Double ?? 0, live: live, final: final)
            rec.incomplete = j["incomplete"] as? Bool ?? false
            if let e = j["edits"] as? [String: Any] {   // user edits; originals above stay untouched
                rec.title = e["title"] as? String
                rec.names = e["speaker_names"] as? [String: String] ?? [:]
                if let l = e["live"] as? [[String: Any]] { live = rawTurns(l); rec.live = live; rec.edited = true }
                if let f = e["final"] as? [[String: Any]] { final = rawTurns(f); rec.final = final; rec.edited = true }
            }
            return rec
        }
        // Older sessions: parse the text files.
        let live = parseLive(try? String(contentsOf: dir.appendingPathComponent("live.txt"), encoding: .utf8))
        let final = parseFinal(try? String(contentsOf: dir.appendingPathComponent("final.txt"), encoding: .utf8))
        if live.isEmpty && final.isEmpty { return nil }
        var dur = 0.0
        if let attrs = try? fm.attributesOfItem(atPath: dir.appendingPathComponent("recording.wav").path),
           let size = attrs[.size] as? NSNumber {
            dur = max(0, (size.doubleValue - 44) / 32000)  // 16 kHz mono 16-bit
        }
        return SessionRecord(url: dir, date: date, duration: dur, live: live, final: final)
    }

    /// Edited turns are stored already merged, with their raw (prefixed) speaker labels.
    private static func rawTurns(_ arr: [[String: Any]]) -> [Turn] {
        arr.map { Turn(start: $0["start"] as? Double ?? 0, speaker: $0["speaker"] as? String ?? "?",
                       text: $0["text"] as? String ?? "") }
    }

    private static func dump(_ turns: [Turn]) -> [[String: Any]] {
        turns.map { ["start": $0.start, "speaker": $0.speaker, "text": $0.text] }
    }

    private func readJSON(_ s: SessionRecord) -> [String: Any] {
        let url = s.url.appendingPathComponent("session.json")
        if let d = try? Data(contentsOf: url), let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            return j
        }
        // Older session without session.json: store the originals re-read from its text files
        // (not the in-memory copy, which may already contain edits).
        func orig(_ t: [Turn], strip: Bool) -> [[String: Any]] {
            t.map { ["start": $0.start, "speaker": strip ? String($0.speaker.dropFirst()) : $0.speaker, "text": $0.text] }
        }
        let o = Self.load(s.url) ?? s
        return ["live": orig(o.live, strip: false), "final": orig(o.final, strip: true), "duration_s": o.duration]
    }

    private func writeJSON(_ s: SessionRecord, _ j: [String: Any]) {
        guard let d = try? JSONSerialization.data(withJSONObject: j, options: [.prettyPrinted, .sortedKeys]) else { return }
        try? d.write(to: s.url.appendingPathComponent("session.json"), options: .atomic)
    }

    /// Save title, speaker names and edited transcripts. Original transcript fields are never modified.
    func save(_ s: SessionRecord, liveEdited: Bool, finalEdited: Bool) {
        var j = readJSON(s)
        var e = j["edits"] as? [String: Any] ?? [:]
        e["title"] = s.title ?? NSNull()
        e["speaker_names"] = s.names
        if liveEdited { e["live"] = Self.dump(s.live) }
        if finalEdited { e["final"] = Self.dump(s.final) }
        e["updated"] = ISO8601DateFormatter().string(from: Date())
        j["edits"] = e
        writeJSON(s, j)
        reload()
    }

    /// Drop text edits (keeps title and speaker names).
    func revertText(_ s: SessionRecord) {
        var j = readJSON(s)
        if var e = j["edits"] as? [String: Any] {
            e.removeValue(forKey: "live"); e.removeValue(forKey: "final")
            j["edits"] = e
            writeJSON(s, j)
        }
        reload()
    }

    /// Match by standardized path: directory listings return URLs with a trailing slash.
    func record(for url: URL) -> SessionRecord? {
        let p = url.standardizedFileURL.path
        return sessions.first { $0.url.standardizedFileURL.path == p }
    }

    /// For each speaker in `b`, the speaker in `a` they overlap with most in time.
    /// Turns span from their start to the next turn's start. Used to carry live names to the final pass.
    static func mapSpeakers(from a: [Turn], to b: [Turn]) -> [String: String] {
        func spans(_ t: [Turn]) -> [(Double, Double, String)] {
            t.enumerated().map { i, x in (x.start, i + 1 < t.count ? t[i + 1].start : x.start + 10, x.speaker) }
        }
        let sa = spans(a), sb = spans(b)
        var overlap: [String: [String: Double]] = [:]
        for (b0, b1, bs) in sb {
            for (a0, a1, aspk) in sa where a1 > b0 && a0 < b1 {
                overlap[bs, default: [:]][aspk, default: 0] += min(a1, b1) - max(a0, b0)
            }
        }
        return overlap.compactMapValues { $0.max { $0.value < $1.value }?.key }
    }

    /// Names keyed by live labels, extended to final-pass labels that map onto them (unless named already).
    static func carryNames(_ names: [String: String], live: [Turn], final: [Turn]) -> [String: String] {
        var out = names
        for (f, l) in mapSpeakers(from: live, to: final) where out[f] == nil {
            if let n = names[l] { out[f] = n }
        }
        for (l, f) in mapSpeakers(from: final, to: live) where out[l] == nil {
            if let n = names[f] { out[l] = n }
        }
        return out
    }

    /// Rename one speaker and save right away. The counterpart in the other transcript (live <-> final)
    /// follows if it had no name of its own, or shared the old name.
    func rename(_ s: SessionRecord, raw: String, to name: String) {
        var rec = s
        let old = rec.names[raw]
        let n = name.trimmingCharacters(in: .whitespaces)
        let isFinal = raw.hasPrefix("F")
        let map = isFinal ? Self.mapSpeakers(from: rec.final, to: rec.live) : Self.mapSpeakers(from: rec.live, to: rec.final)
        let counterparts = map.filter { $0.value == raw }.map(\.key)
        for k in [raw] + counterparts where k == raw || rec.names[k] == nil || rec.names[k] == old {
            if n.isEmpty { rec.names.removeValue(forKey: k) } else { rec.names[k] = n }
        }
        save(rec, liveEdited: false, finalEdited: false)
    }

    private static func turns(_ arr: [[String: Any]], prefix: String) -> [Turn] {
        var out: [Turn] = []
        for s in arr {
            let text = (s["text"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }
            let spk = prefix + (s["speaker"] as? String ?? "?")
            if var last = out.last, last.speaker == spk {
                last.text += " " + text; out[out.count - 1] = last
            } else {
                out.append(Turn(start: s["start"] as? Double ?? 0, speaker: spk, text: text))
            }
        }
        return out
    }

    // "[0:01:23] SPEAKER_00: text"
    private static func parseLive(_ s: String?) -> [Turn] {
        guard let s else { return [] }
        let re = try! NSRegularExpression(pattern: #"^\[(\d+):(\d+):(\d+)\]\s+(\S+):\s?(.*)$"#)
        var arr: [[String: Any]] = []
        for line in s.split(separator: "\n") {
            let l = String(line)
            guard let m = re.firstMatch(in: l, range: NSRange(l.startIndex..., in: l)) else { continue }
            func g(_ i: Int) -> String { String(l[Range(m.range(at: i), in: l)!]) }
            let t = Double(g(1))! * 3600 + Double(g(2))! * 60 + Double(g(3))!
            arr.append(["start": t, "speaker": g(4), "text": g(5)])
        }
        return turns(arr, prefix: "")
    }

    // "[   0.10-   2.35] SPEAKER_01: text"
    private static func parseFinal(_ s: String?) -> [Turn] {
        guard let s else { return [] }
        let re = try! NSRegularExpression(pattern: #"^\[\s*([\d.]+)-\s*[\d.]+\]\s+(\S+):\s?(.*)$"#)
        var arr: [[String: Any]] = []
        for line in s.split(separator: "\n") {
            let l = String(line)
            guard let m = re.firstMatch(in: l, range: NSRange(l.startIndex..., in: l)) else { continue }
            func g(_ i: Int) -> String { String(l[Range(m.range(at: i), in: l)!]) }
            arr.append(["start": Double(g(1)) ?? 0, "speaker": g(2), "text": g(3)])
        }
        return turns(arr, prefix: "F")
    }
}

/// Speaker names/colours for a list of turns, numbered by first appearance.
struct SpeakerStyle {
    private var order: [String] = []
    private var names: [String: String] = [:]
    init(_ turns: [Turn], names: [String: String] = [:]) {
        for t in turns where !order.contains(t.speaker) { order.append(t.speaker) }
        self.names = names
    }
    var speakers: [String] { order }
    static let palette: [NSColor] = [.systemIndigo, .systemOrange, .systemGreen, .systemPink, .systemCyan,
                                     .systemPurple, .systemBrown, .systemTeal]
    func defaultName(_ raw: String) -> String { "Speaker \((order.firstIndex(of: raw) ?? 0) + 1)" }
    func name(_ raw: String) -> String {
        if let n = names[raw], !n.trimmingCharacters(in: .whitespaces).isEmpty { return n }
        return defaultName(raw)
    }
    func color(_ raw: String) -> NSColor { Self.palette[(order.firstIndex(of: raw) ?? 0) % Self.palette.count] }
    func plain(_ turns: [Turn]) -> String {
        turns.map { "\(name($0.speaker)) [\(clock($0.start))]\n\($0.text)" }.joined(separator: "\n\n") + "\n"
    }
}
