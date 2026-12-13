// Renders the demo video: replays a recorded engine event log (record_events.py) into the app's real
// SwiftUI views offscreen, frame by frame, then muxes in the meeting audio. No screen recording needed.
//
// Build (from mac-app/Sources/MurmurApp):
//   swiftc -O -o /tmp/render_demo History.swift EngineClient.swift RootView.swift Header.swift SessionView.swift \
//     ProcessingView.swift HistoryDetail.swift Components.swift Settings.swift <copy of this file named main.swift>
// Run: /tmp/render_demo EVENTS.jsonl AUDIO.wav SESSIONS_DIR OUT.mp4
import AppKit
import AVFoundation
import SwiftUI

let fps: Int32 = 15
let intro = 2.0          // seconds of the idle "Ready" screen before Record
let outro = 4.0          // seconds holding on the saved session
let size = NSSize(width: 1200, height: 760)
let bg = CGColor(gray: 0.925, alpha: 1)

@MainActor func render(eventsPath: String, audioPath: String, sessions: String, out: String) async throws {
    NSApplication.shared.setActivationPolicy(.accessory)
    let events: [[String: Any]] = try String(contentsOfFile: eventsPath, encoding: .utf8)
        .split(separator: "\n").compactMap { try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
    let stopT = events.last { $0["type"] as? String == "stopped" }?["wall"] as? Double ?? 60
    let audioLen = try AVAudioFile(forReading: URL(fileURLWithPath: audioPath)).duration
    let total = intro + stopT + outro

    // App state, exactly as the real app would have it.
    let engine = EngineClient(preview: true)
    engine.devices = [InputDevice(id: 2, name: "Aggregate Device (Mic + BlackHole)")]
    engine.deviceID = 2
    let root = RootView(historyRoot: URL(fileURLWithPath: sessions), selection: .current, opaqueSidebar: true)
        .environmentObject(engine)
    let host = NSHostingView(rootView: root.frame(width: size.width, height: size.height))
    let win = NSWindow(contentRect: NSRect(origin: .init(x: 40, y: 40), size: size), styleMask: [.borderless],
                       backing: .buffered, defer: false)
    win.appearance = NSAppearance(named: .aqua)
    win.alphaValue = 0.01
    win.contentView = host
    win.orderFront(nil)
    RunLoop.main.run(until: Date().addingTimeInterval(0.5))

    // Video writer
    let px = host.bitmapImageRepForCachingDisplay(in: host.bounds)!
    // The sidebar column doesn't draw offscreen (blank with dark corners), so the video shows the main pane only.
    let cropX = 2 * 252
    let W = px.pixelsWide - cropX, H = px.pixelsHigh
    let tmpVideo = URL(fileURLWithPath: out + ".video.mp4")
    try? FileManager.default.removeItem(at: tmpVideo)
    let writer = try AVAssetWriter(outputURL: tmpVideo, fileType: .mp4)
    let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
        AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: W, AVVideoHeightKey: H,
        AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 6_000_000]])
    let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        kCVPixelBufferWidthKey as String: W, kCVPixelBufferHeightKey as String: H])
    writer.add(input)
    writer.startWriting(); writer.startSession(atSourceTime: .zero)

    var next = 0, recorded = false, ended = false
    let frames = Int(total * Double(fps))
    for k in 0..<frames {
        let tv = Double(k) / Double(fps), te = tv - intro
        if te >= 0 && !recorded {                       // user presses Record
            engine.record(chunk: 30, finalPass: true, cutMode: "fixed"); recorded = true
        }
        if te >= audioLen && !ended && engine.phase.isRecording {   // user presses End when the meeting is over
            engine.end(); ended = true
        }
        while next < events.count, let w = events[next]["wall"] as? Double, w <= te {
            engine.replay(events[next]); next += 1
        }
        RunLoop.main.run(until: Date().addingTimeInterval(0.02))
        host.layoutSubtreeIfNeeded()
        let rep = host.bitmapImageRepForCachingDisplay(in: host.bounds)!
        host.cacheDisplay(in: host.bounds, to: rep)

        while !input.isReadyForMoreMediaData { RunLoop.main.run(until: Date().addingTimeInterval(0.005)) }
        var pb: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &pb)
        guard let buf = pb else { continue }
        CVPixelBufferLockBaseAddress(buf, [])
        let ctx = CGContext(data: CVPixelBufferGetBaseAddress(buf), width: W, height: H, bitsPerComponent: 8,
                            bytesPerRow: CVPixelBufferGetBytesPerRow(buf), space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
        ctx.setFillColor(bg); ctx.fill(CGRect(x: 0, y: 0, width: W, height: H))   // no transparent (black) areas
        ctx.draw(rep.cgImage!.cropping(to: CGRect(x: cropX, y: 0, width: W, height: H))!,
                 in: CGRect(x: 0, y: 0, width: W, height: H))
        CVPixelBufferUnlockBaseAddress(buf, [])
        adaptor.append(buf, withPresentationTime: CMTime(value: CMTimeValue(k), timescale: fps))
        if k % (Int(fps) * 10) == 0 { print(String(format: "  %.0f / %.0f s", tv, total)) }
    }
    input.markAsFinished()
    await writer.finishWriting()

    // Mux: audio starts when Record is pressed.
    let comp = AVMutableComposition()
    let v = AVURLAsset(url: tmpVideo), a = AVURLAsset(url: URL(fileURLWithPath: audioPath))
    let vt = try await v.loadTracks(withMediaType: .video)[0], at = try await a.loadTracks(withMediaType: .audio)[0]
    let vdur = try await v.load(.duration), adur = try await a.load(.duration)
    try comp.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)!
        .insertTimeRange(CMTimeRange(start: .zero, duration: vdur), of: vt, at: .zero)
    try comp.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)!
        .insertTimeRange(CMTimeRange(start: .zero, duration: adur), of: at, at: CMTime(seconds: intro, preferredTimescale: 600))
    let outURL = URL(fileURLWithPath: out)
    try? FileManager.default.removeItem(at: outURL)
    let exp = AVAssetExportSession(asset: comp, presetName: AVAssetExportPresetHighestQuality)!
    try await exp.export(to: outURL, as: .mp4)
    try? FileManager.default.removeItem(at: tmpVideo)
    print("wrote \(out) (\(W)x\(H), \(String(format: "%.0f", total)) s)")
}

extension AVAudioFile { var duration: Double { Double(length) / fileFormat.sampleRate } }

let args = CommandLine.arguments
let sem = DispatchSemaphore(value: 0)
Task { @MainActor in
    do { try await render(eventsPath: args[1], audioPath: args[2], sessions: args[3], out: args[4]) }
    catch { print("error:", error) }
    exit(0)
}
RunLoop.main.run()
