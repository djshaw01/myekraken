import CoreAudio
import CoreGraphics
import CoreMedia
import Foundation
import ScreenCaptureKit
import Synchronization

private let kStatusOk = MkScStatus(MK_SC_OK)
private let kStatusPermissionDenied = MkScStatus(MK_SC_ERR_PERMISSION_DENIED)
private let kStatusSourceUnavailable = MkScStatus(MK_SC_ERR_SOURCE_UNAVAILABLE)
private let kStatusUnsupportedFormat = MkScStatus(MK_SC_ERR_UNSUPPORTED_FORMAT)
private let kStatusStreamFailed = MkScStatus(MK_SC_ERR_STREAM_FAILED)
private let kStatusInvalidArg = MkScStatus(MK_SC_ERR_INVALID_ARG)
private let kSourceKindDisplay = MkScSourceKind(MK_SC_KIND_DISPLAY)
private let kSourceKindApplication = MkScSourceKind(MK_SC_KIND_APPLICATION)

private func writeError(_ message: String, buf: UnsafeMutablePointer<CChar>?, len: UInt32) {
    guard let buf, len > 1 else { return }
    let utf8 = Array(message.utf8)
    let copyLen = min(utf8.count, Int(len) - 1)
    for i in 0..<copyLen {
        buf[i] = CChar(bitPattern: utf8[i])
    }
    buf[copyLen] = 0
}

private final class ScreenCapBridgeBox: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    private static let maxChunkFrames = 8192
    private static let audioListBytes = 16_384

    private let onAudio: MkScAudioCallback
    private let onEvent: MkScEventCallback?
    private let userData: UnsafeMutableRawPointer?
    private let sampleQueue = DispatchQueue(label: "com.myekraken.screencap.audio", qos: .userInteractive)
    private let isActive = Atomic<Bool>(true)
    private let didEmitEvent = Atomic<Bool>(false)

    private let audioListStorage = UnsafeMutableRawPointer.allocate(
        byteCount: ScreenCapBridgeBox.audioListBytes,
        alignment: MemoryLayout<AudioBufferList>.alignment
    )
    private let interleavedLeft = UnsafeMutablePointer<Float>.allocate(capacity: ScreenCapBridgeBox.maxChunkFrames)
    private let interleavedRight = UnsafeMutablePointer<Float>.allocate(capacity: ScreenCapBridgeBox.maxChunkFrames)
    private var stream: SCStream?

    init(
        onAudio: MkScAudioCallback,
        onEvent: MkScEventCallback?,
        userData: UnsafeMutableRawPointer?
    ) {
        self.onAudio = onAudio
        self.onEvent = onEvent
        self.userData = userData
        super.init()
    }

    deinit {
        audioListStorage.deallocate()
        interleavedLeft.deallocate()
        interleavedRight.deallocate()
    }

    func attach(stream: SCStream) {
        self.stream = stream
    }

    func startCapture(filter: SCContentFilter) throws {
        let config = SCStreamConfiguration()
        config.capturesAudio = true
        config.excludesCurrentProcessAudio = true
        config.channelCount = 2
        config.width = 2
        config.height = 2
        config.minimumFrameInterval = CMTime(value: 1, timescale: 2)

        let captureStream = SCStream(filter: filter, configuration: config, delegate: self)
        try captureStream.addStreamOutput(self, type: .audio, sampleHandlerQueue: sampleQueue)

        let sem = DispatchSemaphore(value: 0)
        var startError: Error?
        Task {
            do {
                try await captureStream.startCapture()
            } catch {
                startError = error
            }
            sem.signal()
        }
        sem.wait()
        if let startError {
            throw startError
        }
        self.stream = captureStream
    }

    func stopAndDrain() {
        isActive.store(false, ordering: .releasing)
        if let activeStream = stream {
            stream = nil
            let sem = DispatchSemaphore(value: 0)
            Task {
                try? await activeStream.stopCapture()
                sem.signal()
            }
            sem.wait()
        }
        // Drain any in-flight audio callback before returning to Rust.
        sampleQueue.sync {}
    }

    private func emitEventOnce(status: MkScStatus, message: String) {
        guard isActive.load(ordering: .acquiring) else { return }
        let (exchanged, _) = didEmitEvent.compareExchange(
            expected: false,
            desired: true,
            ordering: .acquiringAndReleasing
        )
        guard exchanged, let onEvent else { return }
        message.withCString { cstr in
            onEvent(userData, status, cstr)
        }
    }

    func stream(
        _ stream: SCStream,
        didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
        of type: SCStreamOutputType
    ) {
        guard type == .audio,
              isActive.load(ordering: .acquiring),
              let format = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(format)?.pointee else {
            return
        }

        let isFloat32PCM = asbd.mFormatID == kAudioFormatLinearPCM
            && (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
            && asbd.mBitsPerChannel == 32
        guard isFloat32PCM else {
            emitEventOnce(status: kStatusUnsupportedFormat, message: "System audio format is not Float32 PCM.")
            return
        }

        var ablSize = 0
        guard CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: &ablSize,
            bufferListOut: nil,
            bufferListSize: 0,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: 0,
            blockBufferOut: nil
        ) == noErr, ablSize <= Self.audioListBytes else {
            return
        }

        let list = audioListStorage.assumingMemoryBound(to: AudioBufferList.self)
        var retained: CMBlockBuffer?
        guard CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: list,
            bufferListSize: ablSize,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: 0,
            blockBufferOut: &retained
        ) == noErr else {
            return
        }

        let buffers = UnsafeMutableAudioBufferListPointer(list)
        let totalFrames = Int(CMSampleBufferGetNumSamples(sampleBuffer))
        guard totalFrames > 0, !buffers.isEmpty else { return }

        let sampleRate = asbd.mSampleRate > 0 ? asbd.mSampleRate : 48_000.0
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let hostTime = pts.isValid && pts.value > 0 ? UInt64(pts.value) : DispatchTime.now().uptimeNanoseconds

        let isNonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0
        if isNonInterleaved || buffers.count >= 2 {
            guard let leftRaw = buffers[0].mData else { return }
            let leftAvail = Int(buffers[0].mDataByteSize) / MemoryLayout<Float>.stride
            let leftBase = leftRaw.assumingMemoryBound(to: Float.self)
            var rightBase: UnsafePointer<Float>?
            var usable = min(totalFrames, leftAvail)
            if buffers.count > 1, let rightRaw = buffers[1].mData {
                let rightAvail = Int(buffers[1].mDataByteSize) / MemoryLayout<Float>.stride
                usable = min(usable, rightAvail)
                rightBase = UnsafePointer(rightRaw.assumingMemoryBound(to: Float.self))
            }
            guard usable > 0 else { return }
            var offset = 0
            while offset < usable {
                let chunk = min(usable - offset, Self.maxChunkFrames)
                let lPtr = UnsafePointer(leftBase.advanced(by: offset))
                let rPtr = rightBase.map { $0.advanced(by: offset) }
                onAudio(userData, lPtr, rPtr, UInt32(chunk), sampleRate, hostTime)
                offset += chunk
            }
        } else {
            guard let raw = buffers[0].mData else { return }
            let channels = max(1, Int(buffers[0].mNumberChannels))
            let totalFloats = Int(buffers[0].mDataByteSize) / MemoryLayout<Float>.stride
            let usable = min(totalFrames, totalFloats / channels)
            guard usable > 0 else { return }
            let src = raw.assumingMemoryBound(to: Float.self)
            var offset = 0
            while offset < usable {
                let chunk = min(usable - offset, Self.maxChunkFrames)
                if channels == 1 {
                    onAudio(userData, UnsafePointer(src.advanced(by: offset)), nil, UInt32(chunk), sampleRate, hostTime)
                } else {
                    for i in 0..<chunk {
                        let base = (offset + i) * channels
                        interleavedLeft[i] = src[base]
                        interleavedRight[i] = src[base + 1]
                    }
                    onAudio(
                        userData,
                        UnsafePointer(interleavedLeft),
                        UnsafePointer(interleavedRight),
                        UInt32(chunk),
                        sampleRate,
                        hostTime
                    )
                }
                offset += chunk
            }
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: any Error) {
        emitEventOnce(status: kStatusStreamFailed, message: error.localizedDescription)
    }
}

private func fetchShareableContent() -> (SCShareableContent?, Error?) {
    let sem = DispatchSemaphore(value: 0)
    var contentOut: SCShareableContent?
    var errorOut: Error?
    Task {
        do {
            contentOut = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        } catch {
            errorOut = error
        }
        sem.signal()
    }
    sem.wait()
    return (contentOut, errorOut)
}

@_cdecl("mk_sc_has_permission")
public func mk_sc_has_permission() -> Bool {
    CGPreflightScreenCaptureAccess()
}

@_cdecl("mk_sc_request_permission")
public func mk_sc_request_permission() -> Bool {
    CGRequestScreenCaptureAccess()
}

@_cdecl("mk_sc_list_sources")
public func mk_sc_list_sources(_ outList: UnsafeMutablePointer<MkScSourceList>?) -> MkScStatus {
    guard let outList else { return kStatusInvalidArg }
    outList.pointee = MkScSourceList(items: nil, count: 0)
    guard CGPreflightScreenCaptureAccess() else {
        return kStatusPermissionDenied
    }
    let (content, error) = fetchShareableContent()
    guard let content else {
        return error != nil ? kStatusPermissionDenied : kStatusSourceUnavailable
    }

    var results: [MkScSourceInfo] = []
    for display in content.displays {
        let idStr = String(display.displayID)
        let nameStr = "System Audio (Display \(display.displayID))"
        results.append(
            MkScSourceInfo(
                kind: kSourceKindDisplay,
                display_id: display.displayID,
                process_id: 0,
                id_utf8: strdup(idStr),
                name_utf8: strdup(nameStr)
            )
        )
    }

    let ownPID = ProcessInfo.processInfo.processIdentifier
    var seen = Set<String>()
    for app in content.applications {
        guard app.processID != ownPID, !app.bundleIdentifier.isEmpty, !app.applicationName.isEmpty else {
            continue
        }
        if seen.insert(app.bundleIdentifier).inserted {
            results.append(
                MkScSourceInfo(
                    kind: kSourceKindApplication,
                    display_id: 0,
                    process_id: app.processID,
                    id_utf8: strdup(app.bundleIdentifier),
                    name_utf8: strdup(app.applicationName)
                )
            )
        }
    }

    if results.isEmpty {
        return kStatusOk
    }

    let buf = UnsafeMutablePointer<MkScSourceInfo>.allocate(capacity: results.count)
    for (idx, item) in results.enumerated() {
        buf.advanced(by: idx).initialize(to: item)
    }
    outList.pointee = MkScSourceList(items: UnsafePointer(buf), count: UInt32(results.count))
    return kStatusOk
}

@_cdecl("mk_sc_free_source_list")
public func mk_sc_free_source_list(_ list: MkScSourceList) {
    guard let items = list.items, list.count > 0 else { return }
    let mutable = UnsafeMutablePointer(mutating: items)
    for i in 0..<Int(list.count) {
        if let id = mutable[i].id_utf8 { free(UnsafeMutablePointer(mutating: id)) }
        if let name = mutable[i].name_utf8 { free(UnsafeMutablePointer(mutating: name)) }
    }
    mutable.deinitialize(count: Int(list.count))
    mutable.deallocate()
}

@_cdecl("mk_sc_start_system")
public func mk_sc_start_system(
    _ displayID: UInt32,
    _ onAudio: MkScAudioCallback?,
    _ onEvent: MkScEventCallback?,
    _ userData: UnsafeMutableRawPointer?,
    _ outStream: UnsafeMutablePointer<UnsafeMutableRawPointer?>?,
    _ errBuf: UnsafeMutablePointer<CChar>?,
    _ errBufLen: UInt32
) -> MkScStatus {
    guard let onAudio, let outStream else { return kStatusInvalidArg }
    outStream.pointee = nil

    let (content, error) = fetchShareableContent()
    guard let content else {
        writeError(error?.localizedDescription ?? "Screen & System Audio permission required.", buf: errBuf, len: errBufLen)
        return kStatusPermissionDenied
    }
    let display = content.displays.first(where: { $0.displayID == displayID }) ?? content.displays.first
    guard let display else {
        writeError("No display available for system audio capture.", buf: errBuf, len: errBufLen)
        return kStatusSourceUnavailable
    }

    let filter = SCContentFilter(display: display, excludingWindows: [])
    let box = ScreenCapBridgeBox(onAudio: onAudio, onEvent: onEvent, userData: userData)
    do {
        try box.startCapture(filter: filter)
        outStream.pointee = Unmanaged.passRetained(box).toOpaque()
        return kStatusOk
    } catch {
        writeError(error.localizedDescription, buf: errBuf, len: errBufLen)
        return kStatusStreamFailed
    }
}

@_cdecl("mk_sc_start_application")
public func mk_sc_start_application(
    _ bundleIDUTF8: UnsafePointer<CChar>?,
    _ onAudio: MkScAudioCallback?,
    _ onEvent: MkScEventCallback?,
    _ userData: UnsafeMutableRawPointer?,
    _ outStream: UnsafeMutablePointer<UnsafeMutableRawPointer?>?,
    _ errBuf: UnsafeMutablePointer<CChar>?,
    _ errBufLen: UInt32
) -> MkScStatus {
    guard let bundleIDUTF8, let onAudio, let outStream else { return kStatusInvalidArg }
    outStream.pointee = nil
    let bundleID = String(cString: bundleIDUTF8)

    let (content, error) = fetchShareableContent()
    guard let content else {
        writeError(error?.localizedDescription ?? "Screen & System Audio permission required.", buf: errBuf, len: errBufLen)
        return kStatusPermissionDenied
    }
    guard let display = content.displays.first else {
        writeError("No display available for application audio capture.", buf: errBuf, len: errBufLen)
        return kStatusSourceUnavailable
    }
    guard let app = content.applications.first(where: { $0.bundleIdentifier == bundleID }) else {
        writeError("Application '\(bundleID)' is not running.", buf: errBuf, len: errBufLen)
        return kStatusSourceUnavailable
    }

    let filter = SCContentFilter(display: display, including: [app], exceptingWindows: [])
    let box = ScreenCapBridgeBox(onAudio: onAudio, onEvent: onEvent, userData: userData)
    do {
        try box.startCapture(filter: filter)
        outStream.pointee = Unmanaged.passRetained(box).toOpaque()
        return kStatusOk
    } catch {
        writeError(error.localizedDescription, buf: errBuf, len: errBufLen)
        return kStatusStreamFailed
    }
}

@_cdecl("mk_sc_stop")
public func mk_sc_stop(_ streamPtr: UnsafeMutableRawPointer?) {
    guard let streamPtr else { return }
    let box = Unmanaged<ScreenCapBridgeBox>.fromOpaque(streamPtr).takeRetainedValue()
    box.stopAndDrain()
}
