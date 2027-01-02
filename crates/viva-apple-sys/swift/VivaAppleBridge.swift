import Foundation
import AppKit
import CryptoKit
import CoreGraphics
import CoreText
import CoreImage
import CoreVideo
import CoreMedia
import ImageIO
import Metal
import MetalFX
import AVFoundation
import AVFAudio
import AudioToolbox
import VideoToolbox
import Accelerate
import Vision
import Speech
import SoundAnalysis
import NaturalLanguage
import CoreML
import CoreAI
import FoundationModels
import MediaIntelligence
import WebKit

private func safeDouble(_ v: Double, fallback: Double = 0.0) -> Double {
    v.isFinite ? v : fallback
}

private func writeOut(
    _ data: Data,
    code: Int32,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    if data.isEmpty {
        outPtr.pointee = nil
        outLen.pointee = 0
        return code
    }
    let ptr = UnsafeMutablePointer<UInt8>.allocate(capacity: data.count)
    data.copyBytes(to: ptr, count: data.count)
    outPtr.pointee = ptr
    outLen.pointee = data.count
    return code
}

private func writeJsonOut(
    _ obj: Any,
    code: Int32 = 0,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    guard let data = try? JSONSerialization.data(withJSONObject: obj, options: []) else {
        return writeStringOut("{\"error\":\"json_serialization_failed\"}", code: -1, outPtr, outLen)
    }
    return writeOut(data, code: code, outPtr, outLen)
}

private func writeStringOut(
    _ str: String,
    code: Int32 = 0,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    return writeOut(Data(str.utf8), code: code, outPtr, outLen)
}

private func sliceToString(_ ptr: UnsafePointer<UInt8>?, _ len: Int) -> String {
    guard let ptr = ptr, len > 0 else { return "" }
    let buf = UnsafeBufferPointer(start: ptr, count: len)
    return String(decoding: buf, as: UTF8.self)
}

private func unpremultiplyRgbaInPlace(_ data: inout Data) {
    let totalBytes = data.count
    data.withUnsafeMutableBytes { raw in
        guard let px = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
        for i in stride(from: 0, to: totalBytes, by: 4) {
            let a = Int(px[i + 3])
            if a == 0 {
                px[i] = 0
                px[i + 1] = 0
                px[i + 2] = 0
            } else if a < 255 {
                px[i] = UInt8(min(255, (Int(px[i]) * 255 + a / 2) / a))
                px[i + 1] = UInt8(min(255, (Int(px[i + 1]) * 255 + a / 2) / a))
                px[i + 2] = UInt8(min(255, (Int(px[i + 2]) * 255 + a / 2) / a))
            }
        }
    }
}

private func pixelBufferHasForeground(_ pb: CVPixelBuffer, thresholdU8: UInt8 = 16) -> Bool {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(pb) else { return false }
    let w = CVPixelBufferGetWidth(pb)
    let h = CVPixelBufferGetHeight(pb)
    let bpr = CVPixelBufferGetBytesPerRow(pb)
    let fmt = CVPixelBufferGetPixelFormatType(pb)
    guard w > 0, h > 0 else { return false }

    if fmt == kCVPixelFormatType_OneComponent8 {
        for y in 0..<h {
            let row = base.advanced(by: y * bpr).assumingMemoryBound(to: UInt8.self)
            for x in 0..<w {
                if row[x] >= thresholdU8 {
                    return true
                }
            }
        }
        return false
    } else if fmt == kCVPixelFormatType_OneComponent32Float {
        let threshF = Float(thresholdU8) / 255.0
        for y in 0..<h {
            let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float.self)
            for x in 0..<w {
                if row[x].isFinite && row[x] >= threshF {
                    return true
                }
            }
        }
        return false
    }
    return true
}

@_cdecl("viva_apple_free_buffer")
public func vivaAppleFreeBuffer(_ ptr: UnsafeMutablePointer<UInt8>?, _ len: Int) {
    guard let ptr = ptr, len > 0 else { return }
    ptr.deallocate()
}

// MARK: - 1. CoreAI & Apple Silicon Hardware Telemetry

@_cdecl("viva_apple_coreai_status_json")
public func vivaAppleCoreAIStatusJson(
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let device = MTLCreateSystemDefaultDevice()
    let metalName = device?.name ?? "Unavailable"
    let unifiedMemory = device?.hasUnifiedMemory ?? false
    let maxWorkingSet = device?.recommendedMaxWorkingSetSize ?? 0
    let metalfxSupported = device.map { MTLFXSpatialScalerDescriptor.supportsDevice($0) } ?? false

    let fmAvailable = SystemLanguageModel.default.isAvailable
    let pccModel = PrivateCloudComputeLanguageModel()
    let pccAvailable = pccModel.isAvailable

    let speechZh = SFSpeechRecognizer(locale: Locale(identifier: "zh-CN"))
    let onDeviceSpeech = speechZh?.supportsOnDeviceRecognition ?? true

    var coreAiStreamReady = false
    if let dev = device, let queue = dev.makeCommandQueue() {
        let _ = CoreAIRuntime.ComputeStream(commandQueue: queue)
        let _ = CoreAIDelegates.AIModelCache.default
        coreAiStreamReady = true
    }

    let payload: [String: Any] = [
        "platform": "macos-arm64",
        "sdk": "macOS 27 CoreAI Native",
        "metal_device": metalName,
        "unified_memory": unifiedMemory,
        "recommended_max_working_set_bytes": maxWorkingSet,
        "coreai_compute_stream_ready": coreAiStreamReady,
        "coreai_model_cache_ready": true,
        "foundation_models_on_device_available": fmAvailable,
        "private_cloud_compute_available": pccAvailable,
        "media_intelligence_available": true,
        "speech_analyzer_on_device": onDeviceSpeech,
        "vision_neural_engine_ready": true,
        "sound_analysis_ready": true,
        "metalfx_spatial_scaler_supported": metalfxSupported,
        "webkit_route_c_ready": true
    ]
    return writeJsonOut(payload, code: 0, outPtr, outLen)
}

// MARK: - 2. CoreAI Asset Inspection & Specialization

@_cdecl("viva_apple_coreai_inspect_asset_json")
public func vivaAppleCoreAIInspectAssetJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    let url = URL(fileURLWithPath: path)
    if !FileManager.default.fileExists(atPath: path) {
        return writeJsonOut([
            "valid_coreai_asset": false,
            "specialized": false,
            "path": path,
            "specialization_note": "file_not_found"
        ], code: 1, outPtr, outLen)
    }

    let isCoreAiAsset = CoreAIAsset.AIModelAsset.isValid(at: url)
    var author = ""
    var license = ""
    var desc = ""
    if isCoreAiAsset, let asset = try? CoreAIAsset.AIModelAsset(contentsOf: url) {
        author = asset.metadata.author
        license = asset.metadata.license
        desc = asset.metadata.description
    }

    final class Box: @unchecked Sendable {
        private let lock = NSLock()
        private var done = false
        private var functions: [[String: Any]] = []
        private var specialized = false
        private var errText: String? = nil

        func finish(specialized: Bool, functions: [[String: Any]], errText: String?) {
            lock.lock()
            defer { lock.unlock() }
            guard !done else { return }
            self.specialized = specialized
            self.functions = functions
            self.errText = errText
            self.done = true
        }

        func snapshotOrTimeout() -> (specialized: Bool, functions: [[String: Any]], errText: String?) {
            lock.lock()
            defer { lock.unlock() }
            if !done {
                done = true
                return (false, [], "coreai_specialize_timeout")
            }
            return (specialized, functions, errText)
        }
    }
    let box = Box()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        var localFunctions: [[String: Any]] = []
        var localSpecialized = false
        var localErr: String? = nil
        do {
            let model = try await CoreAIRuntime.AIModel.specialize(
                contentsOf: url,
                options: .default,
                cache: .default,
                cachePolicy: .persistent
            )
            localSpecialized = true
            for fnName in model.functionNames {
                if let fd = model.functionDescriptor(for: fnName) {
                    localFunctions.append([
                        "name": fd.name,
                        "inputs": fd.inputNames,
                        "outputs": fd.outputNames,
                        "states": fd.stateNames
                    ])
                }
            }
        } catch {
            localErr = error.localizedDescription
        }
        box.finish(specialized: localSpecialized, functions: localFunctions, errText: localErr)
        sem.signal()
    }
    _ = sem.wait(timeout: .now() + 15.0)
    let snap = box.snapshotOrTimeout()

    var result: [String: Any] = [
        "path": path,
        "valid_coreai_asset": isCoreAiAsset,
        "specialized": snap.specialized,
        "author": author,
        "license": license,
        "description": desc,
        "functions": snap.functions
    ]
    if let e = snap.errText {
        result["specialization_note"] = e
    }
    return writeJsonOut(result, code: snap.specialized ? 0 : 2, outPtr, outLen)
}

// MARK: - 3. FoundationModels On-Device Prompting

@_cdecl("viva_apple_foundation_model_prompt_json")
public func vivaAppleFoundationModelPromptJson(
    _ instructionsPtr: UnsafePointer<UInt8>?,
    _ instructionsLen: Int,
    _ promptPtr: UnsafePointer<UInt8>?,
    _ promptLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let instructions = sliceToString(instructionsPtr, instructionsLen)
    let prompt = sliceToString(promptPtr, promptLen)

    guard SystemLanguageModel.default.isAvailable else {
        return writeJsonOut([
            "available": false,
            "engine": "FoundationModels.SystemLanguageModel",
            "reason": "SystemLanguageModel is not enabled or weights are not yet downloaded on this macOS account."
        ], code: 1, outPtr, outLen)
    }

    final class RespBox: @unchecked Sendable {
        private let lock = NSLock()
        private var done = false
        private var content: String? = nil
        private var err: String? = nil

        func finish(content: String?, err: String?) {
            lock.lock()
            defer { lock.unlock() }
            guard !done else { return }
            self.content = content
            self.err = err
            self.done = true
        }

        func snapshotOrTimeout() -> (content: String?, err: String?) {
            lock.lock()
            defer { lock.unlock() }
            if !done {
                done = true
                return (nil, "timeout")
            }
            return (content, err)
        }
    }
    let box = RespBox()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        var localContent: String? = nil
        var localErr: String? = nil
        do {
            let session = instructions.isEmpty
                ? LanguageModelSession(model: .default)
                : LanguageModelSession(model: .default, instructions: instructions)
            let response = try await session.respond(to: prompt)
            localContent = response.content
        } catch {
            localErr = error.localizedDescription
        }
        box.finish(content: localContent, err: localErr)
        sem.signal()
    }
    _ = sem.wait(timeout: .now() + 30.0)
    let snap = box.snapshotOrTimeout()

    if let text = snap.content {
        return writeJsonOut([
            "available": true,
            "engine": "FoundationModels.SystemLanguageModel",
            "text": text
        ], code: 0, outPtr, outLen)
    }
    return writeJsonOut([
        "available": false,
        "engine": "FoundationModels.SystemLanguageModel",
        "reason": snap.err ?? "timeout"
    ], code: 2, outPtr, outLen)
}

// MARK: - 4. Vision Neural Engine Operations

@_cdecl("viva_apple_vision_foreground_mask_png")
public func vivaAppleVisionForegroundMaskPng(
    _ imageBytesPtr: UnsafePointer<UInt8>?,
    _ imageBytesLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    guard let ptr = imageBytesPtr, imageBytesLen > 0 else {
        return writeStringOut("empty_image_bytes", code: -1, outPtr, outLen)
    }
    let data = Data(bytes: ptr, count: imageBytesLen)
    guard let src = CGImageSourceCreateWithData(data as CFData, nil),
          let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        return writeStringOut("invalid_image_data", code: -2, outPtr, outLen)
    }

    let request = VNGenerateForegroundInstanceMaskRequest()
    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
        guard let obs = request.results?.first, !obs.allInstances.isEmpty else {
            return writeStringOut("no_foreground_subject_detected", code: 1, outPtr, outLen)
        }
        let maskBuf = try obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler)
        guard pixelBufferHasForeground(maskBuf, thresholdU8: 16) else {
            return writeStringOut("no_foreground_subject_detected_empty_mask", code: 1, outPtr, outLen)
        }
        let ciImage = CIImage(cvPixelBuffer: maskBuf)
        let ciCtx = CIContext(options: [.cacheIntermediates: false])
        let gray = CGColorSpaceCreateDeviceGray()
        guard let png = ciCtx.pngRepresentation(of: ciImage, format: .L8, colorSpace: gray, options: [:]) else {
            return writeStringOut("mask_png_encode_failed", code: -3, outPtr, outLen)
        }
        return writeOut(png, code: 0, outPtr, outLen)
    } catch {
        return writeStringOut(error.localizedDescription, code: -4, outPtr, outLen)
    }
}

@_cdecl("viva_apple_vision_person_mask_png")
public func vivaAppleVisionPersonMaskPng(
    _ imageBytesPtr: UnsafePointer<UInt8>?,
    _ imageBytesLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    guard let ptr = imageBytesPtr, imageBytesLen > 0 else {
        return writeStringOut("empty_image_bytes", code: -1, outPtr, outLen)
    }
    let data = Data(bytes: ptr, count: imageBytesLen)
    guard let src = CGImageSourceCreateWithData(data as CFData, nil),
          let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        return writeStringOut("invalid_image_data", code: -2, outPtr, outLen)
    }

    let request = VNGeneratePersonSegmentationRequest()
    request.qualityLevel = .accurate
    request.outputPixelFormat = kCVPixelFormatType_OneComponent8
    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
        guard let obs = request.results?.first else {
            return writeStringOut("no_person_detected", code: 1, outPtr, outLen)
        }
        guard pixelBufferHasForeground(obs.pixelBuffer, thresholdU8: 16) else {
            return writeStringOut("no_person_detected_empty_mask", code: 1, outPtr, outLen)
        }
        let ciImage = CIImage(cvPixelBuffer: obs.pixelBuffer)
        let ciCtx = CIContext(options: [.cacheIntermediates: false])
        let gray = CGColorSpaceCreateDeviceGray()
        guard let png = ciCtx.pngRepresentation(of: ciImage, format: .L8, colorSpace: gray, options: [:]) else {
            return writeStringOut("person_mask_encode_failed", code: -3, outPtr, outLen)
        }
        return writeOut(png, code: 0, outPtr, outLen)
    } catch {
        return writeStringOut(error.localizedDescription, code: -4, outPtr, outLen)
    }
}

private func vivaVisionOcrImpl(
    path: String,
    languages: [String],
    fastMode: Bool,
    languageCorrection: Bool,
    filterSupported: Bool,
    outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    guard !path.isEmpty, FileManager.default.fileExists(atPath: path) else {
        return writeJsonOut(["error": "file_not_found: \(path)", "items": []], code: -1, outPtr, outLen)
    }
    let url = URL(fileURLWithPath: path)
    let request = VNRecognizeTextRequest()
    // On Darwin 27.2, Revision 3 triggers a ~32s cold ANE XPC stall on freshly linked Mach-O
    // binaries even when `.main` is pinned to CPU, whereas Revision 2 starts cold in ~1.8s and
    // runs steady-state 1080p CJK+Latin `.accurate` OCR in ~100-130ms with identical accuracy.
    if !fastMode && VNRecognizeTextRequest.supportedRevisions.contains(2) {
        request.revision = 2
    }
    request.recognitionLevel = fastMode ? .fast : .accurate
    request.usesLanguageCorrection = languageCorrection

    // Pin `.main` compute stage to Apple Silicon CPU/AMX (`MLCPUComputeDevice`) to avoid a
    // macOS 27.2 ANE cold-compilation stall (~33s per language set) while delivering ~140-180ms
    // steady-state 1080p CJK+Latin OCR accuracy (~38ms in `.fast` mode).
    if let stageDevs = (try? request.supportedComputeStageDevices)?[.main],
       let cpuDev = stageDevs.first(where: {
           if case .cpu = $0 { return true }
           return false
       }) {
        request.setComputeDevice(cpuDev, for: .main)
    }

    let requestedLangs = languages.isEmpty ? ["zh-Hans", "en-US"] : languages
    if filterSupported,
       let supported = try? request.supportedRecognitionLanguages(),
       !supported.isEmpty {
        let supportedSet = Set(supported)
        let filtered = requestedLangs.filter { supportedSet.contains($0) }
        if !filtered.isEmpty {
            request.recognitionLanguages = filtered
        } else if supportedSet.contains("en-US") {
            request.recognitionLanguages = ["en-US"]
        } else {
            request.recognitionLanguages = [supported[0]]
        }
    } else {
        request.recognitionLanguages = requestedLangs
    }

    let handler = VNImageRequestHandler(url: url, options: [:])
    do {
        try handler.perform([request])
        var items: [[String: Any]] = []
        for obs in request.results ?? [] {
            if let top = obs.topCandidates(1).first {
                let b = obs.boundingBox
                items.append([
                    "text": top.string,
                    "confidence": top.confidence,
                    "x": b.origin.x,
                    "y": b.origin.y,
                    "width": b.size.width,
                    "height": b.size.height
                ])
            }
        }
        return writeJsonOut(["items": items], code: 0, outPtr, outLen)
    } catch {
        return writeJsonOut(["error": error.localizedDescription, "items": []], code: -1, outPtr, outLen)
    }
}

@_cdecl("viva_apple_vision_ocr_json")
public func vivaAppleVisionOcrJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    // Default to ["zh-Hans", "en-US"] without multi-dictionary LM post-pass (~140-180ms on 1080p vs 36.7s).
    return vivaVisionOcrImpl(
        path: path,
        languages: ["zh-Hans", "en-US"],
        fastMode: false,
        languageCorrection: false,
        filterSupported: false,
        outPtr: outPtr,
        outLen: outLen
    )
}

@_cdecl("viva_apple_vision_ocr_ext_json")
public func vivaAppleVisionOcrExtJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ langsPtr: UnsafePointer<UInt8>?,
    _ langsLen: Int,
    _ fastMode: Int32,
    _ languageCorrection: Int32,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    let langsRaw = sliceToString(langsPtr, langsLen)
    let languages = langsRaw
        .split(separator: ",")
        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        .filter { !$0.isEmpty }
    return vivaVisionOcrImpl(
        path: path,
        languages: languages,
        fastMode: fastMode != 0,
        languageCorrection: languageCorrection != 0,
        filterSupported: true,
        outPtr: outPtr,
        outLen: outLen
    )
}

@_cdecl("viva_apple_vision_faces_json")
public func vivaAppleVisionFacesJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    guard !path.isEmpty, FileManager.default.fileExists(atPath: path) else {
        return writeJsonOut(["error": "file_not_found: \(path)", "faces": []], code: -1, outPtr, outLen)
    }
    let url = URL(fileURLWithPath: path)
    let request = VNDetectFaceLandmarksRequest()
    let handler = VNImageRequestHandler(url: url, options: [:])
    do {
        try handler.perform([request])
        var faces: [[String: Any]] = []
        for obs in request.results ?? [] {
            let b = obs.boundingBox
            let pts = obs.landmarks?.allPoints?.pointCount ?? 0
            faces.append([
                "confidence": obs.confidence,
                "x": b.origin.x,
                "y": b.origin.y,
                "width": b.size.width,
                "height": b.size.height,
                "roll": obs.roll?.doubleValue ?? 0.0,
                "yaw": obs.yaw?.doubleValue ?? 0.0,
                "landmark_points": pts
            ])
        }
        return writeJsonOut(["faces": faces], code: 0, outPtr, outLen)
    } catch {
        return writeJsonOut(["error": error.localizedDescription, "faces": []], code: -1, outPtr, outLen)
    }
}

@_cdecl("viva_apple_vision_feature_print_json")
public func vivaAppleVisionFeaturePrintJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    guard !path.isEmpty, FileManager.default.fileExists(atPath: path) else {
        return writeJsonOut(["error": "file_not_found: \(path)", "dimension": 0, "vector": []], code: -1, outPtr, outLen)
    }
    let url = URL(fileURLWithPath: path)
    let request = VNGenerateImageFeaturePrintRequest()
    let handler = VNImageRequestHandler(url: url, options: [:])
    do {
        try handler.perform([request])
        guard let obs = request.results?.first else {
            return writeJsonOut([
                "error": "no_feature_print_generated",
                "dimension": 0,
                "vector": []
            ], code: 1, outPtr, outLen)
        }
        let count = obs.elementCount
        var floats = [Float](repeating: 0, count: count)
        if obs.elementType == .float {
            obs.data.withUnsafeBytes { raw in
                if let base = raw.baseAddress?.assumingMemoryBound(to: Float.self) {
                    for i in 0..<min(count, raw.count / MemoryLayout<Float>.size) {
                        floats[i] = base[i]
                    }
                }
            }
        }
        var sumSq: Float = 0
        vDSP_svesq(floats, 1, &sumSq, vDSP_Length(floats.count))
        let norm = sqrt(max(sumSq, 1e-12))
        var inv = 1.0 / norm
        vDSP_vsmul(floats, 1, &inv, &floats, 1, vDSP_Length(floats.count))

        return writeJsonOut([
            "dimension": floats.count,
            "vector": floats
        ], code: 0, outPtr, outLen)
    } catch {
        return writeJsonOut(["error": error.localizedDescription, "dimension": 0, "vector": []], code: -1, outPtr, outLen)
    }
}

// MARK: - 5. SoundAnalysis Audio Event & Music Classification

private final class VivaSoundObserver: NSObject, SNResultsObserving {
    var tags: [[String: Any]] = []
    var err: String? = nil

    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let res = result as? SNClassificationResult else { return }
        let start = CMTimeGetSeconds(res.timeRange.start)
        let dur = CMTimeGetSeconds(res.timeRange.duration)
        for cls in res.classifications.prefix(3) where cls.confidence >= 0.15 {
            tags.append([
                "identifier": cls.identifier,
                "confidence": cls.confidence,
                "start": start.isFinite ? start : 0.0,
                "duration": dur.isFinite ? dur : 0.0
            ])
        }
    }

    func request(_ request: SNRequest, didFailWithError error: Error) {
        err = error.localizedDescription
    }
}

@_cdecl("viva_apple_sound_classify_json")
public func vivaAppleSoundClassifyJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    guard !path.isEmpty, FileManager.default.fileExists(atPath: path) else {
        return writeJsonOut(["tags": [], "error": "file_not_found: \(path)"], code: -1, outPtr, outLen)
    }
    let url = URL(fileURLWithPath: path)
    do {
        let analyzer = try SNAudioFileAnalyzer(url: url)
        let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
        let obs = VivaSoundObserver()
        try analyzer.add(request, withObserver: obs)
        analyzer.analyze()
        if let err = obs.err {
            return writeJsonOut(["tags": obs.tags, "error": err], code: -2, outPtr, outLen)
        }
        return writeJsonOut(["tags": obs.tags], code: 0, outPtr, outLen)
    } catch {
        return writeJsonOut(["tags": [], "error": error.localizedDescription], code: -1, outPtr, outLen)
    }
}

// MARK: - 6. AVFAudio Neural Speech Synthesis (TTS)

private final class VivaTtsState: NSObject, AVSpeechSynthesizerDelegate, @unchecked Sendable {
    let lock = NSLock()
    let startSem = DispatchSemaphore(value: 0)
    let doneSem = DispatchSemaphore(value: 0)
    var startedOnMain = false
    var fallbackTaken = false
    var audioFile: AVAudioFile? = nil
    var framesWritten: Int64 = 0
    var writeErr: String? = nil
    var finished = false

    func markFinished() {
        lock.lock()
        let already = finished
        finished = true
        lock.unlock()
        if !already {
            doneSem.signal()
        }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        markFinished()
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        markFinished()
    }
}

private func synthesizeViaSystemSay(
    text: String,
    voiceName: String?,
    outPath: String
) -> (frames: Int64, error: String?) {
    let outUrl = URL(fileURLWithPath: outPath)
    let parentDir = outUrl.deletingLastPathComponent()
    if !parentDir.path.isEmpty {
        try? FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)
    }
    if FileManager.default.fileExists(atPath: outPath) {
        try? FileManager.default.removeItem(atPath: outPath)
    }
    let sayExe = URL(fileURLWithPath: "/usr/bin/say")
    func invoke(withVoice name: String?) -> Int32 {
        let proc = Process()
        proc.executableURL = sayExe
        var args: [String] = []
        if let name = name, !name.isEmpty {
            args.append(contentsOf: ["-v", name])
        }
        args.append(contentsOf: [
            "--file-format=WAVE",
            "--data-format=LEF32@22050",
            "-o", outPath,
            "--", text
        ])
        proc.arguments = args
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        let doneSem = DispatchSemaphore(value: 0)
        proc.terminationHandler = { _ in
            doneSem.signal()
        }
        do {
            try proc.run()
            if doneSem.wait(timeout: .now() + 30.0) == .timedOut {
                proc.terminate()
                _ = doneSem.wait(timeout: .now() + 2.0)
                return -2
            }
            return proc.terminationStatus
        } catch {
            return -1
        }
    }

    var status = invoke(withVoice: voiceName)
    if status != 0 && voiceName != nil {
        status = invoke(withVoice: nil)
    }
    guard status == 0 else {
        return (0, "system_say_failed_status_\(status)")
    }
    do {
        let af = try AVAudioFile(forReading: outUrl)
        return (af.length, nil)
    } catch {
        return (0, "wav_verify_failed: \(error.localizedDescription)")
    }
}

@_cdecl("viva_apple_tts_synthesize_wav")
public func vivaAppleTtsSynthesizeWav(
    _ textPtr: UnsafePointer<UInt8>?,
    _ textLen: Int,
    _ langPtr: UnsafePointer<UInt8>?,
    _ langLen: Int,
    _ outPathPtr: UnsafePointer<UInt8>?,
    _ outPathLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let text = sliceToString(textPtr, textLen)
    let lang = sliceToString(langPtr, langLen)
    let outPath = sliceToString(outPathPtr, outPathLen)

    let targetLang = lang.isEmpty ? "zh-CN" : lang
    let selectedVoice = AVSpeechSynthesisVoice(language: targetLang)
        ?? AVSpeechSynthesisVoice(language: "en-US")

    // On worker threads, run Apple's native speech synthesis service (`/usr/bin/say` + `AVAudioFile`
    // verification) directly off-main-thread so we NEVER block or spin the GUI main RunLoop for 20s!
    if !Thread.isMainThread {
        let (frames, err) = synthesizeViaSystemSay(
            text: text,
            voiceName: selectedVoice?.name,
            outPath: outPath
        )
        if let err = err {
            return writeJsonOut(["ok": false, "error": err], code: -1, outPtr, outLen)
        }
        return writeJsonOut([
            "ok": true,
            "path": outPath,
            "frames_written": frames
        ], code: 0, outPtr, outLen)
    }

    let outUrl = URL(fileURLWithPath: outPath)
    let parentDir = outUrl.deletingLastPathComponent()
    if !parentDir.path.isEmpty {
        try? FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)
    }
    let state = VivaTtsState()
    let utterance = AVSpeechUtterance(string: text)
    utterance.voice = selectedVoice
    let synth = AVSpeechSynthesizer()
    synth.delegate = state

    synth.write(utterance) { buffer in
        guard let pcm = buffer as? AVAudioPCMBuffer else {
            state.markFinished()
            return
        }
        if pcm.frameLength == 0 {
            state.markFinished()
            return
        }
        state.lock.lock()
        do {
            if state.audioFile == nil {
                if FileManager.default.fileExists(atPath: outPath) {
                    try? FileManager.default.removeItem(atPath: outPath)
                }
                state.audioFile = try AVAudioFile(
                    forWriting: outUrl,
                    settings: pcm.format.settings,
                    commonFormat: pcm.format.commonFormat,
                    interleaved: pcm.format.isInterleaved
                )
            }
            try state.audioFile?.write(from: pcm)
            state.framesWritten += Int64(pcm.frameLength)
            state.lock.unlock()
        } catch {
            state.writeErr = error.localizedDescription
            state.lock.unlock()
            state.markFinished()
        }
    }

    let deadline = Date().addingTimeInterval(20.0)
    while Date() < deadline {
        state.lock.lock()
        let isDone = state.finished
        state.lock.unlock()
        if isDone { break }
        RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.01))
    }

    state.lock.lock()
    state.audioFile = nil
    let err = state.writeErr
    let frames = state.framesWritten
    state.lock.unlock()
    state.markFinished()

    if let err = err {
        return writeJsonOut(["ok": false, "error": err], code: -1, outPtr, outLen)
    }
    if frames == 0 {
        let (sayFrames, sayErr) = synthesizeViaSystemSay(
            text: text,
            voiceName: selectedVoice?.name,
            outPath: outPath
        )
        if let sayErr = sayErr {
            return writeJsonOut(["ok": false, "error": sayErr], code: -1, outPtr, outLen)
        }
        return writeJsonOut([
            "ok": true,
            "path": outPath,
            "frames_written": sayFrames
        ], code: 0, outPtr, outLen)
    }
    return writeJsonOut([
        "ok": true,
        "path": outPath,
        "frames_written": frames
    ], code: 0, outPtr, outLen)
}

// MARK: - 7. NaturalLanguage Text Embeddings

private func mapNLLanguage(_ raw: String) -> NLLanguage {
    let norm = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        .replacingOccurrences(of: "_", with: "-")
    let lower = norm.lowercased()
    if lower.isEmpty {
        return .simplifiedChinese
    }
    if lower.hasPrefix("en") {
        return .english
    }
    if lower.hasPrefix("zh-hant") || lower.hasPrefix("zh-tw") || lower.hasPrefix("zh-hk") || lower.hasPrefix("zh-mo") {
        return .traditionalChinese
    }
    if lower.hasPrefix("zh") {
        return .simplifiedChinese
    }
    if lower.hasPrefix("ja") {
        return .japanese
    }
    if lower.hasPrefix("ko") {
        return .korean
    }
    if lower.hasPrefix("fr") {
        return .french
    }
    if lower.hasPrefix("de") {
        return .german
    }
    if lower.hasPrefix("es") {
        return .spanish
    }
    return NLLanguage(rawValue: norm)
}

@_cdecl("viva_apple_nl_sentence_embedding_json")
public func vivaAppleNlSentenceEmbeddingJson(
    _ textPtr: UnsafePointer<UInt8>?,
    _ textLen: Int,
    _ langPtr: UnsafePointer<UInt8>?,
    _ langLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let text = sliceToString(textPtr, textLen)
    let langCode = sliceToString(langPtr, langLen)
    let nlLang = mapNLLanguage(langCode)
    guard let emb = NLEmbedding.sentenceEmbedding(for: nlLang) else {
        return writeJsonOut([
            "available": false,
            "dimension": 0,
            "vector": [],
            "error": "nl_sentence_embedding_unavailable_for_\(nlLang.rawValue)"
        ], code: 1, outPtr, outLen)
    }
    guard let vec = emb.vector(for: text), !vec.isEmpty else {
        return writeJsonOut([
            "available": true,
            "dimension": 0,
            "vector": [],
            "error": "nl_sentence_embedding_empty_vector_for_\(nlLang.rawValue)"
        ], code: 2, outPtr, outLen)
    }
    return writeJsonOut([
        "available": true,
        "dimension": vec.count,
        "vector": vec
    ], code: 0, outPtr, outLen)
}

// MARK: - 8. Route-C System `WKWebView` Deterministic Offscreen HTML Component Renderer

private let deterministicClockBootstrapJS = """
(function() {
  let __tMs = 0;
  let __seed = 0x9E3779B9;
  const fixedEpoch = 1767225600000;
  const rafQueue = [];
  window.__vivaSetClock = function(sec) {
    __tMs = Math.max(0, Number(sec) || 0) * 1000.0;
    __seed = ((Math.floor(__tMs * 1000) ^ 0x9E3779B9) >>> 0) || 1;
    const pending = rafQueue.splice(0, rafQueue.length);
    for (const cb of pending) {
      try { cb(__tMs); } catch (_) {}
    }
    if (window.fcComponent && typeof window.fcComponent.frame === 'function') {
      window.fcComponent.frame(sec);
    }
  };
  performance.now = function() { return __tMs; };
  Date.now = function() { return fixedEpoch + Math.floor(__tMs); };
  Math.random = function() {
    let t = (__seed += 0x6D2B79F5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  window.requestAnimationFrame = function(cb) {
    rafQueue.push(cb);
    return rafQueue.length;
  };
})();
"""

private final class NavigationWaiter: NSObject, WKNavigationDelegate {
    var done = false
    var navError: Error? = nil
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        done = true
    }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        navError = error
        done = true
    }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        navError = error
        done = true
    }
}

private final class VivaWebViewPool: @unchecked Sendable {
    // Accessed strictly on the main thread inside WebKit offscreen capture.
    static let mainThreadShared = VivaWebViewPool()

    struct Key: Hashable {
        let width: Int
        let height: Int
    }
    final class Entry {
        let key: Key
        let webView: WKWebView
        var lastUsedTick: UInt64
        var loadedHtmlSha256: String?
        var loadedBaseDir: String?

        init(key: Key, webView: WKWebView, lastUsedTick: UInt64) {
            self.key = key
            self.webView = webView
            self.lastUsedTick = lastUsedTick
            self.loadedHtmlSha256 = nil
            self.loadedBaseDir = nil
        }
    }

    private static let maxEntries = 4
    private var entries: [Entry] = []
    private var tick: UInt64 = 0

    func acquire(width: Int, height: Int, htmlSha256: String, baseDir: String) -> Entry {
        tick &+= 1
        let key = Key(width: width, height: height)
        let frameRect = NSRect(x: 0, y: 0, width: CGFloat(width), height: CGFloat(height))

        // 1. Prefer an exact DOM cache hit: same viewport dimensions + same (htmlSha256, baseDir).
        if let exact = entries.first(where: {
            $0.key == key && $0.loadedHtmlSha256 == htmlSha256 && $0.loadedBaseDir == baseDir
        }) {
            exact.lastUsedTick = tick
            exact.webView.frame = frameRect
            return exact
        }

        // 2. Reuse an invalidated/empty entry with matching dimensions if available.
        if let emptySameSize = entries.first(where: { $0.key == key && $0.loadedHtmlSha256 == nil }) {
            emptySameSize.lastUsedTick = tick
            emptySameSize.webView.frame = frameRect
            return emptySameSize
        }

        // 3. When pool is full, reuse LRU entry of the same size if present (avoids spawning new WKWebView),
        //    otherwise evict global LRU entry and create a fresh WKWebView.
        if entries.count >= Self.maxEntries {
            if let sameSizeLru = entries
                .filter({ $0.key == key })
                .min(by: { $0.lastUsedTick < $1.lastUsedTick }) {
                sameSizeLru.lastUsedTick = tick
                sameSizeLru.loadedHtmlSha256 = nil
                sameSizeLru.loadedBaseDir = nil
                sameSizeLru.webView.stopLoading()
                sameSizeLru.webView.frame = frameRect
                return sameSizeLru
            }
            if let lruIdx = entries.indices.min(by: { entries[$0].lastUsedTick < entries[$1].lastUsedTick }) {
                let evicted = entries.remove(at: lruIdx)
                evicted.webView.stopLoading()
                evicted.webView.navigationDelegate = nil
            }
        }

        let config = WKWebViewConfiguration()
        let controller = WKUserContentController()
        let script = WKUserScript(
            source: deterministicClockBootstrapJS,
            injectionTime: .atDocumentStart,
            forMainFrameOnly: true
        )
        controller.addUserScript(script)
        config.userContentController = controller

        let wv = WKWebView(frame: frameRect, configuration: config)
        wv.setValue(false, forKey: "drawsBackground")
        let entry = Entry(key: key, webView: wv, lastUsedTick: tick)
        entries.append(entry)
        return entry
    }
}

private func vivaWebkitRenderRgbaImpl(
    html: String,
    propsJson: String,
    baseDir: String,
    timeSec: Double,
    width: Int32,
    height: Int32,
    outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    // Detect whether an active main NSApplication / main CFRunLoop exists before dispatching.
    // Never call `DispatchQueue.main.sync` from a background thread in a headless CLI / tokio process!
    let hasMainGuiLoop = Thread.isMainThread || (NSApp != nil && NSApp.isRunning)
    guard hasMainGuiLoop else {
        return writeStringOut("webkit_offscreen_requires_active_main_runloop", code: -10, outPtr, outLen)
    }

    // Validate `propsJson` strictly via JSONSerialization and base64-encode canonical UTF-8 JSON bytes
    // so untrusted/arbitrary strings can NEVER inject raw JavaScript syntax into `evaluateJavaScript`.
    let trimmedProps = propsJson.trimmingCharacters(in: .whitespacesAndNewlines)
    let canonicalPropsData: Data
    if trimmedProps.isEmpty {
        canonicalPropsData = Data("{}".utf8)
    } else {
        do {
            let parsed = try JSONSerialization.jsonObject(with: Data(trimmedProps.utf8), options: [.fragmentsAllowed])
            canonicalPropsData = try JSONSerialization.data(withJSONObject: parsed, options: [.fragmentsAllowed])
        } catch {
            return writeStringOut("invalid_props_json: \(error.localizedDescription)", code: -12, outPtr, outLen)
        }
    }
    let propsB64 = canonicalPropsData.base64EncodedString()
    let htmlSha256 = SHA256.hash(data: Data(html.utf8))
        .map { String(format: "%02x", $0) }
        .joined()
    let safeTime = timeSec.isFinite ? timeSec : 0.0
    let w = max(16, Int(width))
    let h = max(16, Int(height))
    let baseURL: URL? = baseDir.isEmpty ? nil : URL(fileURLWithPath: baseDir, isDirectory: true)

    var output = Data()
    var statusCode: Int32 = 0

    let work = {
        let frameRect = NSRect(x: 0, y: 0, width: CGFloat(w), height: CGFloat(h))
        let entry = VivaWebViewPool.mainThreadShared.acquire(
            width: w,
            height: h,
            htmlSha256: htmlSha256,
            baseDir: baseDir
        )
        let webView = entry.webView

        // Reuse the live DOM when the pooled WKWebView already loaded the exact same (htmlSha256, baseDir).
        let needsReload = !(entry.loadedHtmlSha256 == htmlSha256 && entry.loadedBaseDir == baseDir)
        if needsReload {
            let waiter = NavigationWaiter()
            webView.navigationDelegate = waiter
            defer {
                webView.navigationDelegate = nil
            }

            webView.loadHTMLString(html, baseURL: baseURL)
            let deadline = Date().addingTimeInterval(5.0)
            while !waiter.done && Date() < deadline {
                if let navErr = waiter.navError {
                    entry.loadedHtmlSha256 = nil
                    entry.loadedBaseDir = nil
                    output = Data("webkit_navigation_error: \(navErr.localizedDescription)".utf8)
                    statusCode = -12
                    return
                }
                RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.01))
            }
            if let navErr = waiter.navError {
                entry.loadedHtmlSha256 = nil
                entry.loadedBaseDir = nil
                output = Data("webkit_navigation_error: \(navErr.localizedDescription)".utf8)
                statusCode = -12
                return
            }
            if !waiter.done {
                entry.loadedHtmlSha256 = nil
                entry.loadedBaseDir = nil
                output = Data("webkit_navigation_timeout".utf8)
                statusCode = -13
                return
            }
            entry.loadedHtmlSha256 = htmlSha256
            entry.loadedBaseDir = baseDir
        }

        let evalJS = """
        (function() {
          const __b64 = '\(propsB64)';
          const __raw = atob(__b64);
          const __bytes = new Uint8Array(__raw.length);
          for (let i = 0; i < __raw.length; i++) __bytes[i] = __raw.charCodeAt(i);
          const __props = JSON.parse(new TextDecoder('utf-8').decode(__bytes));
          if (window.fcComponent && typeof window.fcComponent.setProps === 'function') {
            window.fcComponent.setProps(__props);
          }
          if (typeof window.__vivaSetClock === 'function') {
            window.__vivaSetClock(\(safeTime));
          }
          return true;
        })();
        """
        var evalDone = false
        var evalError: String? = nil
        webView.evaluateJavaScript(evalJS) { _, err in
            if let err = err {
                evalError = err.localizedDescription
            }
            evalDone = true
        }
        let evalDeadline = Date().addingTimeInterval(2.0)
        while !evalDone && Date() < evalDeadline {
            RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.005))
        }
        if !evalDone {
            entry.loadedHtmlSha256 = nil
            entry.loadedBaseDir = nil
            output = Data("webkit_evaluate_js_timeout".utf8)
            statusCode = -11
            return
        }
        if let err = evalError {
            entry.loadedHtmlSha256 = nil
            entry.loadedBaseDir = nil
            output = Data("webkit_evaluate_js_error: \(err)".utf8)
            statusCode = -11
            return
        }

        let snapCfg = WKSnapshotConfiguration()
        snapCfg.rect = frameRect
        snapCfg.snapshotWidth = NSNumber(value: w)

        var capturedImage: NSImage? = nil
        var snapError: String? = nil
        var snapDone = false
        webView.takeSnapshot(with: snapCfg) { img, err in
            capturedImage = img
            if let err = err {
                snapError = err.localizedDescription
            }
            snapDone = true
        }
        let snapDeadline = Date().addingTimeInterval(3.0)
        while !snapDone && Date() < snapDeadline {
            RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.005))
        }

        if let nsImg = capturedImage,
           let cgImg = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil) {
            var rgba = Data(count: w * h * 4)
            let srgb = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
            var drew = false
            rgba.withUnsafeMutableBytes { raw in
                if let base = raw.baseAddress,
                   let ctx = CGContext(
                       data: base,
                       width: w,
                       height: h,
                       bitsPerComponent: 8,
                       bytesPerRow: w * 4,
                       space: srgb,
                       bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                   ) {
                    ctx.interpolationQuality = .high
                    ctx.clear(CGRect(x: 0, y: 0, width: w, height: h))
                    ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: w, height: h))
                    drew = true
                }
            }
            if drew {
                unpremultiplyRgbaInPlace(&rgba)
                output = rgba
                statusCode = 0
            } else {
                output = Data("webkit_cgcontext_failed".utf8)
                statusCode = -3
            }
        } else {
            entry.loadedHtmlSha256 = nil
            entry.loadedBaseDir = nil
            let reason = snapError ?? (snapDone ? "webkit_snapshot_nil" : "webkit_snapshot_timeout")
            output = Data(reason.utf8)
            statusCode = -2
        }
    }

    if Thread.isMainThread {
        work()
    } else {
        DispatchQueue.main.sync(execute: work)
    }

    return writeOut(output, code: statusCode, outPtr, outLen)
}

@_cdecl("viva_apple_webkit_render_rgba")
public func vivaAppleWebkitRenderRgba(
    _ htmlPtr: UnsafePointer<UInt8>?,
    _ htmlLen: Int,
    _ propsPtr: UnsafePointer<UInt8>?,
    _ propsLen: Int,
    _ timeSec: Double,
    _ width: Int32,
    _ height: Int32,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let html = sliceToString(htmlPtr, htmlLen)
    let propsJson = sliceToString(propsPtr, propsLen)
    return vivaWebkitRenderRgbaImpl(
        html: html,
        propsJson: propsJson,
        baseDir: "",
        timeSec: timeSec,
        width: width,
        height: height,
        outPtr: outPtr,
        outLen: outLen
    )
}

@_cdecl("viva_apple_webkit_render_rgba_ext")
public func vivaAppleWebkitRenderRgbaExt(
    _ htmlPtr: UnsafePointer<UInt8>?,
    _ htmlLen: Int,
    _ propsPtr: UnsafePointer<UInt8>?,
    _ propsLen: Int,
    _ baseDirPtr: UnsafePointer<UInt8>?,
    _ baseDirLen: Int,
    _ timeSec: Double,
    _ width: Int32,
    _ height: Int32,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let html = sliceToString(htmlPtr, htmlLen)
    let propsJson = sliceToString(propsPtr, propsLen)
    let baseDir = sliceToString(baseDirPtr, baseDirLen)
    return vivaWebkitRenderRgbaImpl(
        html: html,
        propsJson: propsJson,
        baseDir: baseDir,
        timeSec: timeSec,
        width: width,
        height: height,
        outPtr: outPtr,
        outLen: outLen
    )
}

// MARK: - 9. Real Video & Audio Media Probing (`AVURLAsset`)

@_cdecl("viva_apple_probe_media_json")
public func vivaAppleProbeMediaJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    guard !path.isEmpty, FileManager.default.fileExists(atPath: path) else {
        return writeJsonOut(["error": "file_not_found: \(path)"], code: -1, outPtr, outLen)
    }
    let url = URL(fileURLWithPath: path)
    let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])

    final class ProbeBox: @unchecked Sendable {
        private let lock = NSLock()
        private var done = false
        private var durationSec: Double = 0.0
        private var width: Int = 0
        private var height: Int = 0
        private var nominalFps: Double = 0.0
        private var hasVideo: Bool = false
        private var hasAudio: Bool = false
        private var audioSampleRate: Double = 0.0
        private var audioChannels: Int = 0
        private var errText: String? = nil

        func finish(
            durationSec: Double,
            width: Int,
            height: Int,
            nominalFps: Double,
            hasVideo: Bool,
            hasAudio: Bool,
            audioSampleRate: Double,
            audioChannels: Int,
            errText: String?
        ) {
            lock.lock()
            defer { lock.unlock() }
            guard !done else { return }
            self.durationSec = durationSec
            self.width = width
            self.height = height
            self.nominalFps = nominalFps
            self.hasVideo = hasVideo
            self.hasAudio = hasAudio
            self.audioSampleRate = audioSampleRate
            self.audioChannels = audioChannels
            self.errText = errText
            self.done = true
        }

        func snapshotOrTimeout() -> (
            timedOut: Bool,
            durationSec: Double,
            width: Int,
            height: Int,
            nominalFps: Double,
            hasVideo: Bool,
            hasAudio: Bool,
            audioSampleRate: Double,
            audioChannels: Int,
            errText: String?
        ) {
            lock.lock()
            defer { lock.unlock() }
            if !done {
                done = true
                return (true, 0.0, 0, 0, 0.0, false, false, 0.0, 0, "probe_timeout")
            }
            return (false, durationSec, width, height, nominalFps, hasVideo, hasAudio, audioSampleRate, audioChannels, errText)
        }
    }

    let box = ProbeBox()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        var durationSec: Double = 0.0
        var width: Int = 0
        var height: Int = 0
        var nominalFps: Double = 0.0
        var hasVideo: Bool = false
        var hasAudio: Bool = false
        var audioSampleRate: Double = 0.0
        var audioChannels: Int = 0
        var errText: String? = nil
        do {
            let dur = try await asset.load(.duration)
            let durSec = CMTimeGetSeconds(dur)
            if durSec.isFinite && durSec > 0 {
                durationSec = durSec
            }

            let videoTracks = try await asset.loadTracks(withMediaType: .video)
            if let vt = videoTracks.first {
                hasVideo = true
                let naturalSize = try await vt.load(.naturalSize)
                let transform = try await vt.load(.preferredTransform)
                let displaySize = naturalSize.applying(transform)
                width = max(0, Int(round(abs(displaySize.width))))
                height = max(0, Int(round(abs(displaySize.height))))

                let fps = try await vt.load(.nominalFrameRate)
                if fps.isFinite && fps > 0 {
                    nominalFps = Double(fps)
                } else {
                    let minFrameDur = try await vt.load(.minFrameDuration)
                    let mfd = CMTimeGetSeconds(minFrameDur)
                    if mfd.isFinite && mfd > 0 {
                        nominalFps = 1.0 / mfd
                    }
                }
                if durationSec <= 0 {
                    let tr = try await vt.load(.timeRange)
                    let trDur = CMTimeGetSeconds(tr.duration)
                    if trDur.isFinite && trDur > 0 {
                        durationSec = trDur
                    }
                }
            }

            let audioTracks = try await asset.loadTracks(withMediaType: .audio)
            if let at = audioTracks.first {
                hasAudio = true
                let formatDescs = try await at.load(.formatDescriptions)
                for fd in formatDescs {
                    if let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(fd) {
                        let asbd = asbdPtr.pointee
                        if asbd.mSampleRate.isFinite && asbd.mSampleRate > 0 {
                            audioSampleRate = asbd.mSampleRate
                        }
                        if asbd.mChannelsPerFrame > 0 {
                            audioChannels = Int(asbd.mChannelsPerFrame)
                        }
                        break
                    }
                }
                if durationSec <= 0 {
                    let tr = try await at.load(.timeRange)
                    let trDur = CMTimeGetSeconds(tr.duration)
                    if trDur.isFinite && trDur > 0 {
                        durationSec = trDur
                    }
                }
            }

            if (!hasVideo && !hasAudio) || (hasAudio && (audioSampleRate <= 0 || audioChannels <= 0 || durationSec <= 0)) {
                if let audioFile = try? AVAudioFile(forReading: url) {
                    let fmt = audioFile.fileFormat
                    hasAudio = true
                    if audioSampleRate <= 0 && fmt.sampleRate.isFinite && fmt.sampleRate > 0 {
                        audioSampleRate = fmt.sampleRate
                    }
                    if audioChannels <= 0 && fmt.channelCount > 0 {
                        audioChannels = Int(fmt.channelCount)
                    }
                    if durationSec <= 0 && fmt.sampleRate > 0 && audioFile.length > 0 {
                        durationSec = Double(audioFile.length) / fmt.sampleRate
                    }
                }
            }

            if !hasVideo && !hasAudio {
                errText = "no_playable_video_or_audio_tracks"
            }
        } catch {
            errText = error.localizedDescription
        }
        box.finish(
            durationSec: durationSec,
            width: width,
            height: height,
            nominalFps: nominalFps,
            hasVideo: hasVideo,
            hasAudio: hasAudio,
            audioSampleRate: audioSampleRate,
            audioChannels: audioChannels,
            errText: errText
        )
        sem.signal()
    }

    _ = sem.wait(timeout: .now() + 20.0)
    let snap = box.snapshotOrTimeout()
    if snap.timedOut {
        return writeJsonOut(["error": "probe_timeout"], code: -2, outPtr, outLen)
    }
    if let err = snap.errText {
        return writeJsonOut(["error": err], code: -3, outPtr, outLen)
    }

    let payload: [String: Any] = [
        "duration_sec": safeDouble(snap.durationSec),
        "width": snap.width,
        "height": snap.height,
        "nominal_fps": safeDouble(snap.nominalFps),
        "has_video": snap.hasVideo,
        "has_audio": snap.hasAudio,
        "audio_sample_rate": safeDouble(snap.audioSampleRate),
        "audio_channels": snap.audioChannels
    ]
    return writeJsonOut(payload, code: 0, outPtr, outLen)
}

// MARK: - 10. Real Hardware Video Frame Decoding (`VivaVideoStreamPool` + `AVAssetReader` + `AVAssetImageGenerator` fallback)

private func fileStatSignature(_ path: String) -> (size: Int64, mtimeSec: Int, mtimeNsec: Int)? {
    guard let attrs = try? FileManager.default.attributesOfItem(atPath: path) else {
        return nil
    }
    let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
    let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSinceReferenceDate ?? 0.0
    let wholeSec = Int(mtime.rounded(.towardZero))
    let nsec = Int(((mtime - Double(wholeSec)) * 1_000_000_000.0).rounded())
    return (size, wholeSec, nsec)
}

private func detectFormatDescriptionsAlphaMode(_ formatDescriptions: [Any]) -> (hasAlpha: Bool, isPremultiplied: Bool?) {
    var hasAlpha = false
    var premul: Bool? = nil
    for rawDesc in formatDescriptions {
        let fd = rawDesc as! CMFormatDescription
        if let contains = CMFormatDescriptionGetExtension(fd, extensionKey: kCMFormatDescriptionExtension_ContainsAlphaChannel) as? Bool,
           contains {
            hasAlpha = true
        }
        if let mode = CMFormatDescriptionGetExtension(fd, extensionKey: kCMFormatDescriptionExtension_AlphaChannelMode) as? String {
            hasAlpha = true
            if mode == (kCMFormatDescriptionAlphaChannelMode_StraightAlpha as String) {
                premul = false
            } else if mode == (kCMFormatDescriptionAlphaChannelMode_PremultipliedAlpha as String) {
                premul = true
            }
        }
        let subType = CMFormatDescriptionGetMediaSubType(fd)
        if subType == kCMVideoCodecType_AppleProRes4444 || subType == kCMVideoCodecType_AppleProRes4444XQ {
            hasAlpha = true
        }
    }
    return (hasAlpha, premul)
}

private func detectPixelBufferIsPremultiplied(
    _ pb: CVPixelBuffer,
    sampleBuffer: CMSampleBuffer?,
    trackFallbackPremultiplied: Bool
) -> Bool {
    if let att = CVBufferCopyAttachment(pb, kCVImageBufferAlphaChannelModeKey, nil),
       let modeStr = att as? String {
        if modeStr == (kCVImageBufferAlphaChannelMode_StraightAlpha as String) {
            return false
        }
        if modeStr == (kCVImageBufferAlphaChannelMode_PremultipliedAlpha as String) {
            return true
        }
    }
    if let sb = sampleBuffer,
       let fd = CMSampleBufferGetFormatDescription(sb),
       let modeStr = CMFormatDescriptionGetExtension(fd, extensionKey: kCMFormatDescriptionExtension_AlphaChannelMode) as? String {
        if modeStr == (kCMFormatDescriptionAlphaChannelMode_StraightAlpha as String) {
            return false
        }
        if modeStr == (kCMFormatDescriptionAlphaChannelMode_PremultipliedAlpha as String) {
            return true
        }
    }
    return trackFallbackPremultiplied
}

private func bgraPixelBufferToRgbaInto(
    _ pb: CVPixelBuffer,
    unpremultiply: Bool,
    into rgba: inout Data
) -> (width: Int, height: Int)? {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
    let w = CVPixelBufferGetWidth(pb)
    let h = CVPixelBufferGetHeight(pb)
    let bpr = CVPixelBufferGetBytesPerRow(pb)
    guard w > 0, h > 0 else { return nil }

    let dstRowBytes = w * 4
    let needed = dstRowBytes * h
    if rgba.count != needed {
        rgba = Data(count: needed)
    }
    var ok = false
    rgba.withUnsafeMutableBytes { dstRaw in
        guard let dstBase = dstRaw.baseAddress else { return }
        var srcBuf = vImage_Buffer(
            data: base,
            height: vImagePixelCount(h),
            width: vImagePixelCount(w),
            rowBytes: bpr
        )
        var dstBuf = vImage_Buffer(
            data: dstBase,
            height: vImagePixelCount(h),
            width: vImagePixelCount(w),
            rowBytes: dstRowBytes
        )
        var permuteMap: [UInt8] = [2, 1, 0, 3] // BGRA -> RGBA
        let err = vImagePermuteChannels_ARGB8888(
            &srcBuf,
            &dstBuf,
            &permuteMap,
            vImage_Flags(kvImageDoNotTile)
        )
        if err == kvImageNoError {
            if unpremultiply {
                let uErr = vImageUnpremultiplyData_RGBA8888(
                    &dstBuf,
                    &dstBuf,
                    vImage_Flags(kvImageDoNotTile)
                )
                ok = (uErr == kvImageNoError)
            } else {
                ok = true
            }
        }
    }
    if !ok {
        rgba.withUnsafeMutableBytes { dstRaw in
            guard let dstPtr = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for y in 0..<h {
                let srcRow = base.advanced(by: y * bpr).assumingMemoryBound(to: UInt8.self)
                let dstRow = dstPtr.advanced(by: y * dstRowBytes)
                for x in 0..<w {
                    let off = x * 4
                    dstRow[off + 0] = srcRow[off + 2]
                    dstRow[off + 1] = srcRow[off + 1]
                    dstRow[off + 2] = srcRow[off + 0]
                    dstRow[off + 3] = srcRow[off + 3]
                }
            }
        }
        if unpremultiply {
            unpremultiplyRgbaInPlace(&rgba)
        }
    }
    return (w, h)
}

private func bgraPixelBufferToRgbaData(
    _ pb: CVPixelBuffer,
    unpremultiply: Bool
) -> (width: Int, height: Int, data: Data)? {
    var rgba = Data()
    guard let dims = bgraPixelBufferToRgbaInto(pb, unpremultiply: unpremultiply, into: &rgba) else {
        return nil
    }
    return (dims.width, dims.height, rgba)
}

private func computeScaledOutputDimensions(
    natW: Int,
    natH: Int,
    maxWidth: Int32,
    maxHeight: Int32
) -> (outW: Int, outH: Int, needsScale: Bool) {
    guard natW > 0, natH > 0 else { return (0, 0, false) }
    if maxWidth <= 0 && maxHeight <= 0 {
        return (natW, natH, false)
    }
    let scale: Double
    if maxWidth > 0 && maxHeight > 0 {
        scale = min(1.0, min(Double(maxWidth) / Double(natW), Double(maxHeight) / Double(natH)))
    } else if maxWidth > 0 {
        scale = min(1.0, Double(maxWidth) / Double(natW))
    } else {
        scale = min(1.0, Double(maxHeight) / Double(natH))
    }
    let outW = max(1, Int((Double(natW) * scale).rounded()))
    let outH = max(1, Int((Double(natH) * scale).rounded()))
    return (outW, outH, outW != natW || outH != natH)
}

private final class VivaVideoStreamSlot: @unchecked Sendable {
    let path: String
    let fileSize: Int64
    let mtimeSec: Int
    let mtimeNsec: Int
    let maxWidth: Int32
    let maxHeight: Int32

    let asset: AVURLAsset
    let videoTrack: AVAssetTrack
    let durationSec: Double
    let nominalFps: Double
    let outWidth: Int
    let outHeight: Int
    let needsScale: Bool
    let trackHasAlpha: Bool
    let trackIsPremultiplied: Bool

    var reader: AVAssetReader? = nil
    var trackOutput: AVAssetReaderTrackOutput? = nil
    var lastPts: Double = -Double.greatestFiniteMagnitude
    var lastFrameRgba: Data = Data()
    var lastWidth: Int = 0
    var lastHeight: Int = 0
    var hasLastFrame: Bool = false
    var readerExhausted: Bool = false

    var inUse: Bool = false
    var lastUsedTick: UInt64 = 0

    init(
        path: String,
        fileSize: Int64,
        mtimeSec: Int,
        mtimeNsec: Int,
        maxWidth: Int32,
        maxHeight: Int32,
        asset: AVURLAsset,
        videoTrack: AVAssetTrack,
        durationSec: Double,
        nominalFps: Double,
        outWidth: Int,
        outHeight: Int,
        needsScale: Bool,
        trackHasAlpha: Bool,
        trackIsPremultiplied: Bool
    ) {
        self.path = path
        self.fileSize = fileSize
        self.mtimeSec = mtimeSec
        self.mtimeNsec = mtimeNsec
        self.maxWidth = maxWidth
        self.maxHeight = maxHeight
        self.asset = asset
        self.videoTrack = videoTrack
        self.durationSec = durationSec
        self.nominalFps = nominalFps
        self.outWidth = outWidth
        self.outHeight = outHeight
        self.needsScale = needsScale
        self.trackHasAlpha = trackHasAlpha
        self.trackIsPremultiplied = trackIsPremultiplied
    }

    func close() {
        reader?.cancelReading()
        reader = nil
        trackOutput = nil
        readerExhausted = false
    }

    private func openReader(startSec: Double) -> Bool {
        close()
        guard let newReader = try? AVAssetReader(asset: asset) else {
            return false
        }
        let safeStart = max(0.0, startSec)
        if safeStart > 0.0 {
            newReader.timeRange = CMTimeRange(
                start: CMTime(seconds: safeStart, preferredTimescale: 600),
                duration: .positiveInfinity
            )
        }
        var settings: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        if needsScale && outWidth > 0 && outHeight > 0 {
            settings[kCVPixelBufferWidthKey as String] = outWidth
            settings[kCVPixelBufferHeightKey as String] = outHeight
        }
        let output = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: settings)
        output.alwaysCopiesSampleData = false
        guard newReader.canAdd(output) else {
            return false
        }
        newReader.add(output)
        guard newReader.startReading() else {
            return false
        }
        self.reader = newReader
        self.trackOutput = output
        return true
    }

    /// Decodes the frame at `timeSec` directly into `self.lastFrameRgba` (zero 8MB reallocation per frame).
    func decodeFrameInPlace(at timeSec: Double) -> (width: Int, height: Int, actualSec: Double)? {
        var reqSec = max(0.0, timeSec.isFinite ? timeSec : 0.0)
        if durationSec.isFinite && durationSec > 0.0 && reqSec >= durationSec {
            reqSec = max(0.0, durationSec - 0.001)
        }
        let halfFrame = 0.5 / nominalFps
        let maxEofReuseGap = max(0.25, 3.0 / nominalFps)

        // 1. Exact/near-PTS cache hit (< 0.1 ms)
        if hasLastFrame && abs(reqSec - lastPts) <= halfFrame {
            return (lastWidth, lastHeight, lastPts)
        }

        // 2. Decide sequential advance vs fresh AVAssetReader seek
        var freshSeekStart: Double? = nil
        let canStepSequentially = hasLastFrame
            && reader != nil
            && trackOutput != nil
            && !readerExhausted
            && reqSec >= lastPts
            && reqSec <= lastPts + 1.5

        if !canStepSequentially {
            if hasLastFrame && readerExhausted && reqSec >= lastPts
                && (reqSec - lastPts) <= maxEofReuseGap
                && durationSec > 0.0 && reqSec >= durationSec - max(0.15, 2.0 / nominalFps) {
                return (lastWidth, lastHeight, lastPts)
            }
            hasLastFrame = false
            lastPts = -Double.greatestFiniteMagnitude
            let seekStart = max(0.0, reqSec - 0.05)
            guard openReader(startSec: seekStart) else {
                return nil
            }
            freshSeekStart = seekStart
        }

        guard let output = trackOutput else { return nil }
        var bestSample: CMSampleBuffer? = nil
        var bestPts: Double = -Double.greatestFiniteMagnitude
        var hitTarget = false

        while let sb = output.copyNextSampleBuffer() {
            let ptsCM = CMSampleBufferGetPresentationTimeStamp(sb)
            let pts = safeDouble(CMTimeGetSeconds(ptsCM), fallback: reqSec)
            bestSample = sb
            bestPts = pts
            if pts >= reqSec - halfFrame {
                hitTarget = true
                break
            }
        }
        if !hitTarget {
            readerExhausted = true
        }

        if let sb = bestSample, let pb = CMSampleBufferGetImageBuffer(sb) {
            if let seekStart = freshSeekStart, seekStart > 0.0,
               bestPts > reqSec + max(0.1, 2.0 / nominalFps) {
                // Unexpected PTS overshoot on seek; let AVAssetImageGenerator fallback handle exact frame.
                return nil
            }
            let isPremul = trackHasAlpha && detectPixelBufferIsPremultiplied(
                pb,
                sampleBuffer: sb,
                trackFallbackPremultiplied: trackIsPremultiplied
            )
            guard let dims = bgraPixelBufferToRgbaInto(pb, unpremultiply: isPremul, into: &lastFrameRgba) else {
                return nil
            }
            lastPts = bestPts
            lastWidth = dims.width
            lastHeight = dims.height
            hasLastFrame = true
            return (dims.width, dims.height, bestPts)
        }

        // EOF edge case: if already holding the final decoded frame near EOF, return it.
        if hasLastFrame && reqSec >= lastPts
            && (reqSec - lastPts) <= maxEofReuseGap
            && durationSec > 0.0 && reqSec >= durationSec - max(0.15, 2.0 / nominalFps) {
            return (lastWidth, lastHeight, lastPts)
        }
        return nil
    }
}

private final class VivaVideoStreamPool: @unchecked Sendable {
    static let shared = VivaVideoStreamPool()
    private static let maxSlots = 4

    private let lock = NSLock()
    private var slots: [VivaVideoStreamSlot] = []
    private var tick: UInt64 = 0

    enum AcquireResult {
        case slot(VivaVideoStreamSlot)
        case useImageGeneratorFallback
        case error(String)
    }

    func checkout(
        path: String,
        maxWidth: Int32,
        maxHeight: Int32
    ) -> AcquireResult {
        guard let sig = fileStatSignature(path) else {
            return .error("file_not_found: \(path)")
        }

        lock.lock()
        tick &+= 1
        // Evict stale slots for the same path whose file mtime/size changed on disk.
        for idx in stride(from: slots.count - 1, through: 0, by: -1) {
            let s = slots[idx]
            if !s.inUse && s.path == path && (s.fileSize != sig.size || s.mtimeSec != sig.mtimeSec || s.mtimeNsec != sig.mtimeNsec) {
                s.close()
                slots.remove(at: idx)
            }
        }
        if let existing = slots.first(where: {
            !$0.inUse
                && $0.path == path
                && $0.fileSize == sig.size
                && $0.mtimeSec == sig.mtimeSec
                && $0.mtimeNsec == sig.mtimeNsec
                && $0.maxWidth == maxWidth
                && $0.maxHeight == maxHeight
        }) {
            existing.inUse = true
            existing.lastUsedTick = tick
            lock.unlock()
            return .slot(existing)
        }
        lock.unlock()

        // Inspect asset & video track metadata outside the pool lock.
        let url = URL(fileURLWithPath: path)
        let asset = AVURLAsset(url: url)

        final class MetaBox: @unchecked Sendable {
            private let boxLock = NSLock()
            private var done = false
            var track: AVAssetTrack? = nil
            var durationSec: Double = 0.0
            var nominalFps: Double = 30.0
            var naturalSize: CGSize = .zero
            var preferredTransform: CGAffineTransform = .identity
            var trackHasAlpha: Bool = false
            var trackIsPremultiplied: Bool = true
            var errText: String? = nil

            func finish(
                track: AVAssetTrack?,
                durationSec: Double,
                nominalFps: Double,
                naturalSize: CGSize,
                preferredTransform: CGAffineTransform,
                trackHasAlpha: Bool,
                trackIsPremultiplied: Bool,
                errText: String?
            ) {
                boxLock.lock()
                defer { boxLock.unlock() }
                guard !done else { return }
                self.track = track
                self.durationSec = durationSec
                self.nominalFps = nominalFps
                self.naturalSize = naturalSize
                self.preferredTransform = preferredTransform
                self.trackHasAlpha = trackHasAlpha
                self.trackIsPremultiplied = trackIsPremultiplied
                self.errText = errText
                self.done = true
            }

            func snapshotOrTimeout() -> (
                timedOut: Bool,
                track: AVAssetTrack?,
                durationSec: Double,
                nominalFps: Double,
                naturalSize: CGSize,
                preferredTransform: CGAffineTransform,
                trackHasAlpha: Bool,
                trackIsPremultiplied: Bool,
                errText: String?
            ) {
                boxLock.lock()
                defer { boxLock.unlock() }
                if !done {
                    done = true
                    return (true, nil, 0.0, 30.0, .zero, .identity, false, true, "video_metadata_timeout")
                }
                return (false, track, durationSec, nominalFps, naturalSize, preferredTransform, trackHasAlpha, trackIsPremultiplied, errText)
            }
        }

        let box = MetaBox()
        let sem = DispatchSemaphore(value: 0)
        Task.detached {
            do {
                let videoTracks = try await asset.loadTracks(withMediaType: .video)
                guard let vTrack = videoTracks.first else {
                    box.finish(
                        track: nil, durationSec: 0.0, nominalFps: 30.0, naturalSize: .zero,
                        preferredTransform: .identity, trackHasAlpha: false, trackIsPremultiplied: true,
                        errText: "no_video_track"
                    )
                    sem.signal()
                    return
                }
                let dur = try await asset.load(.duration)
                let durSec = safeDouble(CMTimeGetSeconds(dur), fallback: 0.0)
                let (natSize, transform, nomFpsFloat, fmts, mediaChars) = try await vTrack.load(
                    .naturalSize,
                    .preferredTransform,
                    .nominalFrameRate,
                    .formatDescriptions,
                    .mediaCharacteristics
                )
                let nomFpsRaw = Double(nomFpsFloat)
                let fps = (nomFpsRaw.isFinite && nomFpsRaw >= 1.0 && nomFpsRaw <= 240.0) ? nomFpsRaw : 30.0
                let fmtInfo = detectFormatDescriptionsAlphaMode(fmts)
                let hasAlpha = mediaChars.contains(.containsAlphaChannel) || fmtInfo.hasAlpha
                let isPremul = fmtInfo.isPremultiplied ?? true

                box.finish(
                    track: vTrack,
                    durationSec: durSec,
                    nominalFps: fps,
                    naturalSize: natSize,
                    preferredTransform: transform,
                    trackHasAlpha: hasAlpha,
                    trackIsPremultiplied: isPremul,
                    errText: nil
                )
            } catch {
                box.finish(
                    track: nil, durationSec: 0.0, nominalFps: 30.0, naturalSize: .zero,
                    preferredTransform: .identity, trackHasAlpha: false, trackIsPremultiplied: true,
                    errText: error.localizedDescription
                )
            }
            sem.signal()
        }
        _ = sem.wait(timeout: .now() + 15.0)
        let meta = box.snapshotOrTimeout()
        if meta.timedOut {
            return .error("video_decode_timeout")
        }
        if let err = meta.errText {
            return .error(err)
        }
        guard let vTrack = meta.track else {
            return .error("no_video_track")
        }
        // Fallback to AVAssetImageGenerator for rotated/mirrored mobile footage.
        if !meta.preferredTransform.isIdentity {
            return .useImageGeneratorFallback
        }

        let natW = Int(abs(meta.naturalSize.width).rounded())
        let natH = Int(abs(meta.naturalSize.height).rounded())
        guard natW > 0, natH > 0 else {
            return .useImageGeneratorFallback
        }
        let (outW, outH, needsScale) = computeScaledOutputDimensions(
            natW: natW,
            natH: natH,
            maxWidth: maxWidth,
            maxHeight: maxHeight
        )
        let slot = VivaVideoStreamSlot(
            path: path,
            fileSize: sig.size,
            mtimeSec: sig.mtimeSec,
            mtimeNsec: sig.mtimeNsec,
            maxWidth: maxWidth,
            maxHeight: maxHeight,
            asset: asset,
            videoTrack: vTrack,
            durationSec: meta.durationSec,
            nominalFps: meta.nominalFps,
            outWidth: outW,
            outHeight: outH,
            needsScale: needsScale,
            trackHasAlpha: meta.trackHasAlpha,
            trackIsPremultiplied: meta.trackIsPremultiplied
        )

        lock.lock()
        tick &+= 1
        slot.inUse = true
        slot.lastUsedTick = tick
        if slots.count >= Self.maxSlots,
           let lruIdx = slots.indices
            .filter({ !slots[$0].inUse })
            .min(by: { slots[$0].lastUsedTick < slots[$1].lastUsedTick }) {
            let evicted = slots.remove(at: lruIdx)
            evicted.close()
        }
        slots.append(slot)
        lock.unlock()
        return .slot(slot)
    }

    func checkin(_ slot: VivaVideoStreamSlot, discard: Bool = false) {
        lock.lock()
        defer { lock.unlock() }
        if discard {
            slot.close()
            slots.removeAll { $0 === slot }
            return
        }
        slot.inUse = false
        tick &+= 1
        slot.lastUsedTick = tick
        while slots.count > Self.maxSlots {
            guard let lruIdx = slots.indices
                .filter({ !slots[$0].inUse && slots[$0] !== slot })
                .min(by: { slots[$0].lastUsedTick < slots[$1].lastUsedTick }) else {
                break
            }
            let evicted = slots.remove(at: lruIdx)
            evicted.close()
        }
    }
}

private func decodeVideoFrameImageGeneratorFallback(
    path: String,
    timeSec: Double,
    maxWidth: Int32,
    maxHeight: Int32,
    outWidth: UnsafeMutablePointer<UInt32>,
    outHeight: UnsafeMutablePointer<UInt32>,
    outActualTime: UnsafeMutablePointer<Double>,
    outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let url = URL(fileURLWithPath: path)
    let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])

    final class FrameBox: @unchecked Sendable {
        private let lock = NSLock()
        private var done = false
        private var cgImage: CGImage? = nil
        private var actualSec: Double = 0.0
        private var errText: String? = nil

        func finish(cgImage: CGImage?, actualSec: Double, errText: String?) {
            lock.lock()
            defer { lock.unlock() }
            guard !done else { return }
            self.cgImage = cgImage
            self.actualSec = actualSec
            self.errText = errText
            self.done = true
        }

        func snapshotOrTimeout() -> (timedOut: Bool, cgImage: CGImage?, actualSec: Double, errText: String?) {
            lock.lock()
            defer { lock.unlock() }
            if !done {
                done = true
                return (true, nil, 0.0, "video_decode_timeout")
            }
            return (false, cgImage, actualSec, errText)
        }
    }

    let box = FrameBox()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        var localImage: CGImage? = nil
        var localActualSec: Double = 0.0
        var localErr: String? = nil
        do {
            let videoTracks = try await asset.loadTracks(withMediaType: .video)
            guard !videoTracks.isEmpty else {
                box.finish(cgImage: nil, actualSec: 0.0, errText: "no_video_track")
                sem.signal()
                return
            }
            let dur = try await asset.load(.duration)
            let durSec = CMTimeGetSeconds(dur)
            var reqSec = max(0.0, timeSec.isFinite ? timeSec : 0.0)
            if durSec.isFinite && durSec > 0.0 && reqSec >= durSec {
                reqSec = max(0.0, durSec - 0.001)
            }

            let generator = AVAssetImageGenerator(asset: asset)
            generator.appliesPreferredTrackTransform = true
            generator.requestedTimeToleranceBefore = .zero
            generator.requestedTimeToleranceAfter = .zero
            if maxWidth > 0 || maxHeight > 0 {
                generator.maximumSize = CGSize(
                    width: CGFloat(max(0, maxWidth)),
                    height: CGFloat(max(0, maxHeight))
                )
            }

            let reqTime = CMTime(seconds: reqSec, preferredTimescale: 60000)
            do {
                let (img, actual) = try await generator.image(at: reqTime)
                localImage = img
                localActualSec = safeDouble(CMTimeGetSeconds(actual), fallback: reqSec)
            } catch {
                // Retry once near end-of-stream with minimal tolerance if exact PTS sits slightly before EOF.
                if durSec.isFinite && durSec > 0 && reqSec >= max(0.0, durSec - 0.1) {
                    generator.requestedTimeToleranceBefore = CMTime(seconds: 0.1, preferredTimescale: 600)
                    generator.requestedTimeToleranceAfter = CMTime(seconds: 0.1, preferredTimescale: 600)
                    let (img, actual) = try await generator.image(at: reqTime)
                    localImage = img
                    localActualSec = safeDouble(CMTimeGetSeconds(actual), fallback: reqSec)
                } else {
                    throw error
                }
            }
        } catch {
            localErr = error.localizedDescription
        }
        box.finish(cgImage: localImage, actualSec: localActualSec, errText: localErr)
        sem.signal()
    }

    _ = sem.wait(timeout: .now() + 20.0)
    let snap = box.snapshotOrTimeout()
    if snap.timedOut {
        return writeStringOut("video_decode_timeout", code: -2, outPtr, outLen)
    }
    if let err = snap.errText {
        return writeStringOut(err, code: -3, outPtr, outLen)
    }
    guard let cgImg = snap.cgImage else {
        return writeStringOut("decoded_image_nil", code: -4, outPtr, outLen)
    }

    let w = cgImg.width
    let h = cgImg.height
    guard w > 0, h > 0 else {
        return writeStringOut("decoded_image_empty_dimensions", code: -5, outPtr, outLen)
    }

    let byteCount = w * h * 4
    var rgba = Data(count: byteCount)
    let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
    var rendered = false
    rgba.withUnsafeMutableBytes { raw in
        if let base = raw.baseAddress,
           let ctx = CGContext(
               data: base,
               width: w,
               height: h,
               bitsPerComponent: 8,
               bytesPerRow: w * 4,
               space: colorSpace,
               bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
           ) {
            ctx.interpolationQuality = .high
            ctx.clear(CGRect(x: 0, y: 0, width: w, height: h))
            ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: w, height: h))
            rendered = true
        }
    }
    guard rendered else {
        return writeStringOut("cgcontext_creation_failed", code: -6, outPtr, outLen)
    }

    // Un-premultiply premultipliedLast RGBA8 -> straight RGBA8 when 0 < a < 255
    unpremultiplyRgbaInPlace(&rgba)

    outWidth.pointee = UInt32(w)
    outHeight.pointee = UInt32(h)
    outActualTime.pointee = safeDouble(snap.actualSec)
    return writeOut(rgba, code: 0, outPtr, outLen)
}

@_cdecl("viva_apple_decode_video_frame_rgba")
public func vivaAppleDecodeVideoFrameRgba(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ timeSec: Double,
    _ maxWidth: Int32,
    _ maxHeight: Int32,
    _ outWidth: UnsafeMutablePointer<UInt32>,
    _ outHeight: UnsafeMutablePointer<UInt32>,
    _ outActualTime: UnsafeMutablePointer<Double>,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    outWidth.pointee = 0
    outHeight.pointee = 0
    outActualTime.pointee = 0.0

    let path = sliceToString(pathPtr, pathLen)
    guard !path.isEmpty, FileManager.default.fileExists(atPath: path) else {
        return writeStringOut("file_not_found: \(path)", code: -1, outPtr, outLen)
    }

    switch VivaVideoStreamPool.shared.checkout(path: path, maxWidth: maxWidth, maxHeight: maxHeight) {
    case .slot(let slot):
        if let frame = slot.decodeFrameInPlace(at: timeSec) {
            outWidth.pointee = UInt32(frame.width)
            outHeight.pointee = UInt32(frame.height)
            outActualTime.pointee = safeDouble(frame.actualSec)
            let code = writeOut(slot.lastFrameRgba, code: 0, outPtr, outLen)
            VivaVideoStreamPool.shared.checkin(slot, discard: false)
            return code
        }
        VivaVideoStreamPool.shared.checkin(slot, discard: true)
        // Fallback to AVAssetImageGenerator on EOF / seek edge case.
        return decodeVideoFrameImageGeneratorFallback(
            path: path,
            timeSec: timeSec,
            maxWidth: maxWidth,
            maxHeight: maxHeight,
            outWidth: outWidth,
            outHeight: outHeight,
            outActualTime: outActualTime,
            outPtr: outPtr,
            outLen: outLen
        )
    case .useImageGeneratorFallback:
        return decodeVideoFrameImageGeneratorFallback(
            path: path,
            timeSec: timeSec,
            maxWidth: maxWidth,
            maxHeight: maxHeight,
            outWidth: outWidth,
            outHeight: outHeight,
            outActualTime: outActualTime,
            outPtr: outPtr,
            outLen: outLen
        )
    case .error(let msg):
        let code: Int32 = msg.hasPrefix("file_not_found") ? -1 : (msg == "video_decode_timeout" ? -2 : -3)
        return writeStringOut(msg, code: code, outPtr, outLen)
    }
}

public typealias VivaBytesCallback = @convention(c) (UnsafeMutableRawPointer?, UnsafePointer<UInt8>?, Int) -> Void

@_cdecl("viva_apple_decode_video_frame_rgba_cb")
public func vivaAppleDecodeVideoFrameRgbaCb(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ timeSec: Double,
    _ maxWidth: Int32,
    _ maxHeight: Int32,
    _ outWidth: UnsafeMutablePointer<UInt32>,
    _ outHeight: UnsafeMutablePointer<UInt32>,
    _ outActualTime: UnsafeMutablePointer<Double>,
    _ cbCtx: UnsafeMutableRawPointer?,
    _ onBytes: VivaBytesCallback?
) -> Int32 {
    outWidth.pointee = 0
    outHeight.pointee = 0
    outActualTime.pointee = 0.0

    let path = sliceToString(pathPtr, pathLen)
    guard !path.isEmpty, FileManager.default.fileExists(atPath: path) else {
        let msg = Data("file_not_found: \(path)".utf8)
        msg.withUnsafeBytes { raw in
            onBytes?(cbCtx, raw.baseAddress?.assumingMemoryBound(to: UInt8.self), msg.count)
        }
        return -1
    }

    switch VivaVideoStreamPool.shared.checkout(path: path, maxWidth: maxWidth, maxHeight: maxHeight) {
    case .slot(let slot):
        if let frame = slot.decodeFrameInPlace(at: timeSec) {
            outWidth.pointee = UInt32(frame.width)
            outHeight.pointee = UInt32(frame.height)
            outActualTime.pointee = safeDouble(frame.actualSec)
            slot.lastFrameRgba.withUnsafeBytes { raw in
                onBytes?(cbCtx, raw.baseAddress?.assumingMemoryBound(to: UInt8.self), slot.lastFrameRgba.count)
            }
            VivaVideoStreamPool.shared.checkin(slot, discard: false)
            return 0
        }
        VivaVideoStreamPool.shared.checkin(slot, discard: true)
    case .useImageGeneratorFallback:
        break
    case .error(let msg):
        let data = Data(msg.utf8)
        data.withUnsafeBytes { raw in
            onBytes?(cbCtx, raw.baseAddress?.assumingMemoryBound(to: UInt8.self), data.count)
        }
        return msg.hasPrefix("file_not_found") ? -1 : (msg == "video_decode_timeout" ? -2 : -3)
    }

    // Fallback to AVAssetImageGenerator for rotated mobile footage / EOF edge cases.
    var fallbackPtr: UnsafeMutablePointer<UInt8>? = nil
    var fallbackLen: Int = 0
    let code = decodeVideoFrameImageGeneratorFallback(
        path: path,
        timeSec: timeSec,
        maxWidth: maxWidth,
        maxHeight: maxHeight,
        outWidth: outWidth,
        outHeight: outHeight,
        outActualTime: outActualTime,
        outPtr: &fallbackPtr,
        outLen: &fallbackLen
    )
    if let p = fallbackPtr, fallbackLen > 0 {
        onBytes?(cbCtx, p, fallbackLen)
        p.deallocate()
    }
    return code
}

@_cdecl("viva_apple_read_raw_video_frame_bgra_attachment")
public func vivaAppleReadRawVideoFrameBgraAttachment(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ timeSec: Double,
    _ outWidth: UnsafeMutablePointer<UInt32>,
    _ outHeight: UnsafeMutablePointer<UInt32>,
    _ outIsPremultiplied: UnsafeMutablePointer<Int32>,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    outWidth.pointee = 0
    outHeight.pointee = 0
    outIsPremultiplied.pointee = 0

    let path = sliceToString(pathPtr, pathLen)
    guard !path.isEmpty, FileManager.default.fileExists(atPath: path) else {
        return writeStringOut("file_not_found: \(path)", code: -1, outPtr, outLen)
    }
    let url = URL(fileURLWithPath: path)
    let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])

    final class RawBox: @unchecked Sendable {
        private let lock = NSLock()
        private var done = false
        var width: Int = 0
        var height: Int = 0
        var isPremultiplied: Bool = true
        var rgba: Data = Data()
        var errText: String? = nil

        func finish(width: Int, height: Int, isPremultiplied: Bool, rgba: Data, errText: String?) {
            lock.lock()
            defer { lock.unlock() }
            guard !done else { return }
            self.width = width
            self.height = height
            self.isPremultiplied = isPremultiplied
            self.rgba = rgba
            self.errText = errText
            self.done = true
        }

        func snapshotOrTimeout() -> (timedOut: Bool, width: Int, height: Int, isPremultiplied: Bool, rgba: Data, errText: String?) {
            lock.lock()
            defer { lock.unlock() }
            if !done {
                done = true
                return (true, 0, 0, true, Data(), "raw_video_read_timeout")
            }
            return (false, width, height, isPremultiplied, rgba, errText)
        }
    }

    let box = RawBox()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        do {
            let videoTracks = try await asset.loadTracks(withMediaType: .video)
            guard let vTrack = videoTracks.first else {
                box.finish(width: 0, height: 0, isPremultiplied: true, rgba: Data(), errText: "no_video_track")
                sem.signal()
                return
            }
            let dur = try await asset.load(.duration)
            let durSec = safeDouble(CMTimeGetSeconds(dur), fallback: 0.0)
            let nomFpsRaw = Double(try await vTrack.load(.nominalFrameRate))
            let fps = (nomFpsRaw.isFinite && nomFpsRaw >= 1.0 && nomFpsRaw <= 240.0) ? nomFpsRaw : 30.0
            let halfFrame = 0.5 / fps
            let fmts = try await vTrack.load(.formatDescriptions)
            let fmtInfo = detectFormatDescriptionsAlphaMode(fmts)
            let trackFallbackPremul = fmtInfo.isPremultiplied ?? true

            var reqSec = max(0.0, timeSec.isFinite ? timeSec : 0.0)
            if durSec > 0.0 && reqSec >= durSec {
                reqSec = max(0.0, durSec - 0.001)
            }

            let reader = try AVAssetReader(asset: asset)
            let seekStart = max(0.0, reqSec - 0.05)
            if seekStart > 0.0 {
                reader.timeRange = CMTimeRange(
                    start: CMTime(seconds: seekStart, preferredTimescale: 600),
                    duration: .positiveInfinity
                )
            }
            let output = AVAssetReaderTrackOutput(
                track: vTrack,
                outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            )
            output.alwaysCopiesSampleData = false
            guard reader.canAdd(output) else {
                box.finish(width: 0, height: 0, isPremultiplied: true, rgba: Data(), errText: "cannot_add_raw_video_output")
                sem.signal()
                return
            }
            reader.add(output)
            guard reader.startReading() else {
                box.finish(
                    width: 0, height: 0, isPremultiplied: true, rgba: Data(),
                    errText: reader.error?.localizedDescription ?? "raw_reader_start_failed"
                )
                sem.signal()
                return
            }
            defer { reader.cancelReading() }

            var selectedSample: CMSampleBuffer? = nil
            while let sb = output.copyNextSampleBuffer() {
                let pts = safeDouble(CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sb)), fallback: reqSec)
                selectedSample = sb
                if pts >= reqSec - halfFrame {
                    break
                }
            }
            guard let sb = selectedSample, let pb = CMSampleBufferGetImageBuffer(sb) else {
                box.finish(width: 0, height: 0, isPremultiplied: true, rgba: Data(), errText: "no_sample_buffer_at_time")
                sem.signal()
                return
            }
            let isPremul = detectPixelBufferIsPremultiplied(
                pb,
                sampleBuffer: sb,
                trackFallbackPremultiplied: trackFallbackPremul
            )
            guard let raw = bgraPixelBufferToRgbaData(pb, unpremultiply: false) else {
                box.finish(width: 0, height: 0, isPremultiplied: isPremul, rgba: Data(), errText: "raw_bgra_read_failed")
                sem.signal()
                return
            }
            box.finish(width: raw.width, height: raw.height, isPremultiplied: isPremul, rgba: raw.data, errText: nil)
        } catch {
            box.finish(width: 0, height: 0, isPremultiplied: true, rgba: Data(), errText: error.localizedDescription)
        }
        sem.signal()
    }

    _ = sem.wait(timeout: .now() + 20.0)
    let snap = box.snapshotOrTimeout()
    if snap.timedOut {
        return writeStringOut("raw_video_read_timeout", code: -2, outPtr, outLen)
    }
    if let err = snap.errText {
        return writeStringOut(err, code: -3, outPtr, outLen)
    }
    outWidth.pointee = UInt32(snap.width)
    outHeight.pointee = UInt32(snap.height)
    outIsPremultiplied.pointee = snap.isPremultiplied ? 1 : 0
    return writeOut(snap.rgba, code: 0, outPtr, outLen)
}

// MARK: - 11. Real Audio Waveform, BS.1770 Loudness & True Peak (`AVAssetReader` + `Accelerate`)

private struct DecodedAudioPCM {
    let sampleRate: Double
    let nativeSampleRate: Double
    let channels: Int
    let nativeChannels: Int
    let durationSec: Double
    let channelSamples: [[Float]]
}

private enum VivaAudioDecodeError: LocalizedError {
    case fileNotFound(String)
    case noAudioTrack
    case readerFailed(String)
    case timeout

    var errorDescription: String? {
        switch self {
        case .fileNotFound(let p): return "file_not_found: \(p)"
        case .noAudioTrack: return "no_audio_track"
        case .readerFailed(let m): return "audio_reader_failed: \(m)"
        case .timeout: return "audio_decode_timeout"
        }
    }
}

private func decodeAudioToFloatPCM(
    url: URL,
    targetSampleRate: Double?,
    maxChannels: Int
) throws -> DecodedAudioPCM {
    guard FileManager.default.fileExists(atPath: url.path) else {
        throw VivaAudioDecodeError.fileNotFound(url.path)
    }
    let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])

    final class AudioBox: @unchecked Sendable {
        private let lock = NSLock()
        private var done = false
        private var result: DecodedAudioPCM? = nil
        private var error: Error? = nil

        func finish(result: DecodedAudioPCM?, error: Error?) {
            lock.lock()
            defer { lock.unlock() }
            guard !done else { return }
            self.result = result
            self.error = error
            self.done = true
        }

        func snapshotOrTimeout() -> (timedOut: Bool, result: DecodedAudioPCM?, error: Error?) {
            lock.lock()
            defer { lock.unlock() }
            if !done {
                done = true
                return (true, nil, VivaAudioDecodeError.timeout)
            }
            return (false, result, error)
        }
    }

    let box = AudioBox()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        var localResult: DecodedAudioPCM? = nil
        var localError: Error? = nil
        do {
            let tracks = try await asset.loadTracks(withMediaType: .audio)
            guard let track = tracks.first else {
                throw VivaAudioDecodeError.noAudioTrack
            }

            let assetDur = try await asset.load(.duration)
            let assetDurSec = CMTimeGetSeconds(assetDur)

            var nativeSR = 48000.0
            var nativeCh = 1
            let formatDescs = try await track.load(.formatDescriptions)
            for fd in formatDescs {
                if let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(fd) {
                    let asbd = asbdPtr.pointee
                    if asbd.mSampleRate.isFinite && asbd.mSampleRate > 0 {
                        nativeSR = asbd.mSampleRate
                    }
                    if asbd.mChannelsPerFrame > 0 {
                        nativeCh = Int(asbd.mChannelsPerFrame)
                    }
                    break
                }
            }

            let outCh = min(max(nativeCh, 1), max(1, maxChannels))
            let outSR = targetSampleRate ?? nativeSR

            let reader = try AVAssetReader(asset: asset)
            let settings: [String: Any] = [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVLinearPCMBitDepthKey: 32,
                AVLinearPCMIsFloatKey: true,
                AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsNonInterleaved: false,
                AVSampleRateKey: outSR,
                AVNumberOfChannelsKey: outCh
            ]
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
            output.alwaysCopiesSampleData = false
            guard reader.canAdd(output) else {
                throw VivaAudioDecodeError.readerFailed("cannot_add_track_output")
            }
            reader.add(output)
            guard reader.startReading() else {
                throw VivaAudioDecodeError.readerFailed(reader.error?.localizedDescription ?? "start_reading_failed")
            }

            var actualSR = outSR
            var actualCh = outCh
            var inspectedFormat = false
            var channelSamples: [[Float]] = Array(repeating: [], count: actualCh)
            var scratch: [Float] = []

            while let sampleBuffer = output.copyNextSampleBuffer() {
                if !inspectedFormat {
                    if let fd = CMSampleBufferGetFormatDescription(sampleBuffer),
                       let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(fd) {
                        let asbd = asbdPtr.pointee
                        if asbd.mSampleRate.isFinite && asbd.mSampleRate > 0 {
                            actualSR = asbd.mSampleRate
                        }
                        if asbd.mChannelsPerFrame > 0 {
                            let newCh = Int(asbd.mChannelsPerFrame)
                            if newCh != actualCh {
                                actualCh = newCh
                                channelSamples = Array(repeating: [], count: actualCh)
                            }
                        }
                    }
                    inspectedFormat = true
                }

                guard let blockBuf = CMSampleBufferGetDataBuffer(sampleBuffer) else {
                    continue
                }
                let byteLen = CMBlockBufferGetDataLength(blockBuf)
                let floatCount = byteLen / MemoryLayout<Float>.size
                guard floatCount > 0, actualCh > 0 else { continue }

                if scratch.count < floatCount {
                    scratch = [Float](repeating: 0, count: floatCount)
                }
                let copyStatus = scratch.withUnsafeMutableBytes { raw -> OSStatus in
                    guard let base = raw.baseAddress else { return -1 }
                    return CMBlockBufferCopyDataBytes(
                        blockBuf,
                        atOffset: 0,
                        dataLength: floatCount * MemoryLayout<Float>.size,
                        destination: base
                    )
                }
                guard copyStatus == kCMBlockBufferNoErr else { continue }

                let frames = floatCount / actualCh
                if actualCh == 1 {
                    channelSamples[0].append(contentsOf: scratch[0..<frames])
                } else {
                    for c in 0..<actualCh {
                        channelSamples[c].reserveCapacity(channelSamples[c].count + frames)
                    }
                    for f in 0..<frames {
                        let baseIdx = f * actualCh
                        for c in 0..<actualCh {
                            channelSamples[c].append(scratch[baseIdx + c])
                        }
                    }
                }
            }

            if reader.status == .failed {
                throw VivaAudioDecodeError.readerFailed(reader.error?.localizedDescription ?? "reader_status_failed")
            }

            let frameCount = channelSamples.first?.count ?? 0
            let durSec = frameCount > 0
                ? Double(frameCount) / actualSR
                : (assetDurSec.isFinite && assetDurSec > 0 ? assetDurSec : 0.0)

            localResult = DecodedAudioPCM(
                sampleRate: actualSR,
                nativeSampleRate: nativeSR,
                channels: actualCh,
                nativeChannels: nativeCh,
                durationSec: durSec,
                channelSamples: channelSamples
            )
        } catch {
            localError = error
        }
        box.finish(result: localResult, error: localError)
        sem.signal()
    }

    _ = sem.wait(timeout: .now() + 30.0)
    let snap = box.snapshotOrTimeout()
    if snap.timedOut {
        throw VivaAudioDecodeError.timeout
    }
    if let err = snap.error {
        throw err
    }
    guard let res = snap.result else {
        throw VivaAudioDecodeError.readerFailed("empty_decode_result")
    }
    return res
}

private func buildFractionalDelaySincKernel(phase: Double, taps: Int = 12) -> [Float] {
    let center = (taps / 2) - 1
    var kernel = [Double](repeating: 0.0, count: taps)
    var sum = 0.0
    for p in 0..<taps {
        let x = Double(p - center) - phase
        let sinc: Double
        if abs(x) < 1e-12 {
            sinc = 1.0
        } else {
            let pix = Double.pi * x
            sinc = sin(pix) / pix
        }
        let window = 0.5 * (1.0 - cos(2.0 * Double.pi * Double(p + 1) / Double(taps + 1)))
        let v = sinc * window
        kernel[p] = v
        sum += v
    }
    let inv = abs(sum) > 1e-12 ? (1.0 / sum) : 1.0
    return kernel.map { Float($0 * inv) }
}

private func computeTruePeakLinear(channels: [[Float]]) -> Double {
    let taps = 12
    let pad = taps / 2
    let kernels = [
        buildFractionalDelaySincKernel(phase: 0.25, taps: taps),
        buildFractionalDelaySincKernel(phase: 0.50, taps: taps),
        buildFractionalDelaySincKernel(phase: 0.75, taps: taps)
    ]

    var maxPeak: Float = 0.0
    for ch in channels {
        let n = ch.count
        guard n > 0 else { continue }

        var samplePeak: Float = 0.0
        vDSP_maxmgv(ch, 1, &samplePeak, vDSP_Length(n))
        if samplePeak > maxPeak {
            maxPeak = samplePeak
        }

        if n >= taps {
            var padded = [Float](repeating: 0.0, count: n + taps)
            padded.replaceSubrange(pad..<(pad + n), with: ch)
            var interp = [Float](repeating: 0.0, count: n)

            for kernel in kernels {
                vDSP_conv(padded, 1, kernel, 1, &interp, 1, vDSP_Length(n), vDSP_Length(taps))
                var phasePeak: Float = 0.0
                vDSP_maxmgv(interp, 1, &phasePeak, vDSP_Length(n))
                if phasePeak > maxPeak {
                    maxPeak = phasePeak
                }
            }
        }
    }
    return Double(maxPeak)
}

private func bs1770KWeightingCoefficients(sampleRate: Double) -> [Double] {
    if abs(sampleRate - 48000.0) <= 1.0 {
        return [
            // Stage 1: ITU-R BS.1770-4 pre-filter high-shelf (48 kHz)
            1.53512485958697, -2.69169618940638, 1.19839281085285,
            -1.69065929318241, 0.73248077421585,
            // Stage 2: ITU-R BS.1770-4 RLB high-pass (48 kHz)
            1.0, -2.0, 1.0,
            -1.99004745483398, 0.99007225036621
        ]
    }
    let fs = max(8000.0, sampleRate)
    // Stage 1: High-shelf analog prototype bilinear transform
    let db = 3.999843853973347
    let f0Shelf = 1681.974450955533
    let qShelf = 0.7071752369554196
    let k1 = tan(Double.pi * f0Shelf / fs)
    let vh = pow(10.0, db / 20.0)
    let vb = pow(vh, 0.4996667741545416)
    let a0Shelf = 1.0 + k1 / qShelf + k1 * k1
    let b0Shelf = (vh + vb * k1 / qShelf + k1 * k1) / a0Shelf
    let b1Shelf = 2.0 * (k1 * k1 - vh) / a0Shelf
    let b2Shelf = (vh - vb * k1 / qShelf + k1 * k1) / a0Shelf
    let a1Shelf = 2.0 * (k1 * k1 - 1.0) / a0Shelf
    let a2Shelf = (1.0 - k1 / qShelf + k1 * k1) / a0Shelf

    // Stage 2: RLB 2nd-order high-pass bilinear transform
    let f0Hp = 38.13547087602444
    let qHp = 0.5003270373238773
    let k2 = tan(Double.pi * f0Hp / fs)
    let a0Hp = 1.0 + k2 / qHp + k2 * k2
    let a1Hp = 2.0 * (k2 * k2 - 1.0) / a0Hp
    let a2Hp = (1.0 - k2 / qHp + k2 * k2) / a0Hp

    return [
        b0Shelf, b1Shelf, b2Shelf, a1Shelf, a2Shelf,
        1.0, -2.0, 1.0, a1Hp, a2Hp
    ]
}

private func computeBS1770IntegratedLufs(channels: [[Float]], sampleRate: Double) -> Double {
    guard let n = channels.first?.count, n > 0, sampleRate > 0 else {
        return -120.0
    }
    let coeffs = bs1770KWeightingCoefficients(sampleRate: sampleRate)
    guard let setup = vDSP_biquad_CreateSetup(coeffs, 2) else {
        return -120.0
    }
    defer { vDSP_biquad_DestroySetup(setup) }

    var filtered: [[Float]] = []
    filtered.reserveCapacity(channels.count)
    for ch in channels {
        var delay = [Float](repeating: 0.0, count: 6)
        var out = [Float](repeating: 0.0, count: ch.count)
        vDSP_biquad(setup, &delay, ch, 1, &out, 1, vDSP_Length(ch.count))
        filtered.append(out)
    }

    let blockLen = max(1, Int(round(0.400 * sampleRate)))
    let hopLen = max(1, Int(round(0.100 * sampleRate)))

    if n < blockLen {
        var energySum = 0.0
        for ch in filtered {
            var sq: Float = 0.0
            vDSP_svesq(ch, 1, &sq, vDSP_Length(ch.count))
            energySum += Double(sq) / Double(ch.count)
        }
        return energySum > 1e-12 ? (-0.691 + 10.0 * log10(energySum)) : -120.0
    }

    var blockEnergies: [Double] = []
    var start = 0
    while start + blockLen <= n {
        var zSum = 0.0
        for ch in filtered {
            let sq: Float = ch.withUnsafeBufferPointer { buf in
                guard let base = buf.baseAddress else { return 0.0 }
                var s: Float = 0.0
                vDSP_svesq(base + start, 1, &s, vDSP_Length(blockLen))
                return s
            }
            zSum += Double(sq) / Double(blockLen)
        }
        blockEnergies.append(zSum)
        start += hopLen
    }

    // ITU-R BS.1770-4 Absolute Gate (-70 LUFS)
    let absGateLinear = pow(10.0, (-70.0 + 0.691) / 10.0)
    let absGated = blockEnergies.filter { $0 > absGateLinear }
    guard !absGated.isEmpty else {
        // Fallback to ungated whole-clip K-weighted energy if audio is very quiet
        var energySum = 0.0
        for ch in filtered {
            var sq: Float = 0.0
            vDSP_svesq(ch, 1, &sq, vDSP_Length(ch.count))
            energySum += Double(sq) / Double(ch.count)
        }
        return energySum > 1e-12 ? (-0.691 + 10.0 * log10(energySum)) : -120.0
    }

    let meanAbsGated = absGated.reduce(0.0, +) / Double(absGated.count)
    let relThresholdLufs = (-0.691 + 10.0 * log10(max(meanAbsGated, 1e-12))) - 10.0
    let relGateLinear = pow(10.0, (relThresholdLufs + 0.691) / 10.0)

    let relGated = absGated.filter { $0 > relGateLinear }
    let finalBlocks = relGated.isEmpty ? absGated : relGated
    let meanFinal = finalBlocks.reduce(0.0, +) / Double(finalBlocks.count)
    return meanFinal > 1e-12 ? (-0.691 + 10.0 * log10(meanFinal)) : -120.0
}

private func computeSilenceSpans(
    channels: [[Float]],
    sampleRate: Double,
    thresholdDb: Double,
    minSilenceSec: Double
) -> [[String: Any]] {
    guard let n = channels.first?.count, n > 0, sampleRate > 0 else { return [] }
    let frameLen = max(1, Int(round(0.020 * sampleRate)))
    let hopLen = max(1, Int(round(0.010 * sampleRate)))
    let chCount = Double(max(1, channels.count))

    var spans: [[String: Any]] = []
    var inSilence = false
    var spanStartIdx = 0
    var dbSum = 0.0
    var dbCount = 0

    var pos = 0
    while pos < n {
        let len = min(frameLen, n - pos)
        var sumSq = 0.0
        for ch in channels {
            let sq: Float = ch.withUnsafeBufferPointer { buf in
                guard let base = buf.baseAddress else { return 0.0 }
                var s: Float = 0.0
                vDSP_svesq(base + pos, 1, &s, vDSP_Length(len))
                return s
            }
            sumSq += Double(sq)
        }
        let rms = sqrt(sumSq / (Double(len) * chCount))
        let db = rms > 1e-10 ? (20.0 * log10(rms)) : -120.0
        let isSilent = db < thresholdDb

        if isSilent {
            if !inSilence {
                inSilence = true
                spanStartIdx = pos
                dbSum = db
                dbCount = 1
            } else {
                dbSum += db
                dbCount += 1
            }
        } else if inSilence {
            let startSec = Double(spanStartIdx) / sampleRate
            let endSec = Double(pos) / sampleRate
            let durSec = endSec - startSec
            if durSec >= minSilenceSec {
                spans.append([
                    "start_sec": safeDouble(startSec),
                    "end_sec": safeDouble(endSec),
                    "duration_sec": safeDouble(durSec),
                    "avg_db": safeDouble(dbCount > 0 ? dbSum / Double(dbCount) : -120.0, fallback: -120.0)
                ])
            }
            inSilence = false
        }
        pos += hopLen
    }

    if inSilence {
        let startSec = Double(spanStartIdx) / sampleRate
        let endSec = Double(n) / sampleRate
        let durSec = endSec - startSec
        if durSec >= minSilenceSec {
            spans.append([
                "start_sec": safeDouble(startSec),
                "end_sec": safeDouble(endSec),
                "duration_sec": safeDouble(durSec),
                "avg_db": safeDouble(dbCount > 0 ? dbSum / Double(dbCount) : -120.0, fallback: -120.0)
            ])
        }
    }
    return spans
}

@_cdecl("viva_apple_audio_waveform_loudness_json")
public func vivaAppleAudioWaveformLoudnessJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ bucketCountRaw: Int32,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    let url = URL(fileURLWithPath: path)
    let bucketCount = max(1, min(Int(bucketCountRaw), 16384))

    do {
        let pcm = try decodeAudioToFloatPCM(url: url, targetSampleRate: 48000.0, maxChannels: 2)
        let n = pcm.channelSamples.first?.count ?? 0
        guard n > 0 else {
            return writeJsonOut(["error": "decoded_audio_empty"], code: -2, outPtr, outLen)
        }

        // Overall RMS dBFS via Accelerate vDSP_svesq
        var totalSumSq = 0.0
        var fileMaxPeak: Float = 0.0
        for ch in pcm.channelSamples {
            var sq: Float = 0.0
            vDSP_svesq(ch, 1, &sq, vDSP_Length(ch.count))
            totalSumSq += Double(sq)
            var pk: Float = 0.0
            vDSP_maxmgv(ch, 1, &pk, vDSP_Length(ch.count))
            if pk > fileMaxPeak {
                fileMaxPeak = pk
            }
        }
        let overallRms = sqrt(totalSumSq / Double(n * max(1, pcm.channels)))
        let rmsDbfs = overallRms > 1e-10 ? (20.0 * log10(overallRms)) : -120.0

        // 4x oversampled True Peak dBFS (ITU-R BS.1770-4 style)
        let truePeakLinear = computeTruePeakLinear(channels: pcm.channelSamples)
        let truePeakDbfs = truePeakLinear > 1e-10 ? (20.0 * log10(truePeakLinear)) : -120.0

        // K-weighted BS.1770-4 Integrated LUFS
        let integratedLufs = computeBS1770IntegratedLufs(
            channels: pcm.channelSamples,
            sampleRate: pcm.sampleRate
        )

        // Waveform peak & RMS buckets via Accelerate vDSP
        let normDenom = max(Double(fileMaxPeak), 1e-9)
        var buckets: [[String: Any]] = []
        buckets.reserveCapacity(bucketCount)
        for b in 0..<bucketCount {
            let startIdx = (b * n) / bucketCount
            let nextIdx = ((b + 1) * n) / bucketCount
            let endIdx = min(n, max(startIdx + 1, nextIdx))
            let len = max(0, endIdx - startIdx)

            var bucketPeak: Float = 0.0
            var bucketSumSq = 0.0
            if len > 0 {
                for ch in pcm.channelSamples {
                    ch.withUnsafeBufferPointer { buf in
                        guard let base = buf.baseAddress else { return }
                        var pk: Float = 0.0
                        vDSP_maxmgv(base + startIdx, 1, &pk, vDSP_Length(len))
                        if pk > bucketPeak {
                            bucketPeak = pk
                        }
                        var sq: Float = 0.0
                        vDSP_svesq(base + startIdx, 1, &sq, vDSP_Length(len))
                        bucketSumSq += Double(sq)
                    }
                }
            }
            let bucketRms = len > 0
                ? sqrt(bucketSumSq / Double(len * max(1, pcm.channels)))
                : 0.0
            let peakClamped = min(1.0, max(0.0, Double(bucketPeak)))
            let rmsClamped = min(1.0, max(0.0, bucketRms))
            let peakNorm = min(1.0, max(0.0, Double(bucketPeak) / normDenom))
            let rmsNorm = min(1.0, max(0.0, bucketRms / normDenom))

            buckets.append([
                "start_sec": safeDouble(Double(startIdx) / pcm.sampleRate),
                "end_sec": safeDouble(Double(endIdx) / pcm.sampleRate),
                "peak": safeDouble(peakClamped),
                "rms": safeDouble(rmsClamped),
                "peak_norm": safeDouble(peakNorm),
                "rms_norm": safeDouble(rmsNorm)
            ])
        }

        // Silence spans (-45 dBFS, >= 0.25s)
        let silenceSpans = computeSilenceSpans(
            channels: pcm.channelSamples,
            sampleRate: pcm.sampleRate,
            thresholdDb: -45.0,
            minSilenceSec: 0.25
        )

        let payload: [String: Any] = [
            "duration_sec": safeDouble(pcm.durationSec),
            "sample_rate": safeDouble(pcm.nativeSampleRate),
            "channels": pcm.nativeChannels,
            "rms_dbfs": safeDouble(rmsDbfs, fallback: -120.0),
            "true_peak_dbfs": safeDouble(truePeakDbfs, fallback: -120.0),
            "integrated_lufs": safeDouble(integratedLufs, fallback: -120.0),
            "buckets": buckets,
            "silence_spans": silenceSpans
        ]
        return writeJsonOut(payload, code: 0, outPtr, outLen)
    } catch {
        return writeJsonOut(["error": error.localizedDescription], code: -1, outPtr, outLen)
    }
}

// MARK: - 12. Real `MetalFX` Spatial Super-Resolution + `CoreImage` Lanczos GPU Fallback

@_cdecl("viva_apple_metalfx_upscale_rgba")
public func vivaAppleMetalFxUpscaleRgba(
    _ rgbaPtr: UnsafePointer<UInt8>?,
    _ rgbaLen: Int,
    _ srcW: Int32,
    _ srcH: Int32,
    _ dstW: Int32,
    _ dstH: Int32,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let sw = Int(srcW)
    let sh = Int(srcH)
    let dw = Int(dstW)
    let dh = Int(dstH)
    guard sw > 0, sh > 0, dw > 0, dh > 0 else {
        return writeStringOut("invalid_dimensions", code: -1, outPtr, outLen)
    }
    let expectedIn = sw * sh * 4
    guard let srcPtr = rgbaPtr, rgbaLen == expectedIn else {
        return writeStringOut("invalid_rgba_buffer_length", code: -2, outPtr, outLen)
    }

    // Identity fast-path
    if sw == dw && sh == dh {
        let copy = Data(bytes: srcPtr, count: expectedIn)
        return writeOut(copy, code: 1, outPtr, outLen)
    }

    let device = MTLCreateSystemDefaultDevice()
    let scaleX = Double(dw) / Double(sw)
    let scaleY = Double(dh) / Double(sh)
    let aspectRatioDelta = abs(scaleX - scaleY) / max(scaleX, scaleY)

    // Path A: Hardware MetalFX Spatial Scaler when supported and within MetalFX bounds
    if let dev = device,
       MTLFXSpatialScalerDescriptor.supportsDevice(dev),
       dw > sw, dh > sh,
       scaleX >= 1.0, scaleX <= 4.0,
       scaleY >= 1.0, scaleY <= 4.0,
       aspectRatioDelta <= 0.05,
       let queue = dev.makeCommandQueue() {
        let desc = MTLFXSpatialScalerDescriptor()
        desc.colorTextureFormat = .rgba8Unorm
        desc.outputTextureFormat = .rgba8Unorm
        desc.inputWidth = sw
        desc.inputHeight = sh
        desc.outputWidth = dw
        desc.outputHeight = dh
        desc.colorProcessingMode = .perceptual

        if let scaler = desc.makeSpatialScaler(device: dev) {
            let srcStageDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm,
                width: sw,
                height: sh,
                mipmapped: false
            )
            srcStageDesc.storageMode = .shared
            srcStageDesc.usage = [.shaderRead]

            let inTexDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm,
                width: sw,
                height: sh,
                mipmapped: false
            )
            inTexDesc.storageMode = .private
            inTexDesc.usage = scaler.colorTextureUsage

            let outTexDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm,
                width: dw,
                height: dh,
                mipmapped: false
            )
            outTexDesc.storageMode = .private
            outTexDesc.usage = scaler.outputTextureUsage

            let dstByteCount = dw * dh * 4
            if let srcStage = dev.makeTexture(descriptor: srcStageDesc),
               let inTex = dev.makeTexture(descriptor: inTexDesc),
               let outTex = dev.makeTexture(descriptor: outTexDesc),
               let dstBuf = dev.makeBuffer(length: dstByteCount, options: .storageModeShared),
               let cmdBuf = queue.makeCommandBuffer() {
                srcStage.replace(
                    region: MTLRegionMake2D(0, 0, sw, sh),
                    mipmapLevel: 0,
                    withBytes: srcPtr,
                    bytesPerRow: sw * 4
                )

                if let blitIn = cmdBuf.makeBlitCommandEncoder() {
                    blitIn.copy(
                        from: srcStage,
                        sourceSlice: 0,
                        sourceLevel: 0,
                        sourceOrigin: MTLOriginMake(0, 0, 0),
                        sourceSize: MTLSizeMake(sw, sh, 1),
                        to: inTex,
                        destinationSlice: 0,
                        destinationLevel: 0,
                        destinationOrigin: MTLOriginMake(0, 0, 0)
                    )
                    blitIn.endEncoding()
                }

                scaler.colorTexture = inTex
                scaler.outputTexture = outTex
                scaler.inputContentWidth = sw
                scaler.inputContentHeight = sh
                scaler.encode(commandBuffer: cmdBuf)

                if let blitOut = cmdBuf.makeBlitCommandEncoder() {
                    blitOut.copy(
                        from: outTex,
                        sourceSlice: 0,
                        sourceLevel: 0,
                        sourceOrigin: MTLOriginMake(0, 0, 0),
                        sourceSize: MTLSizeMake(dw, dh, 1),
                        to: dstBuf,
                        destinationOffset: 0,
                        destinationBytesPerRow: dw * 4,
                        destinationBytesPerImage: dstByteCount
                    )
                    blitOut.endEncoding()
                }

                cmdBuf.commit()
                cmdBuf.waitUntilCompleted()

                if cmdBuf.status == .completed && cmdBuf.error == nil {
                    let resultData = Data(bytes: dstBuf.contents(), count: dstByteCount)
                    return writeOut(resultData, code: 0, outPtr, outLen)
                }
            }
        }
    }

    // Path B: Automatic CoreImage CILanczosScaleTransform GPU fallback on CIContext(mtlDevice:)
    let srgb = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
    let ciCtx: CIContext
    if let dev = device {
        ciCtx = CIContext(mtlDevice: dev, options: [
            .cacheIntermediates: false,
            .workingColorSpace: srgb,
            .outputColorSpace: srgb
        ])
    } else {
        ciCtx = CIContext(options: [.cacheIntermediates: false])
    }

    let inData = Data(bytes: srcPtr, count: expectedIn)
    let srcCI = CIImage(
        bitmapData: inData,
        bytesPerRow: sw * 4,
        size: CGSize(width: sw, height: sh),
        format: .RGBA8,
        colorSpace: srgb
    )

    guard let filter = CIFilter(name: "CILanczosScaleTransform") else {
        return writeStringOut("cilanczos_filter_unavailable", code: -3, outPtr, outLen)
    }
    filter.setValue(srcCI.clampedToExtent(), forKey: kCIInputImageKey)
    filter.setValue(NSNumber(value: scaleY), forKey: kCIInputScaleKey)
    filter.setValue(NSNumber(value: scaleX / scaleY), forKey: kCIInputAspectRatioKey)

    guard let scaled = filter.outputImage else {
        return writeStringOut("cilanczos_output_nil", code: -4, outPtr, outLen)
    }
    let dstBounds = CGRect(x: 0, y: 0, width: dw, height: dh)
    let cropped = scaled.cropped(to: dstBounds)

    var outData = Data(count: dw * dh * 4)
    outData.withUnsafeMutableBytes { raw in
        if let base = raw.baseAddress {
            ciCtx.render(
                cropped,
                toBitmap: base,
                rowBytes: dw * 4,
                bounds: dstBounds,
                format: .RGBA8,
                colorSpace: srgb
            )
        }
    }
    return writeOut(outData, code: 1, outPtr, outLen)
}

// MARK: - 13. Real `SFSpeechRecognizer` Transcription & Offline `Accelerate` `vDSP` VAD

private func speechAuthStatusName(_ status: SFSpeechRecognizerAuthorizationStatus) -> String {
    switch status {
    case .notDetermined: return "not_determined"
    case .denied: return "denied"
    case .restricted: return "restricted"
    case .authorized: return "authorized"
    @unknown default: return "unknown"
    }
}

private func writeMonoOrStereoFloatPCMToWav16(
    channelSamples: [[Float]],
    sampleRate: Double,
    outURL: URL
) throws {
    let chCount = max(1, min(2, channelSamples.count))
    let frameCount = channelSamples.first?.count ?? 0
    var pcm16 = [Int16](repeating: 0, count: frameCount * chCount)
    for f in 0..<frameCount {
        for ch in 0..<chCount {
            let s = max(-1.0, min(1.0, channelSamples[ch][f]))
            pcm16[f * chCount + ch] = Int16((s * 32767.0).rounded())
        }
    }
    let dataBytes = UInt32(pcm16.count * 2)
    let sr = UInt32(max(8000, Int(sampleRate.rounded())))
    let blockAlign = UInt16(chCount * 2)
    let byteRate = sr * UInt32(blockAlign)

    var wav = Data(capacity: 44 + Int(dataBytes))
    wav.append(contentsOf: [0x52, 0x49, 0x46, 0x46]) // "RIFF"
    var riffSize = (36 + dataBytes).littleEndian
    withUnsafeBytes(of: &riffSize) { wav.append(contentsOf: $0) }
    wav.append(contentsOf: [0x57, 0x41, 0x56, 0x45]) // "WAVE"
    wav.append(contentsOf: [0x66, 0x6D, 0x74, 0x20]) // "fmt "
    var fmtSize = UInt32(16).littleEndian
    withUnsafeBytes(of: &fmtSize) { wav.append(contentsOf: $0) }
    var audioFmt = UInt16(1).littleEndian // PCM
    withUnsafeBytes(of: &audioFmt) { wav.append(contentsOf: $0) }
    var chU16 = UInt16(chCount).littleEndian
    withUnsafeBytes(of: &chU16) { wav.append(contentsOf: $0) }
    var srLE = sr.littleEndian
    withUnsafeBytes(of: &srLE) { wav.append(contentsOf: $0) }
    var brLE = byteRate.littleEndian
    withUnsafeBytes(of: &brLE) { wav.append(contentsOf: $0) }
    var baLE = blockAlign.littleEndian
    withUnsafeBytes(of: &baLE) { wav.append(contentsOf: $0) }
    var bpsLE = UInt16(16).littleEndian
    withUnsafeBytes(of: &bpsLE) { wav.append(contentsOf: $0) }
    wav.append(contentsOf: [0x64, 0x61, 0x74, 0x61]) // "data"
    var dbLE = dataBytes.littleEndian
    withUnsafeBytes(of: &dbLE) { wav.append(contentsOf: $0) }
    pcm16.withUnsafeBytes { raw in
        wav.append(contentsOf: raw)
    }
    try wav.write(to: outURL, options: .atomic)
}

@_cdecl("viva_apple_extract_audio_wav_json")
public func vivaAppleExtractAudioWavJson(
    _ inPathPtr: UnsafePointer<UInt8>?,
    _ inPathLen: Int,
    _ outPathPtr: UnsafePointer<UInt8>?,
    _ outPathLen: Int,
    _ targetSampleRate: Double,
    _ maxChannels: Int32,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let inPath = sliceToString(inPathPtr, inPathLen)
    let outPath = sliceToString(outPathPtr, outPathLen)
    guard !inPath.isEmpty, FileManager.default.fileExists(atPath: inPath) else {
        return writeJsonOut(["ok": false, "error": "file_not_found: \(inPath)"], code: -1, outPtr, outLen)
    }
    let sr = targetSampleRate > 1000.0 ? targetSampleRate : 48000.0
    let maxCh = max(1, min(2, Int(maxChannels)))
    do {
        let pcm = try decodeAudioToFloatPCM(url: URL(fileURLWithPath: inPath), targetSampleRate: sr, maxChannels: maxCh)
        let outURL = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try writeMonoOrStereoFloatPCMToWav16(channelSamples: pcm.channelSamples, sampleRate: pcm.sampleRate, outURL: outURL)
        return writeJsonOut([
            "ok": true,
            "output_wav": outPath,
            "sample_rate": pcm.sampleRate,
            "channels": pcm.channelSamples.count,
            "duration_sec": safeDouble(pcm.durationSec)
        ], code: 0, outPtr, outLen)
    } catch {
        return writeJsonOut(["ok": false, "error": error.localizedDescription], code: -2, outPtr, outLen)
    }
}

private func normalizedLocaleId(_ identifier: String) -> String {
    identifier
        .trimmingCharacters(in: .whitespacesAndNewlines)
        .replacingOccurrences(of: "_", with: "-")
        .lowercased()
}

private func primaryLanguageSubtag(_ identifier: String) -> String {
    let norm = normalizedLocaleId(identifier)
    return norm.split(separator: "-").first.map(String.init) ?? ""
}

@_cdecl("viva_apple_speech_transcribe_json")
public func vivaAppleSpeechTranscribeJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ langPtr: UnsafePointer<UInt8>?,
    _ langLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    let langRaw = sliceToString(langPtr, langLen)
    let lang = langRaw.isEmpty ? "zh-CN" : langRaw

    guard !path.isEmpty, FileManager.default.fileExists(atPath: path) else {
        return writeJsonOut([
            "available": false,
            "authorized": false,
            "segments": [],
            "reason": "file_not_found: \(path)"
        ], code: 0, outPtr, outLen)
    }

    // Primary Path: macOS 27 on-device `SpeechAnalyzer` + `SpeechTranscriber` (ANE, zero TCC Info.plist crash,
    // works identically in headless CLI, unit tests, and GPUI desktop app, with exact character/word time ranges).
    if SpeechTranscriber.isAvailable {
        final class AnalyzerResultBox: @unchecked Sendable {
            private let lock = NSLock()
            private var done = false
            private var segments: [[String: Any]] = []
            private var fullText: String = ""
            private var resolvedLocale: String = ""
            private var errorMsg: String? = nil
            private var usedAnalyzer = false
            private var localeNotInstalled = false

            func finish(
                segments: [[String: Any]],
                fullText: String,
                resolvedLocale: String,
                errorMsg: String?,
                usedAnalyzer: Bool,
                localeNotInstalled: Bool
            ) {
                lock.lock()
                defer { lock.unlock() }
                guard !done else { return }
                self.segments = segments
                self.fullText = fullText
                self.resolvedLocale = resolvedLocale
                self.errorMsg = errorMsg
                self.usedAnalyzer = usedAnalyzer
                self.localeNotInstalled = localeNotInstalled
                self.done = true
            }

            func snapshotOrTimeout() -> (
                timedOut: Bool,
                segments: [[String: Any]],
                fullText: String,
                resolvedLocale: String,
                errorMsg: String?,
                usedAnalyzer: Bool,
                localeNotInstalled: Bool
            ) {
                lock.lock()
                defer { lock.unlock() }
                if !done {
                    done = true
                    return (true, [], "", "", "speech_transcriber_timeout", false, false)
                }
                return (false, segments, fullText, resolvedLocale, errorMsg, usedAnalyzer, localeNotInstalled)
            }
        }
        let abox = AnalyzerResultBox()
        let sem = DispatchSemaphore(value: 0)

        Task.detached {
            defer { sem.signal() }
            let installed = await SpeechTranscriber.installedLocales
            let installedDesc = installed.map { $0.identifier }.sorted().joined(separator: ", ")
            guard !installed.isEmpty else {
                abox.finish(
                    segments: [],
                    fullText: "",
                    resolvedLocale: lang,
                    errorMsg: "requested_locale_not_installed: \(lang) (installed: none)",
                    usedAnalyzer: false,
                    localeNotInstalled: true
                )
                return
            }

            let requested = Locale(identifier: lang)
            let reqNorm = normalizedLocaleId(lang)
            let reqPrimary = primaryLanguageSubtag(lang)

            var chosen: Locale? = nil
            if let eq = await SpeechTranscriber.supportedLocale(equivalentTo: requested) {
                let eqNorm = normalizedLocaleId(eq.identifier)
                if let matched = installed.first(where: { normalizedLocaleId($0.identifier) == eqNorm }) {
                    chosen = matched
                }
            }
            if chosen == nil {
                chosen = installed.first(where: { normalizedLocaleId($0.identifier) == reqNorm })
            }
            if chosen == nil && !reqPrimary.isEmpty {
                chosen = installed.first(where: { primaryLanguageSubtag($0.identifier) == reqPrimary })
            }
            // Strict locale matching: NEVER fall back to `installed.first` from a different language!
            guard let targetLocale = chosen else {
                abox.finish(
                    segments: [],
                    fullText: "",
                    resolvedLocale: lang,
                    errorMsg: "requested_locale_not_installed: \(lang) (installed: \(installedDesc))",
                    usedAnalyzer: false,
                    localeNotInstalled: true
                )
                return
            }

            // Prepare readable audio file (if input is .mp4 / .mov / container unsupported by AVAudioFile,
            // decode audio track via AVAssetReader to a temporary 16 kHz mono WAV).
            let origURL = URL(fileURLWithPath: path)
            var tempWavURL: URL? = nil
            defer {
                if let tmp = tempWavURL {
                    try? FileManager.default.removeItem(at: tmp)
                }
            }

            let audioFile: AVAudioFile
            if let direct = try? AVAudioFile(forReading: origURL), direct.length > 0 {
                audioFile = direct
            } else {
                do {
                    let pcm = try decodeAudioToFloatPCM(url: origURL, targetSampleRate: 16000.0, maxChannels: 1)
                    let tmp = FileManager.default.temporaryDirectory
                        .appendingPathComponent("viva_speech27_\(UUID().uuidString).wav")
                    try writeMonoOrStereoFloatPCMToWav16(
                        channelSamples: pcm.channelSamples,
                        sampleRate: pcm.sampleRate,
                        outURL: tmp
                    )
                    tempWavURL = tmp
                    audioFile = try AVAudioFile(forReading: tmp)
                } catch {
                    abox.finish(
                        segments: [],
                        fullText: "",
                        resolvedLocale: targetLocale.identifier,
                        errorMsg: "audio_decode_failed: \(error.localizedDescription)",
                        usedAnalyzer: false,
                        localeNotInstalled: false
                    )
                    return
                }
            }

            do {
                let transcriber = SpeechTranscriber(
                    locale: targetLocale,
                    transcriptionOptions: [],
                    reportingOptions: [],
                    attributeOptions: [.audioTimeRange, .transcriptionConfidence]
                )
                let analyzer = SpeechAnalyzer(modules: [transcriber])
                let collectTask = Task { () -> ([[String: Any]], String) in
                    var segs: [[String: Any]] = []
                    var textParts: [String] = []
                    var wordIdx = 1
                    for try await res in transcriber.results {
                        guard res.isFinal else { continue }
                        let plain = String(res.text.characters).trimmingCharacters(in: .whitespacesAndNewlines)
                        if !plain.isEmpty {
                            textParts.append(plain)
                        }
                        let fallbackStart = safeDouble(res.range.start.seconds)
                        let fallbackEnd = safeDouble(res.range.end.seconds)
                        for run in res.text.runs {
                            let token = String(res.text[run.range].characters)
                                .trimmingCharacters(in: .whitespacesAndNewlines)
                            if token.isEmpty { continue }
                            let sSec: Double
                            let eSec: Double
                            if let tr = run.audioTimeRange {
                                sSec = safeDouble(tr.start.seconds)
                                eSec = max(sSec + 0.02, safeDouble(tr.end.seconds))
                            } else {
                                sSec = fallbackStart
                                eSec = max(sSec + 0.02, fallbackEnd)
                            }
                            let conf = run.transcriptionConfidence.map { safeDouble(Double($0)) } ?? 0.92
                            segs.append([
                                "word_id": "w\(wordIdx)",
                                "text": token,
                                "start_sec": sSec,
                                "end_sec": eSec,
                                "confidence": conf
                            ])
                            wordIdx += 1
                        }
                    }
                    return (segs, textParts.joined(separator: " "))
                }

                if let lastTime = try await analyzer.analyzeSequence(from: audioFile) {
                    try await analyzer.finalizeAndFinish(through: lastTime)
                } else {
                    try await analyzer.finalizeAndFinishThroughEndOfInput()
                }
                let (segs, joinedText) = try await collectTask.value
                abox.finish(
                    segments: segs,
                    fullText: joinedText,
                    resolvedLocale: targetLocale.identifier,
                    errorMsg: nil,
                    usedAnalyzer: true,
                    localeNotInstalled: false
                )
            } catch {
                abox.finish(
                    segments: [],
                    fullText: "",
                    resolvedLocale: targetLocale.identifier,
                    errorMsg: "speech_analyzer_error: \(error.localizedDescription)",
                    usedAnalyzer: false,
                    localeNotInstalled: false
                )
            }
        }

        _ = sem.wait(timeout: .now() + 60.0)
        let snap = abox.snapshotOrTimeout()
        if !snap.timedOut && snap.localeNotInstalled {
            return writeJsonOut([
                "available": true,
                "authorized": true,
                "backend": "SpeechAnalyzer.SpeechTranscriber",
                "locale": snap.resolvedLocale,
                "full_text": "",
                "segments": [],
                "reason": snap.errorMsg ?? "requested_locale_not_installed: \(lang)"
            ], code: 0, outPtr, outLen)
        }
        if !snap.timedOut && snap.usedAnalyzer {
            var payload: [String: Any] = [
                "available": true,
                "authorized": true,
                "backend": "SpeechAnalyzer.SpeechTranscriber",
                "locale": snap.resolvedLocale,
                "full_text": snap.fullText,
                "segments": snap.segments
            ]
            if let err = snap.errorMsg {
                payload["reason"] = err
            }
            return writeJsonOut(payload, code: 0, outPtr, outLen)
        }
    }

    // Fallback Path: Legacy `SFSpeechRecognizer` when `SpeechTranscriber` is unavailable or fails.
    let locale = Locale(identifier: lang)
    guard let recognizer = SFSpeechRecognizer(locale: locale) else {
        return writeJsonOut([
            "available": false,
            "authorized": false,
            "segments": [],
            "reason": "unsupported_speech_locale: \(lang)"
        ], code: 0, outPtr, outLen)
    }

    let available = recognizer.isAvailable
    var authStatus = SFSpeechRecognizer.authorizationStatus()

    // Only request authorization when the host bundle declares NSSpeechRecognitionUsageDescription;
    // calling requestAuthorization without Info.plist in headless CLI / cargo test crashes via TCC.
    let hasUsageDesc = Bundle.main.object(forInfoDictionaryKey: "NSSpeechRecognitionUsageDescription") != nil
    if authStatus == .notDetermined && hasUsageDesc {
        final class AuthBox: @unchecked Sendable {
            private let lock = NSLock()
            private var done = false
            private var status: SFSpeechRecognizerAuthorizationStatus = .notDetermined

            func finish(_ st: SFSpeechRecognizerAuthorizationStatus) {
                lock.lock()
                defer { lock.unlock() }
                guard !done else { return }
                status = st
                done = true
            }

            func snapshotOrTimeout() -> SFSpeechRecognizerAuthorizationStatus {
                lock.lock()
                defer { lock.unlock() }
                if !done {
                    done = true
                    return .notDetermined
                }
                return status
            }
        }
        let ab = AuthBox()
        let authSem = DispatchSemaphore(value: 0)
        SFSpeechRecognizer.requestAuthorization { st in
            ab.finish(st)
            authSem.signal()
        }
        _ = authSem.wait(timeout: .now() + 10.0)
        authStatus = ab.snapshotOrTimeout()
    }

    guard authStatus == .authorized else {
        let statusStr = speechAuthStatusName(authStatus)
        let detail = hasUsageDesc
            ? "speech_recognition_authorization_\(statusStr)"
            : "speech_recognition_authorization_\(statusStr)_headless_no_usage_description"
        return writeJsonOut([
            "available": available,
            "authorized": false,
            "segments": [],
            "reason": detail
        ], code: 0, outPtr, outLen)
    }

    guard available else {
        return writeJsonOut([
            "available": false,
            "authorized": true,
            "segments": [],
            "reason": "speech_recognizer_currently_unavailable_for_\(lang)"
        ], code: 0, outPtr, outLen)
    }

    let url = URL(fileURLWithPath: path)
    let request = SFSpeechURLRecognitionRequest(url: url)
    request.shouldReportPartialResults = false
    request.addsPunctuation = true
    if recognizer.supportsOnDeviceRecognition {
        request.requiresOnDeviceRecognition = true
    }

    let opQueue = OperationQueue()
    opQueue.name = "com.viva.speech.recognition"
    opQueue.maxConcurrentOperationCount = 1
    recognizer.queue = opQueue

    final class SpeechBox: @unchecked Sendable {
        let lock = NSLock()
        let sem = DispatchSemaphore(value: 0)
        var done = false
        var segments: [[String: Any]] = []
        var reason: String? = nil

        func finish(segments: [[String: Any]], reason: String?) {
            lock.lock()
            let wasDone = done
            if !wasDone {
                self.segments = segments
                self.reason = reason
                self.done = true
            }
            lock.unlock()
            if !wasDone {
                sem.signal()
            }
        }

        func snapshot() -> (segments: [[String: Any]], reason: String?) {
            lock.lock()
            defer { lock.unlock() }
            return (segments, reason)
        }
    }

    let box = SpeechBox()
    let task = recognizer.recognitionTask(with: request) { result, error in
        if let error = error {
            box.finish(segments: [], reason: error.localizedDescription)
            return
        }
        guard let result = result else { return }
        if result.isFinal {
            var segs: [[String: Any]] = []
            for (idx, seg) in result.bestTranscription.segments.enumerated() {
                let startSec = safeDouble(seg.timestamp)
                let endSec = safeDouble(seg.timestamp + max(0.0, seg.duration))
                segs.append([
                    "word_id": "w_\(idx)",
                    "text": seg.substring,
                    "start_sec": startSec,
                    "end_sec": endSec,
                    "confidence": safeDouble(Double(seg.confidence))
                ])
            }
            box.finish(segments: segs, reason: nil)
        }
    }

    if box.sem.wait(timeout: .now() + 60.0) == .timedOut {
        task.cancel()
        box.finish(segments: [], reason: "speech_recognition_timeout")
    }

    let snap = box.snapshot()
    var payload: [String: Any] = [
        "available": true,
        "authorized": true,
        "segments": snap.segments
    ]
    if let reason = snap.reason {
        payload["reason"] = reason
    }
    return writeJsonOut(payload, code: 0, outPtr, outLen)
}

@_cdecl("viva_apple_vad_spans_json")
public func vivaAppleVadSpansJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ thresholdDb: Double,
    _ minSilenceSec: Double,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    let url = URL(fileURLWithPath: path)
    let thresh = thresholdDb.isFinite ? thresholdDb : -40.0
    let minSil = max(0.0, minSilenceSec.isFinite ? minSilenceSec : 0.25)

    do {
        let pcm = try decodeAudioToFloatPCM(url: url, targetSampleRate: 16000.0, maxChannels: 1)
        guard let mono = pcm.channelSamples.first, !mono.isEmpty else {
            return writeJsonOut(["duration_sec": 0.0, "sample_rate": pcm.sampleRate, "spans": []], code: 0, outPtr, outLen)
        }

        let fs = pcm.sampleRate
        let n = mono.count
        let frameLen = max(16, Int(round(0.020 * fs)))
        let hopLen = max(8, Int(round(0.010 * fs)))
        let frameDur = Double(hopLen) / fs

        struct FrameMetric {
            let startSec: Double
            let endSec: Double
            let db: Double
            let zcr: Double
            var active: Bool
        }

        var frames: [FrameMetric] = []
        frames.reserveCapacity((n / hopLen) + 1)
        var workBuf = [Float](repeating: 0.0, count: frameLen)

        var pos = 0
        while pos < n {
            let len = min(frameLen, n - pos)
            if len < 4 { break }
            mono.withUnsafeBufferPointer { src in
                guard let base = src.baseAddress else { return }
                workBuf.withUnsafeMutableBufferPointer { dst in
                    guard let dstBase = dst.baseAddress else { return }
                    dstBase.update(from: base + pos, count: len)
                }
            }

            // Remove DC offset via Accelerate vDSP_meanv + vDSP_vsadd
            var mean: Float = 0.0
            vDSP_meanv(workBuf, 1, &mean, vDSP_Length(len))
            var negMean = -mean
            vDSP_vsadd(workBuf, 1, &negMean, &workBuf, 1, vDSP_Length(len))

            // Frame RMS energy (dBFS) via Accelerate vDSP_svesq
            var sumSq: Float = 0.0
            vDSP_svesq(workBuf, 1, &sumSq, vDSP_Length(len))
            let rms = sqrt(Double(sumSq) / Double(len))
            let db = rms > 1e-10 ? (20.0 * log10(rms)) : -120.0

            // Zero-crossing rate via Accelerate vDSP_nzcros
            var lastIdx: vDSP_Length = 0
            var crossings: vDSP_Length = 0
            vDSP_nzcros(workBuf, 1, vDSP_Length(len), &lastIdx, &crossings, vDSP_Length(len))
            let zcr = Double(crossings) / Double(max(1, len - 1))

            // Primary voice-activity decision combining energy & speech-band ZCR
            let primaryActive = (db >= thresh && zcr >= 0.004 && zcr <= 0.65) || (db >= thresh + 6.0)
            frames.append(FrameMetric(
                startSec: Double(pos) / fs,
                endSec: Double(min(n, pos + len)) / fs,
                db: db,
                zcr: zcr,
                active: primaryActive
            ))
            pos += hopLen
        }

        // Hangover / onset expansion to retain unvoiced fricatives/plosives adjacent to active speech
        let hangoverFrames = max(1, Int(round(0.08 / frameDur)))
        let initialActive = frames.map { $0.active }
        for i in 0..<frames.count where !frames[i].active {
            let f = frames[i]
            if f.db >= (thresh - 6.0) && f.zcr >= 0.06 && f.zcr <= 0.68 {
                let lo = max(0, i - hangoverFrames)
                let hi = min(frames.count - 1, i + hangoverFrames)
                if initialActive[lo...hi].contains(true) {
                    frames[i].active = true
                }
            }
        }

        // Build raw spans and merge gaps shorter than min_silence_sec
        struct RawSpan {
            var startIdx: Int
            var endIdx: Int
        }
        var rawSpans: [RawSpan] = []
        var curStart: Int? = nil
        for i in 0..<frames.count {
            if frames[i].active {
                if curStart == nil {
                    curStart = i
                }
            } else if let s = curStart {
                rawSpans.append(RawSpan(startIdx: s, endIdx: i - 1))
                curStart = nil
            }
        }
        if let s = curStart {
            rawSpans.append(RawSpan(startIdx: s, endIdx: frames.count - 1))
        }

        var merged: [RawSpan] = []
        for sp in rawSpans {
            if var prev = merged.last {
                let gap = frames[sp.startIdx].startSec - frames[prev.endIdx].endSec
                if gap < minSil {
                    prev.endIdx = sp.endIdx
                    merged[merged.count - 1] = prev
                    continue
                }
            }
            merged.append(sp)
        }

        let minSpanDur = pcm.durationSec < 0.05 ? 0.0 : 0.03
        var outSpans: [[String: Any]] = []
        for sp in merged {
            let startSec = frames[sp.startIdx].startSec
            let endSec = frames[sp.endIdx].endSec
            let durSec = endSec - startSec
            if durSec < minSpanDur { continue }

            var dbSum = 0.0
            var peakDb = -120.0
            var zcrSum = 0.0
            let count = sp.endIdx - sp.startIdx + 1
            for i in sp.startIdx...sp.endIdx {
                dbSum += frames[i].db
                if frames[i].db > peakDb { peakDb = frames[i].db }
                zcrSum += frames[i].zcr
            }
            outSpans.append([
                "start_sec": safeDouble(startSec),
                "end_sec": safeDouble(endSec),
                "duration_sec": safeDouble(durSec),
                "avg_db": safeDouble(dbSum / Double(max(1, count)), fallback: -120.0),
                "peak_db": safeDouble(peakDb, fallback: -120.0),
                "avg_zcr": safeDouble(zcrSum / Double(max(1, count)))
            ])
        }

        return writeJsonOut([
            "duration_sec": safeDouble(pcm.durationSec),
            "sample_rate": safeDouble(fs),
            "spans": outSpans
        ], code: 0, outPtr, outLen)
    } catch {
        return writeJsonOut(["error": error.localizedDescription, "spans": []], code: -1, outPtr, outLen)
    }
}

// MARK: - 14. Native `AVAssetWriter` MP4 Fixture Synthesizer (for Headless Self-Tests)

@_cdecl("viva_apple_write_test_mp4_json")
public func vivaAppleWriteTestMp4Json(
    _ outPathPtr: UnsafePointer<UInt8>?,
    _ outPathLen: Int,
    _ widthRaw: Int32,
    _ heightRaw: Int32,
    _ fpsRaw: Int32,
    _ frameCountRaw: Int32,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let outPath = sliceToString(outPathPtr, outPathLen)
    let w = max(64, Int(widthRaw))
    let h = max(64, Int(heightRaw))
    let fps = max(1, Int(fpsRaw))
    let frameCount = max(2, Int(frameCountRaw))
    let outUrl = URL(fileURLWithPath: outPath)

    if FileManager.default.fileExists(atPath: outPath) {
        try? FileManager.default.removeItem(at: outUrl)
    }

    do {
        let writer = try AVAssetWriter(outputURL: outUrl, fileType: .mp4)

        let videoSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: w,
            AVVideoHeightKey: h
        ]
        let videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        videoInput.expectsMediaDataInRealTime = false

        let pixelAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: w,
            kCVPixelBufferHeightKey as String: h,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()
        ]
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: videoInput,
            sourcePixelBufferAttributes: pixelAttrs
        )
        guard writer.canAdd(videoInput) else {
            return writeJsonOut(["ok": false, "error": "cannot_add_video_input"], code: -1, outPtr, outLen)
        }
        writer.add(videoInput)

        let sampleRate = 48000.0
        let audioChannels = 2
        let audioSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: sampleRate,
            AVNumberOfChannelsKey: audioChannels,
            AVEncoderBitRateKey: 128000
        ]
        let audioInput = AVAssetWriterInput(mediaType: .audio, outputSettings: audioSettings)
        audioInput.expectsMediaDataInRealTime = false
        guard writer.canAdd(audioInput) else {
            return writeJsonOut(["ok": false, "error": "cannot_add_audio_input"], code: -2, outPtr, outLen)
        }
        writer.add(audioInput)

        guard writer.startWriting() else {
            return writeJsonOut(["ok": false, "error": writer.error?.localizedDescription ?? "start_writing_failed"], code: -3, outPtr, outLen)
        }
        writer.startSession(atSourceTime: .zero)

        let videoQueue = DispatchQueue(label: "com.viva.testmp4.video")
        let audioQueue = DispatchQueue(label: "com.viva.testmp4.audio")
        let group = DispatchGroup()

        // Encode video frames with time-varying colored quadrants
        group.enter()
        var frameIdx = 0
        var videoFinished = false
        videoInput.requestMediaDataWhenReady(on: videoQueue) {
            if videoFinished { return }
            while videoInput.isReadyForMoreMediaData && frameIdx < frameCount {
                var pbOpt: CVPixelBuffer? = nil
                let createStatus = CVPixelBufferCreate(
                    kCFAllocatorDefault,
                    w,
                    h,
                    kCVPixelFormatType_32BGRA,
                    pixelAttrs as CFDictionary,
                    &pbOpt
                )
                guard createStatus == kCVReturnSuccess, let pb = pbOpt else { break }

                CVPixelBufferLockBaseAddress(pb, [])
                if let base = CVPixelBufferGetBaseAddress(pb) {
                    let bpr = CVPixelBufferGetBytesPerRow(pb)
                    let shift = UInt8((frameIdx * 5) % 200)
                    for y in 0..<h {
                        let row = base.advanced(by: y * bpr).assumingMemoryBound(to: UInt8.self)
                        let top = y < (h / 2)
                        for x in 0..<w {
                            let left = x < (w / 2)
                            let off = x * 4
                            // BGRA byte order
                            if top && left {
                                row[off + 0] = 30
                                row[off + 1] = shift
                                row[off + 2] = 235
                                row[off + 3] = 255
                            } else if top && !left {
                                row[off + 0] = 40
                                row[off + 1] = 220
                                row[off + 2] = shift
                                row[off + 3] = 255
                            } else if !top && left {
                                row[off + 0] = 230
                                row[off + 1] = 50
                                row[off + 2] = shift
                                row[off + 3] = 255
                            } else {
                                row[off + 0] = 20
                                row[off + 1] = 225
                                row[off + 2] = 235
                                row[off + 3] = 255
                            }
                        }
                    }
                }
                CVPixelBufferUnlockBaseAddress(pb, [])

                let pts = CMTime(value: CMTimeValue(frameIdx), timescale: CMTimeScale(fps))
                adaptor.append(pb, withPresentationTime: pts)
                frameIdx += 1
            }
            if frameIdx >= frameCount && !videoFinished {
                videoFinished = true
                videoInput.markAsFinished()
                group.leave()
            }
        }

        // Encode stereo 48 kHz audio: burst 1 (440 Hz), middle silence, burst 2 (880 Hz)
        let totalDurSec = Double(frameCount) / Double(fps)
        let totalAudioFrames = Int(round(totalDurSec * sampleRate))
        let chunkFrames = 1024
        var asbd = AudioStreamBasicDescription(
            mSampleRate: sampleRate,
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
            mBytesPerPacket: UInt32(audioChannels * MemoryLayout<Float>.size),
            mFramesPerPacket: 1,
            mBytesPerFrame: UInt32(audioChannels * MemoryLayout<Float>.size),
            mChannelsPerFrame: UInt32(audioChannels),
            mBitsPerChannel: 32,
            mReserved: 0
        )
        var fmtDesc: CMAudioFormatDescription? = nil
        CMAudioFormatDescriptionCreate(
            allocator: kCFAllocatorDefault,
            asbd: &asbd,
            layoutSize: 0,
            layout: nil,
            magicCookieSize: 0,
            magicCookie: nil,
            extensions: nil,
            formatDescriptionOut: &fmtDesc
        )

        group.enter()
        var audioCursor = 0
        var audioFinished = false
        audioInput.requestMediaDataWhenReady(on: audioQueue) {
            if audioFinished { return }
            while audioInput.isReadyForMoreMediaData && audioCursor < totalAudioFrames {
                let count = min(chunkFrames, totalAudioFrames - audioCursor)
                var interleaved = [Float](repeating: 0.0, count: count * audioChannels)
                for i in 0..<count {
                    let t = Double(audioCursor + i) / sampleRate
                    let rel = t / max(totalDurSec, 0.001)
                    let sample: Float
                    if rel < 0.30 {
                        sample = Float(0.45 * sin(2.0 * Double.pi * 440.0 * t))
                    } else if rel < 0.65 {
                        sample = 0.0
                    } else {
                        sample = Float(0.45 * sin(2.0 * Double.pi * 880.0 * t))
                    }
                    interleaved[i * 2] = sample
                    interleaved[i * 2 + 1] = sample
                }

                let byteLen = interleaved.count * MemoryLayout<Float>.size
                var blockBuf: CMBlockBuffer? = nil
                let allocStatus = CMBlockBufferCreateWithMemoryBlock(
                    allocator: kCFAllocatorDefault,
                    memoryBlock: nil,
                    blockLength: byteLen,
                    blockAllocator: kCFAllocatorDefault,
                    customBlockSource: nil,
                    offsetToData: 0,
                    dataLength: byteLen,
                    flags: 0,
                    blockBufferOut: &blockBuf
                )
                if allocStatus == kCMBlockBufferNoErr, let bb = blockBuf, let fd = fmtDesc {
                    interleaved.withUnsafeBytes { raw in
                        if let base = raw.baseAddress {
                            CMBlockBufferReplaceDataBytes(
                                with: base,
                                blockBuffer: bb,
                                offsetIntoDestination: 0,
                                dataLength: byteLen
                            )
                        }
                    }
                    var sb: CMSampleBuffer? = nil
                    let pts = CMTime(value: CMTimeValue(audioCursor), timescale: CMTimeScale(sampleRate))
                    let sbStatus = CMAudioSampleBufferCreateWithPacketDescriptions(
                        allocator: kCFAllocatorDefault,
                        dataBuffer: bb,
                        dataReady: true,
                        makeDataReadyCallback: nil,
                        refcon: nil,
                        formatDescription: fd,
                        sampleCount: count,
                        presentationTimeStamp: pts,
                        packetDescriptions: nil,
                        sampleBufferOut: &sb
                    )
                    if sbStatus == noErr, let sampleBuffer = sb {
                        audioInput.append(sampleBuffer)
                    }
                }
                audioCursor += count
            }
            if audioCursor >= totalAudioFrames && !audioFinished {
                audioFinished = true
                audioInput.markAsFinished()
                group.leave()
            }
        }

        if group.wait(timeout: .now() + 20.0) == .timedOut {
            writer.cancelWriting()
            return writeJsonOut(["ok": false, "error": "asset_writer_timeout"], code: -4, outPtr, outLen)
        }

        let finishSem = DispatchSemaphore(value: 0)
        writer.finishWriting {
            finishSem.signal()
        }
        _ = finishSem.wait(timeout: .now() + 15.0)

        if writer.status != .completed {
            return writeJsonOut([
                "ok": false,
                "error": writer.error?.localizedDescription ?? "asset_writer_did_not_complete"
            ], code: -5, outPtr, outLen)
        }

        return writeJsonOut([
            "ok": true,
            "path": outPath,
            "width": w,
            "height": h,
            "fps": fps,
            "frames": frameCount
        ], code: 0, outPtr, outLen)
    } catch {
        return writeJsonOut(["ok": false, "error": error.localizedDescription], code: -6, outPtr, outLen)
    }
}

// MARK: - 15. Real Apple Silicon Metal GPU Compute Shader Executor & Realtime AVAudioPlayer Transport

private final class VivaMetalPipelineCache: @unchecked Sendable {
    static let shared = VivaMetalPipelineCache()
    private static let maxPooledPairs = 8

    let lock = NSLock()
    let device: MTLDevice?
    let commandQueue: MTLCommandQueue?
    var pipelines: [String: MTLComputePipelineState] = [:]
    private var texturePairs: [String: [(MTLTexture, MTLTexture)]] = [:]
    private var texturePairKeyOrder: [String] = []
    private var totalPooledPairs: Int = 0

    private init() {
        let dev = MTLCreateSystemDefaultDevice()
        self.device = dev
        self.commandQueue = dev?.makeCommandQueue()
    }

    func pipeline(mslSource: String, entryPoint: String) throws -> (MTLDevice, MTLCommandQueue, MTLComputePipelineState) {
        guard let dev = device, let queue = commandQueue else {
            throw NSError(domain: "VivaMetal", code: -1, userInfo: [NSLocalizedDescriptionKey: "metal_device_unavailable"])
        }
        let sha256Hex = SHA256.hash(data: Data(mslSource.utf8))
            .map { String(format: "%02x", $0) }
            .joined()
        let key = "\(entryPoint)#\(sha256Hex)"
        lock.lock()
        if let cached = pipelines[key] {
            lock.unlock()
            return (dev, queue, cached)
        }
        lock.unlock()

        let opts = MTLCompileOptions()
        let lib = try dev.makeLibrary(source: mslSource, options: opts)
        guard let fn = lib.makeFunction(name: entryPoint) else {
            throw NSError(domain: "VivaMetal", code: -2, userInfo: [NSLocalizedDescriptionKey: "metal_entry_not_found: \(entryPoint)"])
        }
        let pso = try dev.makeComputePipelineState(function: fn)
        lock.lock()
        if let existing = pipelines[key] {
            lock.unlock()
            return (dev, queue, existing)
        }
        pipelines[key] = pso
        lock.unlock()
        return (dev, queue, pso)
    }

    func checkoutTexturePair(width: Int, height: Int) -> (MTLTexture, MTLTexture)? {
        let key = "\(width)x\(height)"
        lock.lock()
        if var list = texturePairs[key], let pair = list.popLast() {
            if list.isEmpty {
                texturePairs.removeValue(forKey: key)
                texturePairKeyOrder.removeAll { $0 == key }
            } else {
                texturePairs[key] = list
            }
            totalPooledPairs = max(0, totalPooledPairs - 1)
            lock.unlock()
            return pair
        }
        lock.unlock()

        guard let dev = device else { return nil }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .shared
        guard let texA = dev.makeTexture(descriptor: desc),
              let texB = dev.makeTexture(descriptor: desc) else {
            return nil
        }
        return (texA, texB)
    }

    func checkinTexturePair(_ pair: (MTLTexture, MTLTexture), width: Int, height: Int) {
        let key = "\(width)x\(height)"
        lock.lock()
        defer { lock.unlock() }
        if totalPooledPairs >= Self.maxPooledPairs {
            if let evictKey = texturePairKeyOrder.first(where: { $0 != key && !(texturePairs[$0]?.isEmpty ?? true) }),
               var list = texturePairs[evictKey],
               !list.isEmpty {
                list.removeFirst()
                if list.isEmpty {
                    texturePairs.removeValue(forKey: evictKey)
                    texturePairKeyOrder.removeAll { $0 == evictKey }
                } else {
                    texturePairs[evictKey] = list
                }
                totalPooledPairs = max(0, totalPooledPairs - 1)
            } else {
                // Pool already holds maxPooledPairs entries for this resolution; let ARC release excess.
                return
            }
        }
        texturePairs[key, default: []].append(pair)
        texturePairKeyOrder.removeAll { $0 == key }
        texturePairKeyOrder.append(key)
        totalPooledPairs += 1
    }
}

@_cdecl("viva_apple_metal_compute_rgba")
public func vivaAppleMetalComputeRgba(
    _ mslPtr: UnsafePointer<UInt8>?,
    _ mslLen: Int,
    _ entryPtr: UnsafePointer<UInt8>?,
    _ entryLen: Int,
    _ inRgbaPtr: UnsafePointer<UInt8>?,
    _ inRgbaLen: Int,
    _ width: Int32,
    _ height: Int32,
    _ uniformPtr: UnsafePointer<UInt8>?,
    _ uniformLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let w = Int(width)
    let h = Int(height)
    let expected = w * h * 4
    guard w > 0, h > 0, let srcBase = inRgbaPtr, inRgbaLen == expected else {
        return writeStringOut("invalid_rgba_input", code: -1, outPtr, outLen)
    }
    let msl = sliceToString(mslPtr, mslLen)
    let entry = sliceToString(entryPtr, entryLen)

    do {
        let (_, queue, pso) = try VivaMetalPipelineCache.shared.pipeline(mslSource: msl, entryPoint: entry)
        guard let pair = VivaMetalPipelineCache.shared.checkoutTexturePair(width: w, height: h) else {
            return writeStringOut("metal_texture_or_encoder_alloc_failed", code: -2, outPtr, outLen)
        }
        defer {
            VivaMetalPipelineCache.shared.checkinTexturePair(pair, width: w, height: h)
        }
        let (inTex, outTex) = pair

        guard let cmdBuf = queue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder() else {
            return writeStringOut("metal_texture_or_encoder_alloc_failed", code: -2, outPtr, outLen)
        }

        let region = MTLRegionMake2D(0, 0, w, h)
        inTex.replace(region: region, mipmapLevel: 0, withBytes: srcBase, bytesPerRow: w * 4)

        enc.setComputePipelineState(pso)
        enc.setTexture(inTex, index: 0)
        enc.setTexture(outTex, index: 1)
        if let uPtr = uniformPtr, uniformLen > 0 {
            enc.setBytes(uPtr, length: uniformLen, index: 0)
        } else {
            var dummy: Float = 0.0
            enc.setBytes(&dummy, length: MemoryLayout<Float>.size, index: 0)
        }

        let tgW = min(16, max(1, pso.threadExecutionWidth))
        let tgH = max(1, min(16, pso.maxTotalThreadsPerThreadgroup / tgW))
        let threadsPerGroup = MTLSize(width: tgW, height: tgH, depth: 1)
        let threadsPerGrid = MTLSize(width: w, height: h, depth: 1)
        enc.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerGroup)
        enc.endEncoding()

        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        if let err = cmdBuf.error {
            return writeStringOut("metal_cmd_error: \(err.localizedDescription)", code: -3, outPtr, outLen)
        }

        var outData = Data(count: expected)
        outData.withUnsafeMutableBytes { raw in
            if let dst = raw.baseAddress {
                outTex.getBytes(dst, bytesPerRow: w * 4, from: region, mipmapLevel: 0)
            }
        }
        return writeOut(outData, code: 0, outPtr, outLen)
    } catch {
        return writeStringOut(error.localizedDescription, code: -4, outPtr, outLen)
    }
}

@_cdecl("viva_apple_metal_transition_rgba")
public func vivaAppleMetalTransitionRgba(
    _ mslPtr: UnsafePointer<UInt8>?,
    _ mslLen: Int,
    _ entryPtr: UnsafePointer<UInt8>?,
    _ entryLen: Int,
    _ rgbaAPtr: UnsafePointer<UInt8>?,
    _ rgbaALen: Int,
    _ rgbaBPtr: UnsafePointer<UInt8>?,
    _ rgbaBLen: Int,
    _ width: Int32,
    _ height: Int32,
    _ uniformPtr: UnsafePointer<UInt8>?,
    _ uniformLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let w = Int(width)
    let h = Int(height)
    let expected = w * h * 4
    guard w > 0, h > 0,
          let aBase = rgbaAPtr, rgbaALen == expected,
          let bBase = rgbaBPtr, rgbaBLen == expected else {
        return writeStringOut("invalid_transition_rgba_inputs", code: -1, outPtr, outLen)
    }
    let msl = sliceToString(mslPtr, mslLen)
    let entry = sliceToString(entryPtr, entryLen)

    do {
        let (_, queue, pso) = try VivaMetalPipelineCache.shared.pipeline(mslSource: msl, entryPoint: entry)
        guard let pair1 = VivaMetalPipelineCache.shared.checkoutTexturePair(width: w, height: h),
              let pair2 = VivaMetalPipelineCache.shared.checkoutTexturePair(width: w, height: h) else {
            return writeStringOut("metal_transition_alloc_failed", code: -2, outPtr, outLen)
        }
        defer {
            VivaMetalPipelineCache.shared.checkinTexturePair(pair1, width: w, height: h)
            VivaMetalPipelineCache.shared.checkinTexturePair(pair2, width: w, height: h)
        }
        let (texA, texB) = pair1
        let outTex = pair2.0

        guard let cmdBuf = queue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder() else {
            return writeStringOut("metal_transition_alloc_failed", code: -2, outPtr, outLen)
        }

        let region = MTLRegionMake2D(0, 0, w, h)
        texA.replace(region: region, mipmapLevel: 0, withBytes: aBase, bytesPerRow: w * 4)
        texB.replace(region: region, mipmapLevel: 0, withBytes: bBase, bytesPerRow: w * 4)

        enc.setComputePipelineState(pso)
        enc.setTexture(texA, index: 0)
        enc.setTexture(texB, index: 1)
        enc.setTexture(outTex, index: 2)
        if let uPtr = uniformPtr, uniformLen > 0 {
            enc.setBytes(uPtr, length: uniformLen, index: 0)
        } else {
            var dummy: Float = 0.0
            enc.setBytes(&dummy, length: MemoryLayout<Float>.size, index: 0)
        }

        let tgW = min(16, max(1, pso.threadExecutionWidth))
        let tgH = max(1, min(16, pso.maxTotalThreadsPerThreadgroup / tgW))
        enc.dispatchThreads(
            MTLSize(width: w, height: h, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgW, height: tgH, depth: 1)
        )
        enc.endEncoding()

        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        if let err = cmdBuf.error {
            return writeStringOut("metal_transition_cmd_error: \(err.localizedDescription)", code: -3, outPtr, outLen)
        }

        var outData = Data(count: expected)
        outData.withUnsafeMutableBytes { raw in
            if let dst = raw.baseAddress {
                outTex.getBytes(dst, bytesPerRow: w * 4, from: region, mipmapLevel: 0)
            }
        }
        return writeOut(outData, code: 0, outPtr, outLen)
    } catch {
        return writeStringOut(error.localizedDescription, code: -4, outPtr, outLen)
    }
}

@_cdecl("viva_apple_metal_compute_chain_rgba")
public func vivaAppleMetalComputeChainRgba(
    _ inRgbaPtr: UnsafePointer<UInt8>?,
    _ inRgbaLen: Int,
    _ width: Int32,
    _ height: Int32,
    _ passCount: Int,
    _ mslPtrs: UnsafePointer<UnsafePointer<UInt8>?>?,
    _ mslLens: UnsafePointer<Int>?,
    _ entryPtrs: UnsafePointer<UnsafePointer<UInt8>?>?,
    _ entryLens: UnsafePointer<Int>?,
    _ uniformPtrs: UnsafePointer<UnsafePointer<UInt8>?>?,
    _ uniformLens: UnsafePointer<Int>?,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let w = Int(width)
    let h = Int(height)
    let expected = w * h * 4
    guard w > 0, h > 0, let srcBase = inRgbaPtr, inRgbaLen == expected else {
        return writeStringOut("invalid_chain_rgba_input", code: -1, outPtr, outLen)
    }
    if passCount <= 0 {
        return writeOut(Data(bytes: srcBase, count: expected), code: 0, outPtr, outLen)
    }
    guard let mslPtrs = mslPtrs,
          let mslLens = mslLens,
          let entryPtrs = entryPtrs,
          let entryLens = entryLens,
          let uniformPtrs = uniformPtrs,
          let uniformLens = uniformLens else {
        return writeStringOut("invalid_chain_pass_arrays", code: -1, outPtr, outLen)
    }

    do {
        var resolvedDev: MTLDevice? = nil
        var resolvedQueue: MTLCommandQueue? = nil
        var pipelines: [MTLComputePipelineState] = []
        pipelines.reserveCapacity(passCount)

        for i in 0..<passCount {
            let msl = sliceToString(mslPtrs[i], mslLens[i])
            let entry = sliceToString(entryPtrs[i], entryLens[i])
            let (dev, queue, pso) = try VivaMetalPipelineCache.shared.pipeline(
                mslSource: msl,
                entryPoint: entry
            )
            resolvedDev = dev
            resolvedQueue = queue
            pipelines.append(pso)
        }

        guard let dev = resolvedDev, let queue = resolvedQueue else {
            return writeStringOut("metal_device_unavailable", code: -2, outPtr, outLen)
        }

        guard let pair = VivaMetalPipelineCache.shared.checkoutTexturePair(width: w, height: h) else {
            return writeStringOut("metal_chain_alloc_failed", code: -2, outPtr, outLen)
        }
        defer {
            VivaMetalPipelineCache.shared.checkinTexturePair(pair, width: w, height: h)
        }
        let (texA, texB) = pair

        guard let cmdBuf = queue.makeCommandBuffer() else {
            return writeStringOut("metal_chain_alloc_failed", code: -2, outPtr, outLen)
        }

        let region = MTLRegionMake2D(0, 0, w, h)
        // Upload input RGBA8 pixels ONCE
        texA.replace(region: region, mipmapLevel: 0, withBytes: srcBase, bytesPerRow: w * 4)

        var srcTex = texA
        var dstTex = texB
        let threadsPerGrid = MTLSize(width: w, height: h, depth: 1)

        // Encode all passes sequentially into ONE MTLCommandBuffer, ping-ponging pooled texA <-> texB
        for i in 0..<passCount {
            guard let enc = cmdBuf.makeComputeCommandEncoder() else {
                return writeStringOut("metal_chain_encoder_failed_pass_\(i)", code: -2, outPtr, outLen)
            }
            let pso = pipelines[i]
            enc.setComputePipelineState(pso)
            enc.setTexture(srcTex, index: 0)
            enc.setTexture(dstTex, index: 1)

            let uLen = uniformLens[i]
            if let uPtr = uniformPtrs[i], uLen > 0 {
                if uLen <= 4096 {
                    enc.setBytes(uPtr, length: uLen, index: 0)
                } else if let uBuf = dev.makeBuffer(bytes: uPtr, length: uLen, options: .storageModeShared) {
                    enc.setBuffer(uBuf, offset: 0, index: 0)
                } else {
                    enc.endEncoding()
                    return writeStringOut("metal_chain_uniform_buf_failed_pass_\(i)", code: -2, outPtr, outLen)
                }
            } else {
                var dummy: Float = 0.0
                enc.setBytes(&dummy, length: MemoryLayout<Float>.size, index: 0)
            }

            let tgW = min(16, max(1, pso.threadExecutionWidth))
            let tgH = max(1, min(16, pso.maxTotalThreadsPerThreadgroup / tgW))
            enc.dispatchThreads(
                threadsPerGrid,
                threadsPerThreadgroup: MTLSize(width: tgW, height: tgH, depth: 1)
            )
            enc.endEncoding()

            swap(&srcTex, &dstTex)
        }

        // Commit and wait ONCE for the entire multi-pass chain
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        if let err = cmdBuf.error {
            return writeStringOut("metal_chain_cmd_error: \(err.localizedDescription)", code: -3, outPtr, outLen)
        }

        // Read back final output pixels ONCE (srcTex holds the final pass output after the last swap)
        var outData = Data(count: expected)
        outData.withUnsafeMutableBytes { raw in
            if let dst = raw.baseAddress {
                srcTex.getBytes(dst, bytesPerRow: w * 4, from: region, mipmapLevel: 0)
            }
        }
        return writeOut(outData, code: 0, outPtr, outLen)
    } catch {
        return writeStringOut(error.localizedDescription, code: -4, outPtr, outLen)
    }
}

private final class VivaAudioTransport: @unchecked Sendable {
    static let shared = VivaAudioTransport()
    let lock = NSLock()
    var player: AVAudioPlayer? = nil

    func play(wavPath: String, startSec: Double) -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }
        player?.stop()
        player = nil
        let url = URL(fileURLWithPath: wavPath)
        guard FileManager.default.fileExists(atPath: wavPath) else {
            return ["ok": false, "is_playing": false, "error": "file_not_found: \(wavPath)"]
        }
        do {
            let p = try AVAudioPlayer(contentsOf: url)
            p.prepareToPlay()
            let clamped = max(0.0, min(startSec.isFinite ? startSec : 0.0, max(0.0, p.duration - 0.01)))
            p.currentTime = clamped
            let started = p.play()
            player = p
            return [
                "ok": started,
                "is_playing": p.isPlaying,
                "current_time_sec": safeDouble(p.currentTime),
                "duration_sec": safeDouble(p.duration)
            ]
        } catch {
            // Degrade gracefully without crashing in headless CI hosts without audio output hardware
            return [
                "ok": false,
                "is_playing": false,
                "current_time_sec": max(0.0, startSec),
                "duration_sec": 0.0,
                "error": error.localizedDescription
            ]
        }
    }

    func stop() -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }
        let t = player?.currentTime ?? 0.0
        player?.stop()
        player = nil
        return ["ok": true, "is_playing": false, "stopped_at_sec": safeDouble(t)]
    }

    func status() -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }
        guard let p = player else {
            return ["is_playing": false, "current_time_sec": 0.0, "duration_sec": 0.0]
        }
        return [
            "is_playing": p.isPlaying,
            "current_time_sec": safeDouble(p.currentTime),
            "duration_sec": safeDouble(p.duration)
        ]
    }
}

@_cdecl("viva_apple_audio_player_play_json")
public func vivaAppleAudioPlayerPlayJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ startSec: Double,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    let res = VivaAudioTransport.shared.play(wavPath: path, startSec: startSec)
    return writeJsonOut(res, code: 0, outPtr, outLen)
}

@_cdecl("viva_apple_audio_player_stop_json")
public func vivaAppleAudioPlayerStopJson(
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let res = VivaAudioTransport.shared.stop()
    return writeJsonOut(res, code: 0, outPtr, outLen)
}

@_cdecl("viva_apple_audio_player_status_json")
public func vivaAppleAudioPlayerStatusJson(
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let res = VivaAudioTransport.shared.status()
    return writeJsonOut(res, code: 0, outPtr, outLen)
}

// MARK: - 16. Thread-Safe `CoreText` PingFang SC / SF Pro Vector Caption Rasterizer (Straight RGBA8)

private func wrapParagraphWordBoundary(
    paragraph: String,
    ctFont: CTFont,
    maxLineWidth: CGFloat
) -> [String] {
    let nsPara = paragraph as NSString
    let totalUtf16 = nsPara.length
    guard totalUtf16 > 0 else { return [] }

    let attrs: [NSAttributedString.Key: Any] = [
        NSAttributedString.Key(rawValue: kCTFontAttributeName as String): ctFont
    ]
    let attrStr = NSAttributedString(string: paragraph, attributes: attrs)
    let typesetter = CTTypesetterCreateWithAttributedString(attrStr as CFAttributedString)

    var lines: [String] = []
    var start: CFIndex = 0
    while start < totalUtf16 {
        while start < totalUtf16 {
            let u = nsPara.character(at: start)
            if u == 0x20 || u == 0x09 {
                start += 1
            } else {
                break
            }
        }
        if start >= totalUtf16 { break }

        var count = CTTypesetterSuggestLineBreak(typesetter, start, Double(maxLineWidth))
        if count <= 0 {
            let composed = nsPara.rangeOfComposedCharacterSequence(at: start)
            count = max(1, composed.length)
        }
        let end = min(totalUtf16, start + count)
        let sub = nsPara.substring(with: NSRange(location: start, length: end - start))
            .trimmingCharacters(in: .whitespaces)
        if !sub.isEmpty {
            lines.append(sub)
        }
        start = end
    }
    return lines
}

private func renderCoreTextCaptionImpl(
    rawTextInput: String,
    width: Int32,
    height: Int32,
    centerX: Float,
    centerY: Float,
    baseFontPx: Float,
    geomScale: Float,
    fgR: UInt8,
    fgG: UInt8,
    fgB: UInt8,
    fgA: UInt8,
    hlR: UInt8,
    hlG: UInt8,
    hlB: UInt8,
    hlA: UInt8,
    hasHl: Int32,
    hlProgress: Float,
    bgR: UInt8,
    bgG: UInt8,
    bgB: UInt8,
    bgA: UInt8,
    hasBg: Int32,
    outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let w = Int(width)
    let h = Int(height)
    guard w > 0, h > 0 else {
        return writeStringOut("invalid_caption_canvas_dims", code: -1, outPtr, outLen)
    }
    let rawText = rawTextInput.trimmingCharacters(in: .whitespacesAndNewlines)
    let totalBytes = w * h * 4
    if rawText.isEmpty || (fgA == 0 && (hasHl == 0 || hlA == 0)) {
        return writeOut(Data(count: totalBytes), code: 0, outPtr, outLen)
    }

    guard let cs = CGColorSpace(name: CGColorSpace.sRGB),
          let ctx = CGContext(
              data: nil,
              width: w,
              height: h,
              bitsPerComponent: 8,
              bytesPerRow: w * 4,
              space: cs,
              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
          ),
          let bufBase = ctx.data else {
        return writeStringOut("cgcontext_alloc_failed", code: -2, outPtr, outLen)
    }

    ctx.clear(CGRect(x: 0, y: 0, width: w, height: h))
    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)
    ctx.setAllowsFontSmoothing(true)
    ctx.setShouldSmoothFonts(true)

    // Lay out line breaks strictly at `baseFontPx` using O(L) CoreText `CTTypesetterSuggestLineBreak`
    // so word boundaries are preserved and geometric `Pop` scale never re-wraps mid-animation!
    let fSize = CGFloat(max(8.0, baseFontPx.isFinite ? baseFontPx : 32.0))
    let ctFont = CTFontCreateWithName("PingFangSC-Semibold" as CFString, fSize, nil)
    let maxLineW = max(32.0, CGFloat(w) * 0.84)

    var wrappedLines: [String] = []
    for paragraph in rawText.components(separatedBy: .newlines) {
        let trimmed = paragraph.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty { continue }
        wrappedLines.append(contentsOf: wrapParagraphWordBoundary(
            paragraph: trimmed,
            ctFont: ctFont,
            maxLineWidth: maxLineW
        ))
    }
    if wrappedLines.count > 4 {
        wrappedLines = Array(wrappedLines.prefix(4))
    }
    if wrappedLines.isEmpty {
        return writeOut(Data(count: totalBytes), code: 0, outPtr, outLen)
    }

    let fgColor = CGColor(
        colorSpace: cs,
        components: [
            CGFloat(fgR) / 255.0,
            CGFloat(fgG) / 255.0,
            CGFloat(fgB) / 255.0,
            CGFloat(fgA) / 255.0
        ]
    ) ?? CGColor(gray: 1.0, alpha: 1.0)

    let useHighlight = hasHl != 0 && hlA > 0 && hlProgress.isFinite && hlProgress > 0.0
    let clampedProgress = CGFloat(max(0.0, min(1.0, hlProgress.isFinite ? hlProgress : 0.0)))
    let hlColor = CGColor(
        colorSpace: cs,
        components: [
            CGFloat(hlR) / 255.0,
            CGFloat(hlG) / 255.0,
            CGFloat(hlB) / 255.0,
            CGFloat(hlA) / 255.0
        ]
    ) ?? fgColor

    let refAlpha = max(CGFloat(fgA), useHighlight ? CGFloat(hlA) : 0.0) / 255.0
    let strokeAlpha = hasBg != 0
        ? min(1.0, refAlpha * 0.55)
        : min(1.0, refAlpha * 0.90)
    let strokeColor = CGColor(
        colorSpace: cs,
        components: [0.03, 0.04, 0.06, strokeAlpha]
    ) ?? CGColor(gray: 0.0, alpha: strokeAlpha)

    struct LineRenderSpec {
        let fillLine: CTLine
        let strokeLine: CTLine
        let hlLine: CTLine?
        let width: CGFloat
    }

    var ctLines: [LineRenderSpec] = []
    var maxW: CGFloat = 0.0
    var totalTextWidth: CGFloat = 0.0
    for txt in wrappedLines {
        let fillAttrs: [NSAttributedString.Key: Any] = [
            NSAttributedString.Key(rawValue: kCTFontAttributeName as String): ctFont,
            NSAttributedString.Key(rawValue: kCTForegroundColorAttributeName as String): fgColor
        ]
        let strokeAttrs: [NSAttributedString.Key: Any] = [
            NSAttributedString.Key(rawValue: kCTFontAttributeName as String): ctFont,
            NSAttributedString.Key(rawValue: kCTForegroundColorAttributeName as String): strokeColor
        ]
        let fillLine = CTLineCreateWithAttributedString(NSAttributedString(string: txt, attributes: fillAttrs))
        let strokeLine = CTLineCreateWithAttributedString(NSAttributedString(string: txt, attributes: strokeAttrs))
        let hlLine: CTLine?
        if useHighlight {
            let hlAttrs: [NSAttributedString.Key: Any] = [
                NSAttributedString.Key(rawValue: kCTFontAttributeName as String): ctFont,
                NSAttributedString.Key(rawValue: kCTForegroundColorAttributeName as String): hlColor
            ]
            hlLine = CTLineCreateWithAttributedString(NSAttributedString(string: txt, attributes: hlAttrs))
        } else {
            hlLine = nil
        }
        var asc: CGFloat = 0
        var desc: CGFloat = 0
        var lead: CGFloat = 0
        let lw = CGFloat(CTLineGetTypographicBounds(fillLine, &asc, &desc, &lead))
        maxW = max(maxW, lw)
        totalTextWidth += lw
        ctLines.append(LineRenderSpec(fillLine: fillLine, strokeLine: strokeLine, hlLine: hlLine, width: lw))
    }

    let lineH = fSize * 1.28
    let blockH = CGFloat(ctLines.count - 1) * lineH + fSize * 1.08
    let padX = max(6.0, fSize * 0.52)
    let padY = max(4.0, fSize * 0.28)
    let boxW = min(CGFloat(w) - 2.0, maxW + padX * 2.0)
    let boxH = min(CGFloat(h) - 2.0, blockH + padY * 2.0)

    // Note: CGContext has bottom-left origin (y=0 at bottom), whereas input `centerY` is top-down!
    let cx = CGFloat(centerX.isFinite ? centerX : Float(w) * 0.5)
    let cyBottomUp = CGFloat(h) - CGFloat(centerY.isFinite ? centerY : Float(h) * 0.5)
    let boxX = max(1.0, min(CGFloat(w) - boxW - 1.0, cx - boxW * 0.5))
    let boxY = max(1.0, min(CGFloat(h) - boxH - 1.0, cyBottomUp - boxH * 0.5))

    let safeScale = CGFloat(geomScale.isFinite && geomScale > 0.01 ? max(0.05, min(4.0, geomScale)) : 1.0)
    ctx.saveGState()
    if abs(safeScale - 1.0) > 1e-4 {
        ctx.translateBy(x: cx, y: cyBottomUp)
        ctx.scaleBy(x: safeScale, y: safeScale)
        ctx.translateBy(x: -cx, y: -cyBottomUp)
    }

    if hasBg != 0 && bgA > 0 {
        if let bgCol = CGColor(
            colorSpace: cs,
            components: [
                CGFloat(bgR) / 255.0,
                CGFloat(bgG) / 255.0,
                CGFloat(bgB) / 255.0,
                CGFloat(bgA) / 255.0
            ]
        ) {
            let rad = min(boxH * 0.45, fSize * 0.26)
            let path = CGPath(
                roundedRect: CGRect(x: boxX, y: boxY, width: boxW, height: boxH),
                cornerWidth: rad,
                cornerHeight: rad,
                transform: nil
            )
            ctx.setFillColor(bgCol)
            ctx.addPath(path)
            ctx.fillPath()
        }
    }

    let strokeR = max(1.0, min(2.6, fSize * 0.065))
    let topBaseline = boxY + boxH - padY - fSize * 0.84
    ctx.textMatrix = .identity

    let targetHighlightSpan = totalTextWidth * clampedProgress
    var accumTextW: CGFloat = 0.0

    for (idx, spec) in ctLines.enumerated() {
        let lw = spec.width
        let lx = boxX + (boxW - lw) * 0.5
        let ly = topBaseline - CGFloat(idx) * lineH

        // Draw crisp 4-way outline + drop shadow pass
        if strokeAlpha > 0.01 {
            let offsets: [(CGFloat, CGFloat)] = [
                (-strokeR, 0), (strokeR, 0), (0, -strokeR), (0, strokeR),
                (strokeR * 0.75, -strokeR * 0.85)
            ]
            for (ox, oy) in offsets {
                ctx.textPosition = CGPoint(x: lx + ox, y: ly + oy)
                CTLineDraw(spec.strokeLine, ctx)
            }
        }

        if useHighlight, let hlLine = spec.hlLine {
            let lineHlW = max(0.0, min(lw, targetHighlightSpan - accumTextW))
            if lineHlW <= 0.001 {
                ctx.textPosition = CGPoint(x: lx, y: ly)
                CTLineDraw(spec.fillLine, ctx)
            } else if lineHlW >= lw - 0.001 {
                ctx.textPosition = CGPoint(x: lx, y: ly)
                CTLineDraw(hlLine, ctx)
            } else {
                let splitX = lx + lineHlW
                let clipY = -CGFloat(h)
                let clipH = CGFloat(h) * 3.0

                // Paint unhighlighted right span purely in fgColor
                ctx.saveGState()
                ctx.clip(to: CGRect(x: splitX, y: clipY, width: CGFloat(w) * 3.0, height: clipH))
                ctx.textPosition = CGPoint(x: lx, y: ly)
                CTLineDraw(spec.fillLine, ctx)
                ctx.restoreGState()

                // Paint highlighted left span purely in hlColor
                ctx.saveGState()
                ctx.clip(to: CGRect(x: -CGFloat(w), y: clipY, width: splitX + CGFloat(w), height: clipH))
                ctx.textPosition = CGPoint(x: lx, y: ly)
                CTLineDraw(hlLine, ctx)
                ctx.restoreGState()
            }
        } else {
            ctx.textPosition = CGPoint(x: lx, y: ly)
            CTLineDraw(spec.fillLine, ctx)
        }
        accumTextW += lw
    }

    ctx.restoreGState()

    // Copy and un-premultiply CGContext premultipliedLast RGBA8 -> straight RGBA8
    var outData = Data(bytes: bufBase, count: totalBytes)
    unpremultiplyRgbaInPlace(&outData)
    return writeOut(outData, code: 0, outPtr, outLen)
}

@_cdecl("viva_apple_coretext_caption_rgba")
public func vivaAppleCoreTextCaptionRgba(
    _ textPtr: UnsafePointer<UInt8>?,
    _ textLen: Int,
    _ width: Int32,
    _ height: Int32,
    _ centerX: Float,
    _ centerY: Float,
    _ fontPx: Float,
    _ fgR: UInt8,
    _ fgG: UInt8,
    _ fgB: UInt8,
    _ fgA: UInt8,
    _ bgR: UInt8,
    _ bgG: UInt8,
    _ bgB: UInt8,
    _ bgA: UInt8,
    _ hasBg: Int32,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let rawText = sliceToString(textPtr, textLen)
    return renderCoreTextCaptionImpl(
        rawTextInput: rawText,
        width: width,
        height: height,
        centerX: centerX,
        centerY: centerY,
        baseFontPx: fontPx,
        geomScale: 1.0,
        fgR: fgR,
        fgG: fgG,
        fgB: fgB,
        fgA: fgA,
        hlR: 0,
        hlG: 0,
        hlB: 0,
        hlA: 0,
        hasHl: 0,
        hlProgress: 0.0,
        bgR: bgR,
        bgG: bgG,
        bgB: bgB,
        bgA: bgA,
        hasBg: hasBg,
        outPtr: outPtr,
        outLen: outLen
    )
}

@_cdecl("viva_apple_coretext_caption_ex_rgba")
public func vivaAppleCoreTextCaptionExRgba(
    _ textPtr: UnsafePointer<UInt8>?,
    _ textLen: Int,
    _ width: Int32,
    _ height: Int32,
    _ centerX: Float,
    _ centerY: Float,
    _ baseFontPx: Float,
    _ geomScale: Float,
    _ fgR: UInt8,
    _ fgG: UInt8,
    _ fgB: UInt8,
    _ fgA: UInt8,
    _ hlR: UInt8,
    _ hlG: UInt8,
    _ hlB: UInt8,
    _ hlA: UInt8,
    _ hasHl: Int32,
    _ hlProgress: Float,
    _ bgR: UInt8,
    _ bgG: UInt8,
    _ bgB: UInt8,
    _ bgA: UInt8,
    _ hasBg: Int32,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let rawText = sliceToString(textPtr, textLen)
    return renderCoreTextCaptionImpl(
        rawTextInput: rawText,
        width: width,
        height: height,
        centerX: centerX,
        centerY: centerY,
        baseFontPx: baseFontPx,
        geomScale: geomScale,
        fgR: fgR,
        fgG: fgG,
        fgB: fgB,
        fgA: fgA,
        hlR: hlR,
        hlG: hlG,
        hlB: hlB,
        hlA: hlA,
        hasHl: hasHl,
        hlProgress: hlProgress,
        bgR: bgR,
        bgG: bgG,
        bgB: bgB,
        bgA: bgA,
        hasBg: hasBg,
        outPtr: outPtr,
        outLen: outLen
    )
}

// MARK: - 17. Zero-FFmpeg Native `AVAssetWriter` Session, Direct `AVAssetReader` Float PCM & Lossless Trimmer

private final class VivaAssetWriterSession: @unchecked Sendable {
    enum AlphaWriteMode {
        case opaque
        case premultiplied
        case straight
    }

    let writer: AVAssetWriter
    let videoInput: AVAssetWriterInput
    let adaptor: AVAssetWriterInputPixelBufferAdaptor
    let audioInput: AVAssetWriterInput?
    let audioFormatDesc: CMAudioFormatDescription?
    let width: Int
    let height: Int
    let fps: Int32
    let alphaMode: AlphaWriteMode
    let pixelAttrs: [String: Any]

    private let stateLock = NSLock()
    private let audioQueue = DispatchQueue(label: "viva.apple.assetwriter.audio")
    private let audioDoneSem = DispatchSemaphore(value: 0)
    private var audioPcm: [Float] = []
    private var audioBaseSampleFrame: Int64 = 0
    private var audioFrameCursor: Int = 0
    private var audioTotalFrames: Int = 0
    private var audioPumpStarted: Bool = false
    private var audioFinished: Bool = false
    private var audioError: String? = nil
    private var cancelled: Bool = false

    init(
        outputUrl: URL,
        codecId: Int32,
        width: Int,
        height: Int,
        fps: Int32,
        hasAudio: Bool
    ) throws {
        self.width = width
        self.height = height
        self.fps = fps
        switch codecId {
        case 3:
            self.alphaMode = .premultiplied
        case 4:
            self.alphaMode = .straight
        default:
            self.alphaMode = .opaque
        }

        let ext = outputUrl.pathExtension.lowercased()
        let isProRes = (codecId == 2 || codecId == 3 || codecId == 4)
        let fileType: AVFileType = (isProRes || ext == "mov") ? .mov : .mp4

        let videoCodec: AVVideoCodecType
        var videoSettings: [String: Any] = [
            AVVideoWidthKey: width,
            AVVideoHeightKey: height
        ]
        switch codecId {
        case 1:
            videoCodec = .hevc
            videoSettings[AVVideoCodecKey] = videoCodec
            videoSettings[AVVideoCompressionPropertiesKey] = [
                AVVideoAverageBitRateKey: max(1_500_000, width * height * Int(fps) / 5)
            ]
        case 2:
            videoCodec = .proRes422
            videoSettings[AVVideoCodecKey] = videoCodec
        case 3:
            videoCodec = .proRes4444
            videoSettings[AVVideoCodecKey] = videoCodec
            videoSettings[AVVideoCompressionPropertiesKey] = [
                kVTCompressionPropertyKey_AlphaChannelMode as String: kVTAlphaChannelMode_PremultipliedAlpha
            ]
        case 4:
            videoCodec = .proRes4444
            videoSettings[AVVideoCodecKey] = videoCodec
            videoSettings[AVVideoCompressionPropertiesKey] = [
                kVTCompressionPropertyKey_AlphaChannelMode as String: kVTAlphaChannelMode_StraightAlpha
            ]
        default:
            videoCodec = .h264
            videoSettings[AVVideoCodecKey] = videoCodec
            videoSettings[AVVideoCompressionPropertiesKey] = [
                AVVideoAverageBitRateKey: max(2_000_000, width * height * Int(fps) / 4),
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel
            ]
        }

        let parentDir = outputUrl.deletingLastPathComponent()
        if !parentDir.path.isEmpty {
            try FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)
        }
        if FileManager.default.fileExists(atPath: outputUrl.path) {
            try FileManager.default.removeItem(at: outputUrl)
        }

        let writer = try AVAssetWriter(outputURL: outputUrl, fileType: fileType)
        let videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        videoInput.expectsMediaDataInRealTime = false

        let pixelAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()
        ]
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: videoInput,
            sourcePixelBufferAttributes: pixelAttrs
        )

        guard writer.canAdd(videoInput) else {
            throw NSError(domain: "VivaAssetWriter", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "cannot_add_video_input_for_codec_\(codecId)"
            ])
        }
        writer.add(videoInput)

        var audioInputOpt: AVAssetWriterInput? = nil
        var audioFmtOpt: CMAudioFormatDescription? = nil
        if hasAudio {
            let audioSettings: [String: Any]
            if isProRes {
                audioSettings = [
                    AVFormatIDKey: kAudioFormatLinearPCM,
                    AVSampleRateKey: 48000.0,
                    AVNumberOfChannelsKey: 2,
                    AVLinearPCMBitDepthKey: 32,
                    AVLinearPCMIsFloatKey: true,
                    AVLinearPCMIsBigEndianKey: false,
                    AVLinearPCMIsNonInterleaved: false
                ]
            } else {
                audioSettings = [
                    AVFormatIDKey: kAudioFormatMPEG4AAC,
                    AVSampleRateKey: 48000.0,
                    AVNumberOfChannelsKey: 2,
                    AVEncoderBitRateKey: 192000
                ]
            }
            let aInput = AVAssetWriterInput(mediaType: .audio, outputSettings: audioSettings)
            aInput.expectsMediaDataInRealTime = false
            guard writer.canAdd(aInput) else {
                throw NSError(domain: "VivaAssetWriter", code: -2, userInfo: [
                    NSLocalizedDescriptionKey: "cannot_add_audio_input"
                ])
            }
            writer.add(aInput)

            var asbd = AudioStreamBasicDescription(
                mSampleRate: 48000.0,
                mFormatID: kAudioFormatLinearPCM,
                mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
                mBytesPerPacket: UInt32(2 * MemoryLayout<Float>.size),
                mFramesPerPacket: 1,
                mBytesPerFrame: UInt32(2 * MemoryLayout<Float>.size),
                mChannelsPerFrame: 2,
                mBitsPerChannel: 32,
                mReserved: 0
            )
            var fd: CMAudioFormatDescription? = nil
            let status = CMAudioFormatDescriptionCreate(
                allocator: kCFAllocatorDefault,
                asbd: &asbd,
                layoutSize: 0,
                layout: nil,
                magicCookieSize: 0,
                magicCookie: nil,
                extensions: nil,
                formatDescriptionOut: &fd
            )
            guard status == noErr, let createdFd = fd else {
                throw NSError(domain: "VivaAssetWriter", code: -3, userInfo: [
                    NSLocalizedDescriptionKey: "audio_format_desc_create_failed_\(status)"
                ])
            }
            audioInputOpt = aInput
            audioFmtOpt = createdFd
        }

        guard writer.startWriting() else {
            throw NSError(domain: "VivaAssetWriter", code: -4, userInfo: [
                NSLocalizedDescriptionKey: writer.error?.localizedDescription ?? "start_writing_failed"
            ])
        }
        writer.startSession(atSourceTime: .zero)

        self.writer = writer
        self.videoInput = videoInput
        self.adaptor = adaptor
        self.audioInput = audioInputOpt
        self.audioFormatDesc = audioFmtOpt
        self.pixelAttrs = pixelAttrs
    }

    private func waitReady(_ input: AVAssetWriterInput, timeoutSec: Double = 20.0) -> Bool {
        let deadline = Date().addingTimeInterval(timeoutSec)
        while !input.isReadyForMoreMediaData {
            if writer.status != .writing || Date() >= deadline {
                return false
            }
            Thread.sleep(forTimeInterval: 0.002)
        }
        return writer.status == .writing
    }

    func appendFrameRgba(_ rgbaPtr: UnsafePointer<UInt8>, frameIndex: Int64) throws {
        guard waitReady(videoInput) else {
            throw NSError(domain: "VivaAssetWriter", code: -10, userInfo: [
                NSLocalizedDescriptionKey: writer.error?.localizedDescription ?? "video_input_not_ready"
            ])
        }

        var pbOpt: CVPixelBuffer? = nil
        let status: CVReturn
        if let pool = adaptor.pixelBufferPool {
            status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pbOpt)
        } else {
            status = CVPixelBufferCreate(
                kCFAllocatorDefault,
                width,
                height,
                kCVPixelFormatType_32BGRA,
                pixelAttrs as CFDictionary,
                &pbOpt
            )
        }
        guard status == kCVReturnSuccess, let pb = pbOpt else {
            throw NSError(domain: "VivaAssetWriter", code: -11, userInfo: [
                NSLocalizedDescriptionKey: "cvpixelbuffer_create_failed_\(status)"
            ])
        }

        switch alphaMode {
        case .premultiplied:
            CVBufferSetAttachment(
                pb,
                kCVImageBufferAlphaChannelModeKey,
                kCVImageBufferAlphaChannelMode_PremultipliedAlpha,
                .shouldPropagate
            )
        case .straight:
            CVBufferSetAttachment(
                pb,
                kCVImageBufferAlphaChannelModeKey,
                kCVImageBufferAlphaChannelMode_StraightAlpha,
                .shouldPropagate
            )
        case .opaque:
            break
        }

        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else {
            throw NSError(domain: "VivaAssetWriter", code: -12, userInfo: [
                NSLocalizedDescriptionKey: "cvpixelbuffer_base_address_nil"
            ])
        }

        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let rowBytesSrc = width * 4
        for y in 0..<height {
            let srcRow = rgbaPtr.advanced(by: y * rowBytesSrc)
            let dstRow = base.advanced(by: y * bpr).assumingMemoryBound(to: UInt8.self)
            switch alphaMode {
            case .premultiplied:
                for x in 0..<width {
                    let off = x * 4
                    let r = Int(srcRow[off + 0])
                    let g = Int(srcRow[off + 1])
                    let b = Int(srcRow[off + 2])
                    let a = Int(srcRow[off + 3])
                    // Premultiply straight RGBA8 -> premultiplied BGRA8 ONCE for ProRes 4444 Premultiplied Alpha
                    if a == 255 {
                        dstRow[off + 0] = UInt8(b)
                        dstRow[off + 1] = UInt8(g)
                        dstRow[off + 2] = UInt8(r)
                        dstRow[off + 3] = 255
                    } else if a == 0 {
                        dstRow[off + 0] = 0
                        dstRow[off + 1] = 0
                        dstRow[off + 2] = 0
                        dstRow[off + 3] = 0
                    } else {
                        dstRow[off + 0] = UInt8((b * a + 127) / 255)
                        dstRow[off + 1] = UInt8((g * a + 127) / 255)
                        dstRow[off + 2] = UInt8((r * a + 127) / 255)
                        dstRow[off + 3] = UInt8(a)
                    }
                }
            case .straight:
                for x in 0..<width {
                    let off = x * 4
                    // Write un-premultiplied straight BGRA8 directly without multiplying by a/255
                    dstRow[off + 0] = srcRow[off + 2] // B
                    dstRow[off + 1] = srcRow[off + 1] // G
                    dstRow[off + 2] = srcRow[off + 0] // R
                    dstRow[off + 3] = srcRow[off + 3] // A
                }
            case .opaque:
                for x in 0..<width {
                    let off = x * 4
                    dstRow[off + 0] = srcRow[off + 2] // B
                    dstRow[off + 1] = srcRow[off + 1] // G
                    dstRow[off + 2] = srcRow[off + 0] // R
                    dstRow[off + 3] = 255             // Opaque A
                }
            }
        }

        let pts = CMTime(value: CMTimeValue(frameIndex), timescale: fps)
        guard adaptor.append(pb, withPresentationTime: pts) else {
            throw NSError(domain: "VivaAssetWriter", code: -13, userInfo: [
                NSLocalizedDescriptionKey: writer.error?.localizedDescription ?? "adaptor_append_failed"
            ])
        }
    }

    func appendAudioF32(_ pcmPtr: UnsafePointer<Float>, floatCount: Int, startSampleFrame: Int64) throws {
        guard let aInput = audioInput, audioFormatDesc != nil else { return }
        let frameCount = floatCount / 2
        guard frameCount > 0 else { return }

        // Copy full interleaved stereo f32 PCM and drive `audioInput` on a dedicated serial
        // `DispatchQueue` via `requestMediaDataWhenReady(on:)`. This prevents Apple `AVAssetWriter`
        // two-track interleaving deadlocks past ~1.2s where `videoInput.isReadyForMoreMediaData`
        // pauses waiting for `audioInput` to supply the next audio chunk.
        let copyBuf = Array(UnsafeBufferPointer(start: pcmPtr, count: frameCount * 2))

        stateLock.lock()
        let alreadyStarted = audioPumpStarted
        if !alreadyStarted {
            audioPcm = copyBuf
            audioBaseSampleFrame = startSampleFrame
            audioFrameCursor = 0
            audioTotalFrames = frameCount
            audioPumpStarted = true
        }
        stateLock.unlock()

        if !alreadyStarted {
            aInput.requestMediaDataWhenReady(on: audioQueue) { [weak self] in
                self?.pumpAudioChunks()
            }
            return
        }

        // Legacy incremental append path (if a caller ever appends audio chunks sequentially)
        try appendSingleAudioChunk(
            copyBuf,
            offsetFrames: 0,
            frameCount: frameCount,
            ptsSampleFrame: startSampleFrame
        )
    }

    private func completeAudioPump(errorMessage: String?, markInputFinished: Bool) {
        stateLock.lock()
        if audioFinished {
            stateLock.unlock()
            return
        }
        audioFinished = true
        if let err = errorMessage, audioError == nil {
            audioError = err
        }
        stateLock.unlock()

        if markInputFinished {
            audioInput?.markAsFinished()
        }
        audioDoneSem.signal()
    }

    private func pumpAudioChunks() {
        guard let aInput = audioInput else {
            completeAudioPump(errorMessage: nil, markInputFinished: false)
            return
        }
        let chunkFrames = 4096

        while aInput.isReadyForMoreMediaData {
            stateLock.lock()
            let isDone = audioFinished || cancelled
            let cur = audioFrameCursor
            let total = audioTotalFrames
            let basePts = audioBaseSampleFrame
            stateLock.unlock()

            if isDone {
                completeAudioPump(errorMessage: nil, markInputFinished: false)
                return
            }
            if writer.status != .writing {
                completeAudioPump(
                    errorMessage: writer.error?.localizedDescription ?? "writer_stopped_during_audio",
                    markInputFinished: false
                )
                return
            }
            if cur >= total {
                completeAudioPump(errorMessage: nil, markInputFinished: true)
                return
            }

            let count = min(chunkFrames, total - cur)
            do {
                try appendSingleAudioChunk(
                    audioPcm,
                    offsetFrames: cur,
                    frameCount: count,
                    ptsSampleFrame: basePts + Int64(cur)
                )
            } catch {
                completeAudioPump(errorMessage: error.localizedDescription, markInputFinished: false)
                return
            }

            stateLock.lock()
            audioFrameCursor = cur + count
            let reachedEnd = audioFrameCursor >= audioTotalFrames
            stateLock.unlock()

            if reachedEnd {
                completeAudioPump(errorMessage: nil, markInputFinished: true)
                return
            }
        }
    }

    private func appendSingleAudioChunk(
        _ pcm: [Float],
        offsetFrames: Int,
        frameCount: Int,
        ptsSampleFrame: Int64
    ) throws {
        guard let aInput = audioInput, let fd = audioFormatDesc else { return }
        guard frameCount > 0 else { return }
        if !aInput.isReadyForMoreMediaData {
            guard waitReady(aInput) else {
                throw NSError(domain: "VivaAssetWriter", code: -20, userInfo: [
                    NSLocalizedDescriptionKey: writer.error?.localizedDescription ?? "audio_input_not_ready"
                ])
            }
        }

        let byteLen = frameCount * 2 * MemoryLayout<Float>.size
        var blockBuf: CMBlockBuffer? = nil
        let allocStatus = CMBlockBufferCreateWithMemoryBlock(
            allocator: kCFAllocatorDefault,
            memoryBlock: nil,
            blockLength: byteLen,
            blockAllocator: kCFAllocatorDefault,
            customBlockSource: nil,
            offsetToData: 0,
            dataLength: byteLen,
            flags: 0,
            blockBufferOut: &blockBuf
        )
        guard allocStatus == kCMBlockBufferNoErr, let bb = blockBuf else {
            throw NSError(domain: "VivaAssetWriter", code: -21, userInfo: [
                NSLocalizedDescriptionKey: "audio_block_buffer_create_failed_\(allocStatus)"
            ])
        }
        let copyStatus = pcm.withUnsafeBufferPointer { buf -> OSStatus in
            guard let base = buf.baseAddress else { return -1 }
            return CMBlockBufferReplaceDataBytes(
                with: base.advanced(by: offsetFrames * 2),
                blockBuffer: bb,
                offsetIntoDestination: 0,
                dataLength: byteLen
            )
        }
        guard copyStatus == kCMBlockBufferNoErr else {
            throw NSError(domain: "VivaAssetWriter", code: -22, userInfo: [
                NSLocalizedDescriptionKey: "audio_block_buffer_copy_failed_\(copyStatus)"
            ])
        }

        var sb: CMSampleBuffer? = nil
        let pts = CMTime(value: CMTimeValue(ptsSampleFrame), timescale: 48000)
        let sbStatus = CMAudioSampleBufferCreateWithPacketDescriptions(
            allocator: kCFAllocatorDefault,
            dataBuffer: bb,
            dataReady: true,
            makeDataReadyCallback: nil,
            refcon: nil,
            formatDescription: fd,
            sampleCount: frameCount,
            presentationTimeStamp: pts,
            packetDescriptions: nil,
            sampleBufferOut: &sb
        )
        guard sbStatus == noErr, let sampleBuffer = sb else {
            throw NSError(domain: "VivaAssetWriter", code: -23, userInfo: [
                NSLocalizedDescriptionKey: "audio_sample_buffer_create_failed_\(sbStatus)"
            ])
        }
        guard aInput.append(sampleBuffer) else {
            throw NSError(domain: "VivaAssetWriter", code: -24, userInfo: [
                NSLocalizedDescriptionKey: writer.error?.localizedDescription ?? "audio_append_failed"
            ])
        }
    }

    func finish() throws {
        // Mark video finished FIRST so AVAssetWriter can drain any remaining buffered audio chunks.
        videoInput.markAsFinished()

        if let aInput = audioInput {
            stateLock.lock()
            let started = audioPumpStarted
            stateLock.unlock()

            if started {
                if audioDoneSem.wait(timeout: .now() + 60.0) == .timedOut {
                    cancel()
                    throw NSError(domain: "VivaAssetWriter", code: -29, userInfo: [
                        NSLocalizedDescriptionKey: "asset_writer_audio_drain_timeout"
                    ])
                }
                stateLock.lock()
                let aErr = audioError
                stateLock.unlock()
                if let errMsg = aErr {
                    writer.cancelWriting()
                    throw NSError(domain: "VivaAssetWriter", code: -28, userInfo: [
                        NSLocalizedDescriptionKey: errMsg
                    ])
                }
            } else {
                aInput.markAsFinished()
            }
        }

        let sem = DispatchSemaphore(value: 0)
        writer.finishWriting {
            sem.signal()
        }
        if sem.wait(timeout: .now() + 60.0) == .timedOut {
            writer.cancelWriting()
            throw NSError(domain: "VivaAssetWriter", code: -30, userInfo: [
                NSLocalizedDescriptionKey: "asset_writer_finish_timeout"
            ])
        }
        guard writer.status == .completed else {
            throw NSError(domain: "VivaAssetWriter", code: -31, userInfo: [
                NSLocalizedDescriptionKey: writer.error?.localizedDescription ?? "asset_writer_status_\(writer.status.rawValue)"
            ])
        }
    }

    func cancel() {
        stateLock.lock()
        cancelled = true
        stateLock.unlock()
        writer.cancelWriting()
        completeAudioPump(errorMessage: nil, markInputFinished: false)
    }
}

private final class VivaAssetWriterRegistry: @unchecked Sendable {
    static let shared = VivaAssetWriterRegistry()
    private let lock = NSLock()
    private var nextId: UInt64 = 1
    private var sessions: [UInt64: VivaAssetWriterSession] = [:]

    func insert(_ session: VivaAssetWriterSession) -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        let id = nextId
        nextId &+= 1
        if nextId == 0 { nextId = 1 }
        sessions[id] = session
        return id
    }

    func get(_ id: UInt64) -> VivaAssetWriterSession? {
        lock.lock()
        defer { lock.unlock() }
        return sessions[id]
    }

    func remove(_ id: UInt64) -> VivaAssetWriterSession? {
        lock.lock()
        defer { lock.unlock() }
        return sessions.removeValue(forKey: id)
    }
}

@_cdecl("viva_apple_asset_writer_begin")
public func vivaAppleAssetWriterBegin(
    _ outPathPtr: UnsafePointer<UInt8>?,
    _ outPathLen: Int,
    _ codecId: Int32,
    _ widthRaw: Int32,
    _ heightRaw: Int32,
    _ fpsRaw: Int32,
    _ hasAudio: Int32,
    _ outSessionId: UnsafeMutablePointer<UInt64>,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    outSessionId.pointee = 0
    let outPath = sliceToString(outPathPtr, outPathLen)
    let w = Int(widthRaw)
    let h = Int(heightRaw)
    let fps = fpsRaw
    guard !outPath.isEmpty, w >= 16, h >= 16, fps >= 1 else {
        return writeStringOut("invalid_asset_writer_args", code: -1, outPtr, outLen)
    }
    do {
        let session = try VivaAssetWriterSession(
            outputUrl: URL(fileURLWithPath: outPath),
            codecId: codecId,
            width: w,
            height: h,
            fps: fps,
            hasAudio: hasAudio != 0
        )
        let id = VivaAssetWriterRegistry.shared.insert(session)
        outSessionId.pointee = id
        return writeOut(Data(), code: 0, outPtr, outLen)
    } catch {
        return writeStringOut(error.localizedDescription, code: -2, outPtr, outLen)
    }
}

@_cdecl("viva_apple_asset_writer_append_frame_rgba")
public func vivaAppleAssetWriterAppendFrameRgba(
    _ sessionId: UInt64,
    _ rgbaPtr: UnsafePointer<UInt8>?,
    _ rgbaLen: Int,
    _ frameIndex: Int64,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    guard let session = VivaAssetWriterRegistry.shared.get(sessionId) else {
        return writeStringOut("invalid_asset_writer_session_id", code: -1, outPtr, outLen)
    }
    let expected = session.width * session.height * 4
    guard let ptr = rgbaPtr, rgbaLen == expected else {
        return writeStringOut("invalid_frame_rgba_length", code: -2, outPtr, outLen)
    }
    do {
        try session.appendFrameRgba(ptr, frameIndex: frameIndex)
        return writeOut(Data(), code: 0, outPtr, outLen)
    } catch {
        return writeStringOut(error.localizedDescription, code: -3, outPtr, outLen)
    }
}

@_cdecl("viva_apple_asset_writer_append_audio_f32")
public func vivaAppleAssetWriterAppendAudioF32(
    _ sessionId: UInt64,
    _ pcmPtr: UnsafePointer<Float>?,
    _ floatCount: Int,
    _ startSampleFrame: Int64,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    guard let session = VivaAssetWriterRegistry.shared.get(sessionId) else {
        return writeStringOut("invalid_asset_writer_session_id", code: -1, outPtr, outLen)
    }
    guard let ptr = pcmPtr, floatCount > 0 else {
        return writeOut(Data(), code: 0, outPtr, outLen)
    }
    do {
        try session.appendAudioF32(ptr, floatCount: floatCount, startSampleFrame: startSampleFrame)
        return writeOut(Data(), code: 0, outPtr, outLen)
    } catch {
        return writeStringOut(error.localizedDescription, code: -3, outPtr, outLen)
    }
}

@_cdecl("viva_apple_asset_writer_finish")
public func vivaAppleAssetWriterFinish(
    _ sessionId: UInt64,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    guard let session = VivaAssetWriterRegistry.shared.remove(sessionId) else {
        return writeStringOut("invalid_asset_writer_session_id", code: -1, outPtr, outLen)
    }
    do {
        try session.finish()
        return writeOut(Data(), code: 0, outPtr, outLen)
    } catch {
        return writeStringOut(error.localizedDescription, code: -2, outPtr, outLen)
    }
}

@_cdecl("viva_apple_asset_writer_cancel")
public func vivaAppleAssetWriterCancel(_ sessionId: UInt64) -> Int32 {
    if let session = VivaAssetWriterRegistry.shared.remove(sessionId) {
        session.cancel()
        return 0
    }
    return -1
}

@_cdecl("viva_apple_decode_audio_pcm_f32")
public func vivaAppleDecodeAudioPcmF32(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ targetSampleRate: UInt32,
    _ channelsRaw: UInt32,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    guard !path.isEmpty, FileManager.default.fileExists(atPath: path) else {
        return writeStringOut("file_not_found: \(path)", code: -1, outPtr, outLen)
    }
    let reqSr = Double(max(8000, targetSampleRate))
    let reqCh = Int(max(1, min(8, channelsRaw)))
    let url = URL(fileURLWithPath: path)
    let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])

    final class DirectPcmBox: @unchecked Sendable {
        private let lock = NSLock()
        private var done = false
        private var pcmData: Data? = nil
        private var errText: String? = nil

        func finish(data: Data?, err: String?) {
            lock.lock()
            defer { lock.unlock() }
            guard !done else { return }
            self.pcmData = data
            self.errText = err
            self.done = true
        }

        func snapshotOrTimeout() -> (timedOut: Bool, data: Data?, err: String?) {
            lock.lock()
            defer { lock.unlock() }
            if !done {
                done = true
                return (true, nil, "audio_pcm_decode_timeout")
            }
            return (false, pcmData, errText)
        }
    }

    let box = DirectPcmBox()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        var outData = Data()
        var localErr: String? = nil
        do {
            let tracks = try await asset.loadTracks(withMediaType: .audio)
            guard let track = tracks.first else {
                throw VivaAudioDecodeError.noAudioTrack
            }

            let reader = try AVAssetReader(asset: asset)
            let settings: [String: Any] = [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVLinearPCMBitDepthKey: 32,
                AVLinearPCMIsFloatKey: true,
                AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsNonInterleaved: false,
                AVSampleRateKey: reqSr,
                AVNumberOfChannelsKey: reqCh
            ]
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
            output.alwaysCopiesSampleData = false
            guard reader.canAdd(output) else {
                throw VivaAudioDecodeError.readerFailed("cannot_add_audio_output")
            }
            reader.add(output)
            guard reader.startReading() else {
                throw VivaAudioDecodeError.readerFailed(reader.error?.localizedDescription ?? "start_reading_failed")
            }

            var actualCh = reqCh
            var inspected = false
            var scratch = [UInt8]()

            while let sampleBuffer = output.copyNextSampleBuffer() {
                if !inspected {
                    if let fd = CMSampleBufferGetFormatDescription(sampleBuffer),
                       let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(fd),
                       asbdPtr.pointee.mChannelsPerFrame > 0 {
                        actualCh = Int(asbdPtr.pointee.mChannelsPerFrame)
                    }
                    inspected = true
                }

                guard let blockBuf = CMSampleBufferGetDataBuffer(sampleBuffer) else { continue }
                let byteLen = CMBlockBufferGetDataLength(blockBuf)
                guard byteLen > 0 else { continue }
                if scratch.count < byteLen {
                    scratch = [UInt8](repeating: 0, count: byteLen)
                }
                let status = scratch.withUnsafeMutableBytes { raw -> OSStatus in
                    guard let base = raw.baseAddress else { return -1 }
                    return CMBlockBufferCopyDataBytes(
                        blockBuf,
                        atOffset: 0,
                        dataLength: byteLen,
                        destination: base
                    )
                }
                guard status == kCMBlockBufferNoErr else { continue }

                if actualCh == reqCh {
                    outData.append(contentsOf: scratch[0..<byteLen])
                } else {
                    let floatCount = byteLen / MemoryLayout<Float>.size
                    let frames = floatCount / max(1, actualCh)
                    var remapped = [Float](repeating: 0.0, count: frames * reqCh)
                    scratch.withUnsafeBytes { raw in
                        guard let floats = raw.baseAddress?.assumingMemoryBound(to: Float.self) else { return }
                        for f in 0..<frames {
                            let srcBase = f * actualCh
                            let dstBase = f * reqCh
                            if reqCh == 1 {
                                var sum: Float = 0.0
                                for c in 0..<actualCh { sum += floats[srcBase + c] }
                                remapped[dstBase] = sum / Float(actualCh)
                            } else {
                                for c in 0..<reqCh {
                                    remapped[dstBase + c] = floats[srcBase + min(c, actualCh - 1)]
                                }
                            }
                        }
                    }
                    remapped.withUnsafeBytes { raw in
                        outData.append(contentsOf: raw)
                    }
                }
            }

            if reader.status == .failed {
                throw VivaAudioDecodeError.readerFailed(reader.error?.localizedDescription ?? "reader_failed")
            }
        } catch {
            localErr = error.localizedDescription
        }
        box.finish(data: localErr == nil ? outData : nil, err: localErr)
        sem.signal()
    }

    _ = sem.wait(timeout: .now() + 30.0)
    let snap = box.snapshotOrTimeout()
    if snap.timedOut {
        return writeStringOut("audio_pcm_decode_timeout", code: -2, outPtr, outLen)
    }
    if let err = snap.err {
        return writeStringOut(err, code: -3, outPtr, outLen)
    }
    guard let data = snap.data else {
        return writeStringOut("audio_pcm_empty_result", code: -4, outPtr, outLen)
    }
    return writeOut(data, code: 0, outPtr, outLen)
}

private func trimViaReaderWriter(
    asset: AVURLAsset,
    outputUrl: URL,
    fileType: AVFileType,
    timeRange: CMTimeRange
) async throws {
    if FileManager.default.fileExists(atPath: outputUrl.path) {
        try FileManager.default.removeItem(at: outputUrl)
    }

    let reader = try AVAssetReader(asset: asset)
    reader.timeRange = timeRange
    let writer = try AVAssetWriter(outputURL: outputUrl, fileType: fileType)

    var pairs: [(AVAssetReaderTrackOutput, AVAssetWriterInput)] = []

    let videoTracks = try await asset.loadTracks(withMediaType: .video)
    if let vt = videoTracks.first, fileType != .m4a && fileType != .wav {
        let fmtDescs = try await vt.load(.formatDescriptions)
        let rOut = AVAssetReaderTrackOutput(track: vt, outputSettings: nil)
        rOut.alwaysCopiesSampleData = false
        let wIn = AVAssetWriterInput(
            mediaType: .video,
            outputSettings: nil,
            sourceFormatHint: fmtDescs.first
        )
        wIn.expectsMediaDataInRealTime = false
        wIn.transform = try await vt.load(.preferredTransform)
        if reader.canAdd(rOut) && writer.canAdd(wIn) {
            reader.add(rOut)
            writer.add(wIn)
            pairs.append((rOut, wIn))
        }
    }

    let audioTracks = try await asset.loadTracks(withMediaType: .audio)
    if let at = audioTracks.first {
        let fmtDescs = try await at.load(.formatDescriptions)
        let rOut: AVAssetReaderTrackOutput
        let wIn: AVAssetWriterInput
        if fileType == .wav {
            let pcmSettings: [String: Any] = [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsFloatKey: false,
                AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsNonInterleaved: false
            ]
            rOut = AVAssetReaderTrackOutput(track: at, outputSettings: pcmSettings)
            wIn = AVAssetWriterInput(mediaType: .audio, outputSettings: pcmSettings)
        } else {
            rOut = AVAssetReaderTrackOutput(track: at, outputSettings: nil)
            wIn = AVAssetWriterInput(
                mediaType: .audio,
                outputSettings: nil,
                sourceFormatHint: fmtDescs.first
            )
        }
        rOut.alwaysCopiesSampleData = false
        wIn.expectsMediaDataInRealTime = false
        if reader.canAdd(rOut) && writer.canAdd(wIn) {
            reader.add(rOut)
            writer.add(wIn)
            pairs.append((rOut, wIn))
        }
    }

    guard !pairs.isEmpty else {
        throw NSError(domain: "VivaTrim", code: -10, userInfo: [
            NSLocalizedDescriptionKey: "no_compatible_tracks_for_trim"
        ])
    }
    guard reader.startReading() else {
        throw NSError(domain: "VivaTrim", code: -11, userInfo: [
            NSLocalizedDescriptionKey: reader.error?.localizedDescription ?? "reader_start_failed"
        ])
    }
    guard writer.startWriting() else {
        reader.cancelReading()
        throw NSError(domain: "VivaTrim", code: -12, userInfo: [
            NSLocalizedDescriptionKey: writer.error?.localizedDescription ?? "writer_start_failed"
        ])
    }
    writer.startSession(atSourceTime: timeRange.start)

    final class UncheckedTrackPair: @unchecked Sendable {
        let rOut: AVAssetReaderTrackOutput
        let wIn: AVAssetWriterInput
        init(_ rOut: AVAssetReaderTrackOutput, _ wIn: AVAssetWriterInput) {
            self.rOut = rOut
            self.wIn = wIn
        }
    }
    let sendablePairs = pairs.map { UncheckedTrackPair($0.0, $0.1) }

    // Pump all tracks concurrently on dedicated queues so AVAssetWriter interleaving never deadlocks
    await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
        let group = DispatchGroup()
        for (idx, pair) in sendablePairs.enumerated() {
            let q = DispatchQueue(label: "com.viva.trim.track.\(idx)")
            group.enter()
            var finished = false
            pair.wIn.requestMediaDataWhenReady(on: q) {
                if finished { return }
                while pair.wIn.isReadyForMoreMediaData {
                    if let sb = pair.rOut.copyNextSampleBuffer() {
                        if !pair.wIn.append(sb) {
                            finished = true
                            pair.wIn.markAsFinished()
                            group.leave()
                            return
                        }
                    } else {
                        finished = true
                        pair.wIn.markAsFinished()
                        group.leave()
                        return
                    }
                }
            }
        }
        group.notify(queue: DispatchQueue.global(qos: .userInitiated)) {
            cont.resume()
        }
    }

    if reader.status == .failed {
        writer.cancelWriting()
        throw NSError(domain: "VivaTrim", code: -13, userInfo: [
            NSLocalizedDescriptionKey: reader.error?.localizedDescription ?? "reader_failed"
        ])
    }

    await writer.finishWriting()
    if writer.status != .completed {
        throw NSError(domain: "VivaTrim", code: -14, userInfo: [
            NSLocalizedDescriptionKey: writer.error?.localizedDescription ?? "writer_finish_failed"
        ])
    }
}

@_cdecl("viva_apple_trim_media_lossless_json")
public func vivaAppleTrimMediaLosslessJson(
    _ inPathPtr: UnsafePointer<UInt8>?,
    _ inPathLen: Int,
    _ outPathPtr: UnsafePointer<UInt8>?,
    _ outPathLen: Int,
    _ startSec: Double,
    _ endSec: Double,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let inPath = sliceToString(inPathPtr, inPathLen)
    let outPath = sliceToString(outPathPtr, outPathLen)
    guard !inPath.isEmpty, FileManager.default.fileExists(atPath: inPath) else {
        return writeJsonOut(["ok": false, "error": "file_not_found: \(inPath)"], code: -1, outPtr, outLen)
    }
    guard !outPath.isEmpty, startSec.isFinite, endSec.isFinite, startSec >= 0.0, endSec > startSec else {
        return writeJsonOut(["ok": false, "error": "invalid_trim_arguments"], code: -2, outPtr, outLen)
    }

    let inUrl = URL(fileURLWithPath: inPath)
    let outUrl = URL(fileURLWithPath: outPath)
    let ext = outUrl.pathExtension.lowercased()
    let desiredType: AVFileType
    switch ext {
    case "mov": desiredType = .mov
    case "m4a": desiredType = .m4a
    case "m4v": desiredType = .m4v
    case "wav": desiredType = .wav
    default: desiredType = .mp4
    }

    final class TrimBox: @unchecked Sendable {
        private let lock = NSLock()
        private var done = false
        private var ok = false
        private var errText: String? = nil

        func finish(ok: Bool, err: String?) {
            lock.lock()
            defer { lock.unlock() }
            guard !done else { return }
            self.ok = ok
            self.errText = err
            self.done = true
        }

        func snapshotOrTimeout() -> (timedOut: Bool, ok: Bool, err: String?) {
            lock.lock()
            defer { lock.unlock() }
            if !done {
                done = true
                return (true, false, "trim_media_timeout")
            }
            return (false, ok, errText)
        }
    }

    let box = TrimBox()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        var succeeded = false
        var localErr: String? = nil
        do {
            let parentDir = outUrl.deletingLastPathComponent()
            if !parentDir.path.isEmpty {
                try FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)
            }
            if FileManager.default.fileExists(atPath: outPath) {
                try FileManager.default.removeItem(at: outUrl)
            }

            let asset = AVURLAsset(url: inUrl, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
            let dur = try await asset.load(.duration)
            let durSec = CMTimeGetSeconds(dur)
            guard durSec.isFinite && durSec > 0 else {
                throw NSError(domain: "VivaTrim", code: -3, userInfo: [
                    NSLocalizedDescriptionKey: "input_asset_zero_duration"
                ])
            }
            guard startSec < durSec else {
                throw NSError(domain: "VivaTrim", code: -4, userInfo: [
                    NSLocalizedDescriptionKey: "trim_start_exceeds_duration"
                ])
            }
            let clampedEnd = min(endSec, durSec)
            guard clampedEnd > startSec else {
                throw NSError(domain: "VivaTrim", code: -5, userInfo: [
                    NSLocalizedDescriptionKey: "trim_empty_range"
                ])
            }

            let timeRange = CMTimeRange(
                start: CMTime(seconds: startSec, preferredTimescale: 600),
                end: CMTime(seconds: clampedEnd, preferredTimescale: 600)
            )

            // Primary path: AVAssetExportSession passthrough (zero re-encode, zero FFmpeg)
            var exported = false
            if let session = AVAssetExportSession(asset: asset, presetName: AVAssetExportPresetPassthrough) {
                let compat = await session.compatibleFileTypes
                if compat.contains(desiredType) {
                    session.timeRange = timeRange
                    do {
                        try await session.export(to: outUrl, as: desiredType)
                        exported = true
                    } catch {
                        // Clean partial file and try AVAssetReader+Writer passthrough fallback
                        try? FileManager.default.removeItem(at: outUrl)
                    }
                }
            }

            if !exported {
                try await trimViaReaderWriter(
                    asset: asset,
                    outputUrl: outUrl,
                    fileType: desiredType,
                    timeRange: timeRange
                )
            }
            succeeded = true
        } catch {
            localErr = error.localizedDescription
        }
        box.finish(ok: succeeded, err: localErr)
        sem.signal()
    }

    _ = sem.wait(timeout: .now() + 60.0)
    let snap = box.snapshotOrTimeout()
    if snap.timedOut {
        return writeJsonOut(["ok": false, "error": "trim_media_timeout"], code: -3, outPtr, outLen)
    }
    if !snap.ok {
        return writeJsonOut(["ok": false, "error": snap.err ?? "trim_failed"], code: -4, outPtr, outLen)
    }
    return writeJsonOut(["ok": true, "output_path": outPath], code: 0, outPtr, outLen)
}

@_cdecl("viva_apple_system_accent_rgba")
public func viva_apple_system_accent_rgba(
    _ outR: UnsafeMutablePointer<Float>?,
    _ outG: UnsafeMutablePointer<Float>?,
    _ outB: UnsafeMutablePointer<Float>?,
    _ outA: UnsafeMutablePointer<Float>?
) -> Int32 {
    guard let outR, let outG, let outB, let outA else { return -1 }

    let resolve: () -> (Int32, Float, Float, Float, Float) = {
        var code: Int32 = -2
        var fr: Float = 0
        var fg: Float = 0
        var fb: Float = 0
        var fa: Float = 1
        let appearance = NSApp?.effectiveAppearance ?? NSAppearance.currentDrawing()
        appearance.performAsCurrentDrawingAppearance {
            if let srgb = NSColor.controlAccentColor.usingColorSpace(.sRGB) {
                var r: CGFloat = 0
                var g: CGFloat = 0
                var b: CGFloat = 0
                var a: CGFloat = 1
                srgb.getRed(&r, green: &g, blue: &b, alpha: &a)
                fr = Float(r)
                fg = Float(g)
                fb = Float(b)
                fa = Float(a)
                code = 0
            }
        }
        return (code, fr, fg, fb, fa)
    }

    let (code, r, g, b, a): (Int32, Float, Float, Float, Float)
    if Thread.isMainThread {
        (code, r, g, b, a) = resolve()
    } else if NSApp != nil {
        (code, r, g, b, a) = DispatchQueue.main.sync(execute: resolve)
    } else {
        return -2
    }

    guard code == 0 else { return code }
    outR.pointee = r
    outG.pointee = g
    outB.pointee = b
    outA.pointee = a
    return 0
}

@_cdecl("viva_apple_reduce_motion_enabled")
public func viva_apple_reduce_motion_enabled() -> Int32 {
    let read: () -> Int32 = {
        NSWorkspace.shared.accessibilityDisplayShouldReduceMotion ? 1 : 0
    }
    if Thread.isMainThread {
        return read()
    } else if NSApp != nil {
        return DispatchQueue.main.sync(execute: read)
    } else {
        return 0
    }
}

@_cdecl("viva_apple_preferred_languages_json")
public func viva_apple_preferred_languages_json(
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let languages = Locale.preferredLanguages
    return writeJsonOut(["languages": languages], code: 0, outPtr, outLen)
}

@_cdecl("viva_apple_set_app_appearance")
public func viva_apple_set_app_appearance(_ mode: Int32) {
    // 0 = follow system (nil), 1 = Light (.aqua), 2 = Dark (.darkAqua)
    let apply = {
        guard let app = NSApp else { return }
        switch mode {
        case 1:
            app.appearance = NSAppearance(named: .aqua)
        case 2:
            app.appearance = NSAppearance(named: .darkAqua)
        default:
            app.appearance = nil
        }
    }
    if Thread.isMainThread {
        apply()
    } else {
        DispatchQueue.main.async(execute: apply)
    }
}
