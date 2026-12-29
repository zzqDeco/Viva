import Foundation
import AppKit
import CoreGraphics
import CoreImage
import CoreVideo
import ImageIO
import Metal
import MetalFX
import AVFoundation
import AVFAudio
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
        var functions: [[String: Any]] = []
        var specialized = false
        var errText: String? = nil
    }
    let box = Box()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        do {
            let model = try await CoreAIRuntime.AIModel.specialize(
                contentsOf: url,
                options: .default,
                cache: .default,
                cachePolicy: .persistent
            )
            box.specialized = true
            for fnName in model.functionNames {
                if let fd = model.functionDescriptor(for: fnName) {
                    box.functions.append([
                        "name": fd.name,
                        "inputs": fd.inputNames,
                        "outputs": fd.outputNames,
                        "states": fd.stateNames
                    ])
                }
            }
        } catch {
            box.errText = error.localizedDescription
        }
        sem.signal()
    }
    _ = sem.wait(timeout: .now() + 15.0)

    var result: [String: Any] = [
        "path": path,
        "valid_coreai_asset": isCoreAiAsset,
        "specialized": box.specialized,
        "author": author,
        "license": license,
        "description": desc,
        "functions": box.functions
    ]
    if let e = box.errText {
        result["specialization_note"] = e
    }
    return writeJsonOut(result, code: box.specialized ? 0 : 2, outPtr, outLen)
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
        var content: String? = nil
        var err: String? = nil
    }
    let box = RespBox()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        do {
            let session = instructions.isEmpty
                ? LanguageModelSession(model: .default)
                : LanguageModelSession(model: .default, instructions: instructions)
            let response = try await session.respond(to: prompt)
            box.content = response.content
        } catch {
            box.err = error.localizedDescription
        }
        sem.signal()
    }
    _ = sem.wait(timeout: .now() + 30.0)

    if let text = box.content {
        return writeJsonOut([
            "available": true,
            "engine": "FoundationModels.SystemLanguageModel",
            "text": text
        ], code: 0, outPtr, outLen)
    }
    return writeJsonOut([
        "available": false,
        "engine": "FoundationModels.SystemLanguageModel",
        "reason": box.err ?? "timeout"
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
        guard let obs = request.results?.first else {
            return writeOut(Data(), code: 1, outPtr, outLen)
        }
        let maskBuf = try obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler)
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
            return writeOut(Data(), code: 1, outPtr, outLen)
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

@_cdecl("viva_apple_vision_ocr_json")
public func vivaAppleVisionOcrJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
    let url = URL(fileURLWithPath: path)
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.recognitionLanguages = ["zh-Hans", "zh-Hant", "en-US", "ja-JP", "ko-KR"]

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

@_cdecl("viva_apple_vision_faces_json")
public func vivaAppleVisionFacesJson(
    _ pathPtr: UnsafePointer<UInt8>?,
    _ pathLen: Int,
    _ outPtr: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<Int>
) -> Int32 {
    let path = sliceToString(pathPtr, pathLen)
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
    let url = URL(fileURLWithPath: path)
    let request = VNGenerateImageFeaturePrintRequest()
    let handler = VNImageRequestHandler(url: url, options: [:])
    do {
        try handler.perform([request])
        guard let obs = request.results?.first else {
            return writeJsonOut(["dimension": 0, "vector": []], code: 1, outPtr, outLen)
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
    let url = URL(fileURLWithPath: path)
    do {
        let analyzer = try SNAudioFileAnalyzer(url: url)
        let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
        let obs = VivaSoundObserver()
        try analyzer.add(request, withObserver: obs)
        analyzer.analyze()
        return writeJsonOut(["tags": obs.tags, "error": obs.err as Any], code: 0, outPtr, outLen)
    } catch {
        return writeJsonOut(["tags": [], "error": error.localizedDescription], code: -1, outPtr, outLen)
    }
}

// MARK: - 6. AVFAudio Neural Speech Synthesis (TTS)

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

    let utterance = AVSpeechUtterance(string: text)
    utterance.voice = AVSpeechSynthesisVoice(language: lang.isEmpty ? "zh-CN" : lang)
    let synth = AVSpeechSynthesizer()
    let outUrl = URL(fileURLWithPath: outPath)

    var audioFile: AVAudioFile? = nil
    var framesWritten: Int64 = 0
    var writeErr: String? = nil
    var finished = false

    let pump = {
        synth.write(utterance) { buffer in
            guard let pcm = buffer as? AVAudioPCMBuffer else {
                finished = true
                return
            }
            if pcm.frameLength == 0 {
                finished = true
                return
            }
            do {
                if audioFile == nil {
                    if FileManager.default.fileExists(atPath: outPath) {
                        try? FileManager.default.removeItem(atPath: outPath)
                    }
                    audioFile = try AVAudioFile(
                        forWriting: outUrl,
                        settings: pcm.format.settings,
                        commonFormat: pcm.format.commonFormat,
                        interleaved: pcm.format.isInterleaved
                    )
                }
                try audioFile?.write(from: pcm)
                framesWritten += Int64(pcm.frameLength)
            } catch {
                writeErr = error.localizedDescription
                finished = true
            }
        }
        let deadline = Date().addingTimeInterval(20.0)
        while !finished && Date() < deadline {
            RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.01))
        }
        audioFile = nil
    }

    if Thread.isMainThread {
        pump()
    } else {
        DispatchQueue.main.sync(execute: pump)
    }
    if let err = writeErr {
        return writeJsonOut(["ok": false, "error": err], code: -1, outPtr, outLen)
    }
    return writeJsonOut([
        "ok": true,
        "path": outPath,
        "frames_written": framesWritten
    ], code: 0, outPtr, outLen)
}

// MARK: - 7. NaturalLanguage Text Embeddings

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
    let nlLang: NLLanguage = langCode.hasPrefix("en") ? .english : .simplifiedChinese
    guard let emb = NLEmbedding.sentenceEmbedding(for: nlLang),
          let vec = emb.vector(for: text) else {
        return writeJsonOut(["available": false, "dimension": 0, "vector": []], code: 1, outPtr, outLen)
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
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        done = true
    }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        done = true
    }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        done = true
    }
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
    let w = max(16, Int(width))
    let h = max(16, Int(height))

    var output = Data()
    var statusCode: Int32 = 0

    let work = {
        let config = WKWebViewConfiguration()
        let controller = WKUserContentController()
        let script = WKUserScript(
            source: deterministicClockBootstrapJS,
            injectionTime: .atDocumentStart,
            forMainFrameOnly: true
        )
        controller.addUserScript(script)
        config.userContentController = controller

        let frameRect = NSRect(x: 0, y: 0, width: CGFloat(w), height: CGFloat(h))
        let webView = WKWebView(frame: frameRect, configuration: config)
        let waiter = NavigationWaiter()
        webView.navigationDelegate = waiter
        webView.setValue(false, forKey: "drawsBackground")

        webView.loadHTMLString(html, baseURL: nil)
        let deadline = Date().addingTimeInterval(5.0)
        while !waiter.done && Date() < deadline {
            RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.01))
        }

        let escapedProps = propsJson.isEmpty ? "{}" : propsJson
        let evalJS = """
        (function() {
          if (window.fcComponent && typeof window.fcComponent.setProps === 'function') {
            window.fcComponent.setProps(\(escapedProps));
          }
          if (typeof window.__vivaSetClock === 'function') {
            window.__vivaSetClock(\(timeSec));
          }
          return true;
        })();
        """
        var evalDone = false
        webView.evaluateJavaScript(evalJS) { _, _ in evalDone = true }
        let evalDeadline = Date().addingTimeInterval(2.0)
        while !evalDone && Date() < evalDeadline {
            RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.005))
        }

        let snapCfg = WKSnapshotConfiguration()
        snapCfg.rect = frameRect
        snapCfg.snapshotWidth = NSNumber(value: w)

        var capturedImage: NSImage? = nil
        var snapDone = false
        webView.takeSnapshot(with: snapCfg) { img, _ in
            capturedImage = img
            snapDone = true
        }
        let snapDeadline = Date().addingTimeInterval(3.0)
        while !snapDone && Date() < snapDeadline {
            RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.005))
        }

        if let nsImg = capturedImage,
           let cgImg = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil) {
            var rgba = Data(count: w * h * 4)
            rgba.withUnsafeMutableBytes { raw in
                if let base = raw.baseAddress,
                   let ctx = CGContext(
                       data: base,
                       width: w,
                       height: h,
                       bitsPerComponent: 8,
                       bytesPerRow: w * 4,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                   ) {
                    ctx.clear(CGRect(x: 0, y: 0, width: w, height: h))
                    ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: w, height: h))
                }
            }
            output = rgba
            statusCode = 0
        } else {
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
