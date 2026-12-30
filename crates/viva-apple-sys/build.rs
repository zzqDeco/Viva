use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=swift/VivaAppleBridge.swift");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let lib_path = out_dir.join("libviva_apple_bridge.a");

    let sdk_candidates = [
        "/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk",
        "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
        "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
    ];
    let sdk = sdk_candidates
        .iter()
        .find(|p| Path::new(p).exists())
        .copied()
        .expect("No macOS SDK found on this machine");

    let swiftc_candidates = [
        "/Library/Developer/CommandLineTools/usr/bin/swiftc",
        "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/swiftc",
        "swiftc",
    ];
    let swiftc = swiftc_candidates
        .iter()
        .find(|p| **p == "swiftc" || Path::new(p).exists())
        .copied()
        .unwrap_or("swiftc");

    let module_cache = out_dir.join("swift-module-cache");
    let _ = std::fs::create_dir_all(&module_cache);

    let status = Command::new(swiftc)
        .args([
            "-sdk",
            sdk,
            "-target",
            "arm64-apple-macosx27.0",
            "-O",
            "-parse-as-library",
            "-emit-library",
            "-static",
            "-module-name",
            "VivaAppleBridge",
            "-module-cache-path",
        ])
        .arg(&module_cache)
        .arg("swift/VivaAppleBridge.swift")
        .arg("-o")
        .arg(&lib_path)
        .status()
        .expect("Failed to invoke swiftc for VivaAppleBridge.swift");

    if !status.success() {
        panic!("swiftc compilation of VivaAppleBridge.swift failed with {status}");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=viva_apple_bridge");

    for search in [
        "/Library/Developer/CommandLineTools/usr/lib/swift/macosx",
        "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift/macosx",
        "/usr/lib/swift",
    ] {
        if Path::new(search).exists() {
            println!("cargo:rustc-link-search=native={search}");
        }
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");

    for fw in [
        "Foundation",
        "AppKit",
        "CryptoKit",
        "CoreFoundation",
        "CoreGraphics",
        "CoreText",
        "CoreImage",
        "CoreVideo",
        "CoreMedia",
        "ImageIO",
        "UniformTypeIdentifiers",
        "Accelerate",
        "Metal",
        "MetalFX",
        "AVFoundation",
        "AVFAudio",
        "AudioToolbox",
        "VideoToolbox",
        "Vision",
        "Speech",
        "SoundAnalysis",
        "NaturalLanguage",
        "CoreML",
        "CoreAI",
        "FoundationModels",
        "MediaIntelligence",
        "WebKit",
    ] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
}
