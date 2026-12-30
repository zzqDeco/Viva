//! Integration tests for `viva validate` covering:
//! 1. Probed real on-disk media duration overruns (`FC2003`)
//! 2. Raw HTML diagnostics on standalone & secondary `.html` timelines (`FC1118`, deduped)
//! 3. Structured JSON `FC1008` reporting for self-closed non-void tags.

use serde_json::Value;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use viva_render::{MIX_SAMPLE_RATE, write_wav_pcm16_stereo};
use viva_timeline::ProjectWorkspace;

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "viva-cli-validate-{prefix}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp test directory");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_test_wav(path: &Path, duration_sec: f64) {
    let total_frames = (f64::from(MIX_SAMPLE_RATE) * duration_sec).round() as usize;
    let mut samples = Vec::with_capacity(total_frames);
    for i in 0..total_frames {
        let t = i as f32 / MIX_SAMPLE_RATE as f32;
        let v = (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.25;
        samples.push([v, v]);
    }
    write_wav_pcm16_stereo(path, &samples, MIX_SAMPLE_RATE).expect("write test WAV");
}

fn run_viva_validate(args: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_viva"))
        .arg("validate")
        .args(args)
        .output()
        .expect("spawn viva validate");
    assert!(
        output.status.success(),
        "viva validate failed (status={:?})\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "viva validate stdout is not valid JSON: {e}\nstdout:\n{}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn assert_no_duplicate_diagnostics(diags: &[Value]) {
    let mut seen = HashSet::new();
    for d in diags {
        let key = (
            d["code"].as_str().unwrap_or_default().to_string(),
            d["target_id"].as_str().map(str::to_string),
            d["message"].as_str().unwrap_or_default().to_string(),
        );
        assert!(
            seen.insert(key.clone()),
            "duplicate diagnostic emitted: {key:?}"
        );
    }
}

#[test]
fn validate_cli_probed_wav_overrun_emits_fc2003() {
    let tmp = TempDirGuard::new("fc2003");
    let ws =
        ProjectWorkspace::init_or_open(tmp.path(), "Validate FC2003").expect("init temp project");

    // Write a real 0.5s WAV file on disk without adding it to `.viva/media-map.json`
    let wav_path = ws.root.join("media/short.wav");
    write_test_wav(&wav_path, 0.5);

    // Put a 3.0s <audio> clip referencing @project/media/short.wav in the active timeline
    let timeline_html = r#"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="fc-format-version" content="2">
  <meta name="fc-fps" content="30">
  <title>Probed WAV Overrun Test</title>
</head>
<body>
  <main id="film" data-composition-id="main" data-width="1920" data-height="1080" data-start="0" data-duration="3.000">
    <section id="audio-1" data-fc-track-name="Audio">
      <audio id="aud-overrun" class="clip" src="@project/media/short.wav" data-media-start="0.000" data-start="0.000" data-duration="3.000"></audio>
    </section>
  </main>
</body>
</html>
"#;
    fs::write(ws.active_timeline_path(), timeline_html).expect("write active timeline");

    // Positional project directory invocation: `viva validate <proj>`
    let proj_arg = ws.root.to_string_lossy().into_owned();
    let json = run_viva_validate(&[&proj_arg]);
    assert!(
        !json["bundle_hash"].as_str().unwrap_or_default().is_empty(),
        "expected non-empty bundle_hash, got {json}"
    );
    let diags = json["diagnostics"]
        .as_array()
        .expect("diagnostics must be an array");
    assert_no_duplicate_diagnostics(diags);
    assert!(
        diags
            .iter()
            .any(|d| d["code"] == "FC2003" && d["target_id"] == "aud-overrun"),
        "expected FC2003 diagnostic for aud-overrun, got: {diags:#?}"
    );

    // Legacy `--project <proj>` flag remains supported and produces identical FC2003 detection
    let flag_json = run_viva_validate(&["--project", &proj_arg]);
    let flag_diags = flag_json["diagnostics"]
        .as_array()
        .expect("diagnostics must be an array");
    assert!(
        flag_diags
            .iter()
            .any(|d| d["code"] == "FC2003" && d["target_id"] == "aud-overrun"),
        "expected FC2003 with --project flag, got: {flag_diags:#?}"
    );
}

#[test]
fn validate_cli_standalone_and_secondary_html_emits_fc1118() {
    let tmp = TempDirGuard::new("fc1118");

    // 1. Standalone `.html` file containing an unknown `data-fc-bogus="1"` attribute
    let standalone_html_path = tmp.path().join("standalone.html");
    let standalone_html = r#"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="fc-format-version" content="2">
  <meta name="fc-fps" content="30">
  <title>Standalone Raw HTML Lint</title>
</head>
<body>
  <main id="film" data-composition-id="standalone" data-width="1920" data-height="1080" data-start="0" data-duration="2.000" data-fc-bogus="1">
    <section id="video-1" data-fc-track-name="Main">
      <video id="clip-1" class="clip" src="@project/media/nonexistent-placeholder.mp4" data-media-start="0.000" data-start="0.000" data-duration="2.000"></video>
    </section>
  </main>
</body>
</html>
"#;
    fs::write(&standalone_html_path, standalone_html).expect("write standalone.html");

    let standalone_arg = standalone_html_path.to_string_lossy().into_owned();
    let json = run_viva_validate(&[&standalone_arg]);
    let diags = json["diagnostics"]
        .as_array()
        .expect("diagnostics must be an array");
    assert_no_duplicate_diagnostics(diags);
    assert!(
        diags.iter().any(|d| d["code"] == "FC1118"),
        "expected FC1118 for standalone.html unknown data-fc-bogus attr, got: {diags:#?}"
    );

    // 2. Non-default secondary sequence `<proj>/source/timelines/seq2.html` verifies both raw HTML
    //    diagnostics (`FC1118`) and inferred project-root media probing (`FC2003`).
    let proj_root = tmp.path().join("proj");
    let ws = ProjectWorkspace::init_or_open(&proj_root, "Secondary Sequence Test")
        .expect("init secondary sequence project");
    write_test_wav(&ws.root.join("media/short.wav"), 0.5);

    let seq2_path = ws.root.join("source/timelines/seq2.html");
    let seq2_html = r#"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="fc-format-version" content="2">
  <meta name="fc-fps" content="30">
  <title>Secondary Sequence</title>
</head>
<body>
  <main id="film2" data-composition-id="seq2" data-width="1920" data-height="1080" data-start="0" data-duration="3.000">
    <section id="audio-1" data-fc-track-name="Audio" data-fc-bogus="1">
      <audio id="seq2-aud" class="clip" src="@project/media/short.wav" data-media-start="0.000" data-start="0.000" data-duration="3.000"></audio>
    </section>
  </main>
</body>
</html>
"#;
    fs::write(&seq2_path, seq2_html).expect("write seq2.html");

    let seq2_arg = seq2_path.to_string_lossy().into_owned();
    let seq2_json = run_viva_validate(&[&seq2_arg]);
    let seq2_diags = seq2_json["diagnostics"]
        .as_array()
        .expect("diagnostics must be an array");
    assert_no_duplicate_diagnostics(seq2_diags);
    assert!(
        seq2_diags.iter().any(|d| d["code"] == "FC1118"),
        "expected FC1118 on secondary seq2.html, got: {seq2_diags:#?}"
    );
    assert!(
        seq2_diags
            .iter()
            .any(|d| d["code"] == "FC2003" && d["target_id"] == "seq2-aud"),
        "expected FC2003 via inferred workspace root on seq2.html, got: {seq2_diags:#?}"
    );
}

#[test]
fn validate_cli_self_closed_tag_emits_fc1008() {
    let tmp = TempDirGuard::new("fc1008");
    let html_path = tmp.path().join("self_closed.html");
    let html = r#"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="fc-format-version" content="2">
  <meta name="fc-fps" content="30">
  <title>Self-Closed Tag Test</title>
</head>
<body>
  <main id="film" data-composition-id="main" data-width="1920" data-height="1080" data-start="0" data-duration="2.000">
    <section id="video-1" data-fc-track-name="Main">
      <video id="v1" src="a.mp4"/>
    </section>
  </main>
</body>
</html>
"#;
    fs::write(&html_path, html).expect("write self_closed.html");

    let html_arg = html_path.to_string_lossy().into_owned();
    let json = run_viva_validate(&[&html_arg]);
    assert_eq!(
        json["bundle_hash"].as_str(),
        Some(""),
        "expected empty bundle_hash on FC1008 parse error, got: {json}"
    );
    let diags = json["diagnostics"]
        .as_array()
        .expect("diagnostics must be an array");
    assert_no_duplicate_diagnostics(diags);
    assert!(
        diags
            .iter()
            .any(|d| d["code"] == "FC1008" && d["severity"] == "Error"),
        "expected structured FC1008 error diagnostic, got: {diags:#?}"
    );
}
