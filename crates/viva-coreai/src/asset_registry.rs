//! Local CoreAI asset bundle discovery, SHA-256 digest verification, and
//! `CoreAIRuntime.AIModel.specialize` metadata caching under `~/.viva/coreai-assets/<model_id>/`.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};
use viva_apple_sys::{CoreAiAssetInspection, inspect_and_specialize_coreai_asset};

const CACHE_FILENAME: &str = "specialization_cache.json";
const DIGEST_FILENAME: &str = "sha256.txt";

/// Recognized CoreAI / CoreML / model bundle suffixes ordered by preference.
const BUNDLE_EXTENSIONS: &[&str] = &[
    "mlmodelc",
    "mlpackage",
    "coreai",
    "mlmodel",
    "onnx",
    "safetensors",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedSpecializationRecord {
    pub model_id: String,
    pub bundle_path: PathBuf,
    pub bundle_kind: String,
    pub sha256: String,
    pub expected_sha256: Option<String>,
    pub digest_verified: bool,
    pub cached_at_unix_sec: u64,
    pub inspection: CoreAiAssetInspection,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalAssetDescriptor {
    pub model_id: String,
    pub model_dir: PathBuf,
    pub bundle_path: Option<PathBuf>,
    pub bundle_kind: Option<String>,
    pub sha256: Option<String>,
    pub expected_sha256: Option<String>,
    pub digest_verified: Option<bool>,
    pub cached_specialization: Option<CachedSpecializationRecord>,
}

static MEMORY_SPECIALIZATION_CACHE: OnceLock<Mutex<HashMap<String, CachedSpecializationRecord>>> =
    OnceLock::new();

fn memory_cache() -> &'static Mutex<HashMap<String, CachedSpecializationRecord>> {
    MEMORY_SPECIALIZATION_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn unix_now_sec() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn validate_model_id(model_id: &str) -> Result<()> {
    if model_id.is_empty()
        || model_id.contains("..")
        || model_id.contains('/')
        || model_id.contains('\\')
    {
        bail!("Invalid CoreAI model_id '{model_id}'");
    }
    Ok(())
}

/// Returns the default local CoreAI asset root directory (`~/.viva/coreai-assets`).
pub fn default_assets_root() -> PathBuf {
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home).join(".viva").join("coreai-assets");
    }
    std::env::temp_dir().join("viva-coreai-assets")
}

/// Computes a deterministic SHA-256 hex digest for either a single file or a directory bundle
/// (such as `.mlmodelc/` or `.mlpackage/`).
pub fn compute_asset_sha256(path: &Path) -> Result<String> {
    if !path.exists() {
        bail!("CoreAI asset path does not exist: {}", path.display());
    }
    let mut hasher = Sha256::new();
    if path.is_file() {
        let bytes = fs::read(path)
            .with_context(|| format!("Failed to read asset file {}", path.display()))?;
        hasher.update(&bytes);
    } else if path.is_dir() {
        let mut rel_files = Vec::new();
        collect_dir_files(path, path, &mut rel_files)?;
        rel_files.sort();
        for rel in rel_files {
            let full = path.join(&rel);
            let rel_str = rel.to_string_lossy();
            let bytes = fs::read(&full)
                .with_context(|| format!("Failed to read bundle entry {}", full.display()))?;
            hasher.update(rel_str.as_bytes());
            hasher.update([0u8]);
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(&bytes);
        }
    } else {
        bail!(
            "Unsupported CoreAI asset filesystem entry: {}",
            path.display()
        );
    }
    Ok(hex::encode(hasher.finalize()))
}

fn collect_dir_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let entries =
        fs::read_dir(dir).with_context(|| format!("Failed to read dir {}", dir.display()))?;
    for entry in entries {
        let entry = entry?;
        let ft = entry.file_type()?;
        let p = entry.path();
        if ft.is_file() {
            let rel = p.strip_prefix(root).unwrap_or(&p).to_path_buf();
            out.push(rel);
        } else if ft.is_dir() {
            collect_dir_files(root, &p, out)?;
        }
    }
    Ok(())
}

/// Verifies that the computed SHA-256 of `path` matches `expected_hex` (case-insensitive).
pub fn verify_asset_sha256(path: &Path, expected_hex: &str) -> Result<(String, bool)> {
    let actual = compute_asset_sha256(path)?;
    let expected = expected_hex.trim().to_ascii_lowercase();
    let matched = !expected.is_empty() && actual == expected;
    Ok((actual, matched))
}

fn classify_bundle_kind(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| {
            if path.is_dir() {
                "coreai-bundle".to_string()
            } else {
                "binary".to_string()
            }
        })
}

/// Registry managing `~/.viva/coreai-assets/<model_id>/` bundles, SHA-256 verification,
/// and cached `CoreAIRuntime` specialization metadata.
#[derive(Debug, Clone)]
pub struct CoreAiAssetRegistry {
    root_dir: PathBuf,
}

impl CoreAiAssetRegistry {
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
        }
    }

    pub fn default_user_registry() -> Self {
        Self::new(default_assets_root())
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn model_dir(&self, model_id: &str) -> Result<PathBuf> {
        validate_model_id(model_id)?;
        Ok(self.root_dir.join(model_id))
    }

    /// Searches `<root_dir>/<model_id>/` for a `.mlmodelc`, `.mlpackage`, `.coreai`, or model file.
    pub fn locate_bundle(&self, model_id: &str) -> Result<Option<PathBuf>> {
        let dir = self.model_dir(model_id)?;
        if !dir.is_dir() {
            return Ok(None);
        }

        let mut candidates: Vec<(usize, PathBuf)> = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name == CACHE_FILENAME || name == DIGEST_FILENAME || name.starts_with('.') {
                continue;
            }
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                let ext_lc = ext.to_ascii_lowercase();
                if let Some(priority) = BUNDLE_EXTENSIONS.iter().position(|&e| e == ext_lc) {
                    candidates.push((priority, path));
                }
            }
        }
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        Ok(candidates.into_iter().next().map(|(_, p)| p))
    }

    /// Writes an expected SHA-256 hex digest to `<root_dir>/<model_id>/sha256.txt`.
    pub fn write_expected_digest(&self, model_id: &str, expected_hex: &str) -> Result<PathBuf> {
        let dir = self.model_dir(model_id)?;
        fs::create_dir_all(&dir)?;
        let digest_path = dir.join(DIGEST_FILENAME);
        let normalized = expected_hex.trim().to_ascii_lowercase();
        if normalized.len() != 64 || !normalized.chars().all(|c| c.is_ascii_hexdigit()) {
            bail!("Expected a 64-character SHA-256 hex digest, got '{expected_hex}'");
        }
        fs::write(&digest_path, format!("{normalized}\n"))?;
        Ok(digest_path)
    }

    /// Reads the expected SHA-256 digest from `<root_dir>/<model_id>/sha256.txt` if present.
    pub fn read_expected_digest(&self, model_id: &str) -> Option<String> {
        let dir = self.model_dir(model_id).ok()?;
        let content = fs::read_to_string(dir.join(DIGEST_FILENAME)).ok()?;
        let token = content
            .split_whitespace()
            .next()?
            .trim()
            .to_ascii_lowercase();
        if token.len() == 64 && token.chars().all(|c| c.is_ascii_hexdigit()) {
            Some(token)
        } else {
            None
        }
    }

    /// Loads cached specialization metadata from `<root_dir>/<model_id>/specialization_cache.json`.
    pub fn load_cached_specialization(&self, model_id: &str) -> Option<CachedSpecializationRecord> {
        let dir = self.model_dir(model_id).ok()?;
        let raw = fs::read_to_string(dir.join(CACHE_FILENAME)).ok()?;
        serde_json::from_str(&raw).ok()
    }

    fn save_cached_specialization(&self, record: &CachedSpecializationRecord) -> Result<()> {
        let dir = self.model_dir(&record.model_id)?;
        fs::create_dir_all(&dir)?;
        let cache_path = dir.join(CACHE_FILENAME);
        let json = serde_json::to_string_pretty(record)?;
        fs::write(cache_path, json)?;
        Ok(())
    }

    /// Inspects the local asset directory for `model_id` without invoking specialization.
    pub fn inspect_local_asset(&self, model_id: &str) -> Result<LocalAssetDescriptor> {
        let model_dir = self.model_dir(model_id)?;
        let bundle_path = self.locate_bundle(model_id)?;
        let expected_sha256 = self.read_expected_digest(model_id);
        let cached_specialization = self.load_cached_specialization(model_id);

        let (bundle_kind, sha256, digest_verified) = if let Some(ref bp) = bundle_path {
            let kind = classify_bundle_kind(bp);
            let actual = compute_asset_sha256(bp)?;
            let verified = expected_sha256.as_ref().map(|exp| exp == &actual);
            (Some(kind), Some(actual), verified)
        } else {
            (None, None, None)
        };

        Ok(LocalAssetDescriptor {
            model_id: model_id.to_string(),
            model_dir,
            bundle_path,
            bundle_kind,
            sha256,
            expected_sha256,
            digest_verified,
            cached_specialization,
        })
    }

    /// Verifies the local or explicit CoreAI asset bundle via SHA-256 and returns cached
    /// `CoreAIRuntime` specialization metadata, calling `viva_apple_sys::inspect_and_specialize_coreai_asset`
    /// only on cache miss or bundle content change.
    pub fn inspect_and_specialize_cached(
        &self,
        model_id: &str,
        explicit_bundle: Option<&Path>,
        expected_sha256: Option<&str>,
    ) -> Result<CachedSpecializationRecord> {
        validate_model_id(model_id)?;
        let bundle_path = match explicit_bundle {
            Some(p) => p.to_path_buf(),
            None => self.locate_bundle(model_id)?.ok_or_else(|| {
                anyhow::anyhow!(
                    "No local CoreAI bundle found under {}/{model_id}/",
                    self.root_dir.display()
                )
            })?,
        };

        let expected = expected_sha256
            .map(|s| s.trim().to_ascii_lowercase())
            .or_else(|| self.read_expected_digest(model_id));

        if !bundle_path.exists() {
            let inspection = inspect_and_specialize_coreai_asset(&bundle_path)?;
            return Ok(CachedSpecializationRecord {
                model_id: model_id.to_string(),
                bundle_kind: classify_bundle_kind(&bundle_path),
                bundle_path,
                sha256: String::new(),
                expected_sha256: expected,
                digest_verified: false,
                cached_at_unix_sec: unix_now_sec(),
                inspection,
            });
        }

        let actual_sha256 = compute_asset_sha256(&bundle_path)?;
        let digest_verified = match expected {
            Some(ref exp) => {
                if exp != &actual_sha256 {
                    bail!(
                        "SHA-256 digest mismatch for CoreAI model '{model_id}' at {}: expected {exp}, got {actual_sha256}",
                        bundle_path.display()
                    );
                }
                true
            }
            None => true,
        };

        let mem_key = format!(
            "{}::{}::{}::{}",
            self.root_dir.display(),
            model_id,
            bundle_path.display(),
            actual_sha256
        );
        if let Ok(guard) = memory_cache().lock()
            && let Some(hit) = guard.get(&mem_key)
        {
            return Ok(hit.clone());
        }

        if let Some(disk_hit) = self.load_cached_specialization(model_id)
            && disk_hit.sha256 == actual_sha256
            && disk_hit.bundle_path == bundle_path
        {
            if let Ok(mut guard) = memory_cache().lock() {
                guard.insert(mem_key, disk_hit.clone());
            }
            return Ok(disk_hit);
        }

        let inspection = inspect_and_specialize_coreai_asset(&bundle_path)?;
        let record = CachedSpecializationRecord {
            model_id: model_id.to_string(),
            bundle_kind: classify_bundle_kind(&bundle_path),
            bundle_path,
            sha256: actual_sha256,
            expected_sha256: expected,
            digest_verified,
            cached_at_unix_sec: unix_now_sec(),
            inspection,
        };

        // Best-effort disk cache write (never fail inference if ~/.viva is read-only).
        let _ = self.save_cached_specialization(&record);
        if let Ok(mut guard) = memory_cache().lock() {
            guard.insert(mem_key, record.clone());
        }
        Ok(record)
    }

    /// Lists all local asset entries present in `<root_dir>`.
    pub fn list_installed_assets(&self) -> Result<Vec<LocalAssetDescriptor>> {
        if !self.root_dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut model_ids = Vec::new();
        for entry in fs::read_dir(&self.root_dir)? {
            let entry = entry?;
            if entry.file_type()?.is_dir()
                && let Some(name) = entry.file_name().to_str()
                && validate_model_id(name).is_ok()
            {
                model_ids.push(name.to_string());
            }
        }
        model_ids.sort();
        let mut out = Vec::with_capacity(model_ids.len());
        for id in model_ids {
            out.push(self.inspect_local_asset(&id)?);
        }
        Ok(out)
    }
}
