//! Local CoreAI asset bundle discovery, SHA-256 digest verification, and
//! `CoreAIRuntime.AIModel.specialize` metadata caching under `~/.viva/coreai-assets/<model_id>/`.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};
use viva_apple_sys::{CoreAiAssetInspection, inspect_and_specialize_coreai_asset};

const CACHE_FILENAME: &str = "specialization_cache.json";
const DIGEST_FILENAME: &str = "sha256.txt";
const EXTERNAL_CACHE_DIR: &str = "_external";
const HASH_BUFFER_SIZE: usize = 64 * 1024;
const MAX_BUNDLE_DIR_DEPTH: usize = 64;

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
        || model_id == EXTERNAL_CACHE_DIR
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

fn hash_file_streaming(
    path: &Path,
    hasher: &mut Sha256,
    buf: &mut [u8],
    include_len_prefix: bool,
) -> Result<()> {
    let mut file = fs::File::open(path)
        .with_context(|| format!("Failed to open asset file {}", path.display()))?;
    let expected_len = if include_len_prefix {
        let len = file
            .metadata()
            .with_context(|| format!("Failed to stat asset file {}", path.display()))?
            .len();
        hasher.update(len.to_le_bytes());
        Some(len)
    } else {
        None
    };

    let mut total_read = 0u64;
    loop {
        match file.read(buf) {
            Ok(0) => break,
            Ok(n) => {
                hasher.update(&buf[..n]);
                total_read += n as u64;
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("Failed to read asset file {}", path.display()));
            }
        }
    }

    if let Some(expected_len) = expected_len
        && total_read != expected_len
    {
        bail!(
            "CoreAI bundle entry {} changed size during hashing (expected {expected_len} bytes, read {total_read} bytes)",
            path.display()
        );
    }
    Ok(())
}

/// Computes a deterministic SHA-256 hex digest for either a single file or a directory bundle
/// (such as `.mlmodelc/` or `.mlpackage/`), streaming file contents in 64 KB chunks and safely
/// resolving symlinks with cycle detection.
pub fn compute_asset_sha256(path: &Path) -> Result<String> {
    let sym_meta = fs::symlink_metadata(path).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            anyhow::anyhow!("CoreAI asset path does not exist: {}", path.display())
        } else {
            anyhow::Error::new(err).context(format!(
                "Failed to inspect CoreAI asset path {}",
                path.display()
            ))
        }
    })?;

    let meta = if sym_meta.file_type().is_symlink() {
        fs::metadata(path).with_context(|| {
            format!(
                "Failed to resolve CoreAI asset symlink {} (broken link or symlink loop)",
                path.display()
            )
        })?
    } else {
        sym_meta
    };

    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_BUFFER_SIZE];

    if meta.is_file() {
        hash_file_streaming(path, &mut hasher, &mut buf, false)?;
    } else if meta.is_dir() {
        let canonical_root = fs::canonicalize(path).with_context(|| {
            format!(
                "Failed to canonicalize CoreAI asset bundle directory {}",
                path.display()
            )
        })?;
        let mut ancestors = HashSet::new();
        ancestors.insert(canonical_root);

        let mut rel_files = Vec::new();
        collect_dir_files(path, path, &mut ancestors, 0, &mut rel_files)?;
        rel_files.sort();
        for rel in rel_files {
            let full = path.join(&rel);
            let rel_str = rel.to_string_lossy();
            hasher.update(rel_str.as_bytes());
            hasher.update([0u8]);
            hash_file_streaming(&full, &mut hasher, &mut buf, true)?;
        }
    } else {
        bail!(
            "Unsupported CoreAI asset filesystem entry: {}",
            path.display()
        );
    }
    Ok(hex::encode(hasher.finalize()))
}

fn collect_dir_files(
    root: &Path,
    dir: &Path,
    ancestors: &mut HashSet<PathBuf>,
    depth: usize,
    out: &mut Vec<PathBuf>,
) -> Result<()> {
    if depth >= MAX_BUNDLE_DIR_DEPTH {
        bail!(
            "CoreAI asset bundle directory nesting exceeded maximum depth ({MAX_BUNDLE_DIR_DEPTH}) at {}",
            dir.display()
        );
    }

    let entries =
        fs::read_dir(dir).with_context(|| format!("Failed to read dir {}", dir.display()))?;
    let mut child_paths = Vec::new();
    for entry in entries {
        let entry = entry?;
        child_paths.push(entry.path());
    }
    child_paths.sort();

    for p in child_paths {
        let sym_meta = fs::symlink_metadata(&p)
            .with_context(|| format!("Failed to inspect bundle entry {}", p.display()))?;
        let ft = sym_meta.file_type();
        if ft.is_file() {
            let rel = p
                .strip_prefix(root)
                .with_context(|| {
                    format!(
                        "Failed to compute relative path for {} under {}",
                        p.display(),
                        root.display()
                    )
                })?
                .to_path_buf();
            out.push(rel);
        } else if ft.is_dir() {
            let canonical_dir = fs::canonicalize(&p).with_context(|| {
                format!("Failed to canonicalize bundle directory {}", p.display())
            })?;
            if !ancestors.insert(canonical_dir.clone()) {
                bail!(
                    "Directory cycle detected while hashing CoreAI asset bundle: {} -> {}",
                    p.display(),
                    canonical_dir.display()
                );
            }
            let res = collect_dir_files(root, &p, ancestors, depth + 1, out);
            ancestors.remove(&canonical_dir);
            res?;
        } else if ft.is_symlink() {
            let canonical_target = fs::canonicalize(&p).with_context(|| {
                format!(
                    "Failed to resolve symlink {} in CoreAI asset bundle (broken link or symlink loop)",
                    p.display()
                )
            })?;
            let target_meta = fs::metadata(&canonical_target).with_context(|| {
                format!(
                    "Failed to inspect resolved symlink target {} for {}",
                    canonical_target.display(),
                    p.display()
                )
            })?;
            if target_meta.is_file() {
                let rel = p
                    .strip_prefix(root)
                    .with_context(|| {
                        format!(
                            "Failed to compute relative path for symlink {} under {}",
                            p.display(),
                            root.display()
                        )
                    })?
                    .to_path_buf();
                out.push(rel);
            } else if target_meta.is_dir() {
                if !ancestors.insert(canonical_target.clone()) {
                    bail!(
                        "Symlink directory cycle detected while hashing CoreAI asset bundle: {} -> {}",
                        p.display(),
                        canonical_target.display()
                    );
                }
                let res = collect_dir_files(root, &p, ancestors, depth + 1, out);
                ancestors.remove(&canonical_target);
                res?;
            } else {
                bail!(
                    "Unsupported symlink target filesystem entry in CoreAI asset bundle: {} -> {}",
                    p.display(),
                    canonical_target.display()
                );
            }
        } else {
            bail!(
                "Unsupported filesystem entry in CoreAI asset bundle: {}",
                p.display()
            );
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

    /// Returns `<root_dir>/_external/<sha256>` for isolated external bundle specialization caches.
    pub fn external_cache_dir(&self, sha256: &str) -> Result<PathBuf> {
        let normalized = sha256.trim().to_ascii_lowercase();
        if normalized.len() != 64 || !normalized.chars().all(|c| c.is_ascii_hexdigit()) {
            bail!("Expected a 64-character SHA-256 hex digest, got '{sha256}'");
        }
        Ok(self.root_dir.join(EXTERNAL_CACHE_DIR).join(normalized))
    }

    /// Returns `true` only when `bundle_path` resides inside `<root_dir>/<model_id>/`.
    fn is_bundle_inside_model_dir(&self, model_id: &str, bundle_path: &Path) -> bool {
        let Ok(model_dir) = self.model_dir(model_id) else {
            return false;
        };
        let Ok(canon_model_dir) = fs::canonicalize(&model_dir) else {
            return false;
        };
        // Check the bundle's containing directory when `bundle_path` names a leaf entry so
        // symlinks placed inside `<root_dir>/<model_id>/` stay treated as local bundles while
        // `..` traversal paths pointing outside `<root_dir>/<model_id>/` resolve externally.
        if bundle_path.file_name().is_some()
            && let Some(parent) = bundle_path.parent()
            && let Ok(canon_parent) = fs::canonicalize(parent)
            && canon_parent.starts_with(&canon_model_dir)
        {
            return true;
        }
        if let Ok(canon_bundle) = fs::canonicalize(bundle_path) {
            return canon_bundle.starts_with(&canon_model_dir);
        }
        false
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

    fn load_cached_specialization_from_dir(cache_dir: &Path) -> Option<CachedSpecializationRecord> {
        let cache_path = cache_dir.join(CACHE_FILENAME);
        let raw = fs::read_to_string(&cache_path).ok()?;
        let mut record: CachedSpecializationRecord = serde_json::from_str(&raw).ok()?;
        if !record.inspection.specialized {
            let _ = fs::remove_file(&cache_path);
            return None;
        }
        if record.expected_sha256.is_none() {
            record.digest_verified = false;
        }
        Some(record)
    }

    fn save_cached_specialization_to_dir(
        cache_dir: &Path,
        record: &CachedSpecializationRecord,
    ) -> Result<()> {
        if !record.inspection.specialized {
            return Ok(());
        }
        fs::create_dir_all(cache_dir)?;
        let cache_path = cache_dir.join(CACHE_FILENAME);
        let json = serde_json::to_string_pretty(record)?;
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = cache_dir.join(format!(
            ".{CACHE_FILENAME}.{}.{seq}.tmp",
            std::process::id()
        ));
        if let Err(err) = fs::write(&tmp_path, json) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        if let Err(err) = fs::rename(&tmp_path, &cache_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        Ok(())
    }

    /// Loads cached specialization metadata from `<root_dir>/<model_id>/specialization_cache.json`.
    ///
    /// Stale entries with `inspection.specialized == false` are ignored and best-effort evicted
    /// from disk so failed specialization attempts never pollute the cache.
    pub fn load_cached_specialization(&self, model_id: &str) -> Option<CachedSpecializationRecord> {
        let dir = self.model_dir(model_id).ok()?;
        Self::load_cached_specialization_from_dir(&dir)
    }

    /// Loads cached specialization metadata for an external bundle from
    /// `<root_dir>/_external/<sha256>/specialization_cache.json`.
    pub fn load_external_cached_specialization(
        &self,
        sha256: &str,
    ) -> Option<CachedSpecializationRecord> {
        let dir = self.external_cache_dir(sha256).ok()?;
        Self::load_cached_specialization_from_dir(&dir)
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
        self.inspect_and_specialize_cached_with(
            model_id,
            explicit_bundle,
            expected_sha256,
            inspect_and_specialize_coreai_asset,
        )
    }

    fn inspect_and_specialize_cached_with<F>(
        &self,
        model_id: &str,
        explicit_bundle: Option<&Path>,
        expected_sha256: Option<&str>,
        inspect_fn: F,
    ) -> Result<CachedSpecializationRecord>
    where
        F: FnOnce(&Path) -> Result<CoreAiAssetInspection>,
    {
        validate_model_id(model_id)?;
        let (bundle_path, is_external) = match explicit_bundle {
            Some(p) => (
                p.to_path_buf(),
                !self.is_bundle_inside_model_dir(model_id, p),
            ),
            None => {
                let p = self.locate_bundle(model_id)?.ok_or_else(|| {
                    anyhow::anyhow!(
                        "No local CoreAI bundle found under {}/{model_id}/",
                        self.root_dir.display()
                    )
                })?;
                (p, false)
            }
        };

        let expected = expected_sha256
            .map(|s| s.trim().to_ascii_lowercase())
            .or_else(|| {
                if is_external {
                    None
                } else {
                    self.read_expected_digest(model_id)
                }
            });

        if !bundle_path.exists() {
            let inspection = inspect_fn(&bundle_path)?;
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
            None => false,
        };

        let cache_dir = if is_external {
            self.external_cache_dir(&actual_sha256)?
        } else {
            self.model_dir(model_id)?
        };

        let mem_key = format!(
            "{}::{}::{}::{}",
            self.root_dir.display(),
            model_id,
            bundle_path.display(),
            actual_sha256
        );
        if let Ok(mut guard) = memory_cache().lock()
            && let Some(hit) = guard.get(&mem_key).cloned()
        {
            if hit.inspection.specialized {
                let mut record = hit;
                record.expected_sha256 = expected;
                record.digest_verified = digest_verified;
                return Ok(record);
            }
            guard.remove(&mem_key);
        }

        if let Some(mut disk_hit) = Self::load_cached_specialization_from_dir(&cache_dir)
            && disk_hit.inspection.specialized
            && disk_hit.sha256 == actual_sha256
            && (is_external || disk_hit.bundle_path == bundle_path)
        {
            disk_hit.model_id = model_id.to_string();
            disk_hit.bundle_path = bundle_path;
            disk_hit.bundle_kind = classify_bundle_kind(&disk_hit.bundle_path);
            disk_hit.inspection.path = disk_hit.bundle_path.to_string_lossy().into_owned();
            disk_hit.expected_sha256 = expected;
            disk_hit.digest_verified = digest_verified;
            if let Ok(mut guard) = memory_cache().lock() {
                guard.insert(mem_key, disk_hit.clone());
            }
            return Ok(disk_hit);
        }

        let inspection = inspect_fn(&bundle_path)?;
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

        if record.inspection.specialized {
            // Best-effort disk cache write (never fail inference if ~/.viva is read-only).
            let _ = Self::save_cached_specialization_to_dir(&cache_dir, &record);
            if let Ok(mut guard) = memory_cache().lock() {
                guard.insert(mem_key, record.clone());
            }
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
                && name != EXTERNAL_CACHE_DIR
                && !name.starts_with('.')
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct TempAssetDir {
        path: PathBuf,
    }

    impl TempAssetDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "viva_coreai_asset_registry_{label}_{}_{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempAssetDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn fake_inspection(path: &Path, specialized: bool) -> CoreAiAssetInspection {
        CoreAiAssetInspection {
            path: path.to_string_lossy().into_owned(),
            valid_coreai_asset: specialized,
            specialized,
            author: String::new(),
            license: String::new(),
            description: String::new(),
            functions: Vec::new(),
            specialization_note: if specialized {
                None
            } else {
                Some("simulated specialization failure".to_string())
            },
        }
    }

    fn create_fake_bundle(root: &Path, model_id: &str) -> PathBuf {
        let bundle_dir = root.join(model_id).join("model.mlmodelc");
        fs::create_dir_all(&bundle_dir).expect("create fake mlmodelc dir");
        fs::write(bundle_dir.join("metadata.json"), b"{\"name\":\"test\"}").expect("write meta");
        fs::write(bundle_dir.join("weights.bin"), b"\x01\x02\x03\x04coreai")
            .expect("write weights");
        bundle_dir
    }

    #[test]
    fn test_failed_specialization_not_persisted_and_stale_cache_evicted() {
        let dir = TempAssetDir::new("failed_spec_cache");
        let reg = CoreAiAssetRegistry::new(dir.path());
        let model_id = "sensevoice-failed-spec";
        let bundle_dir = create_fake_bundle(dir.path(), model_id);
        let digest = compute_asset_sha256(&bundle_dir).expect("compute digest");
        reg.write_expected_digest(model_id, &digest)
            .expect("write sha256.txt");

        let cache_path = dir.path().join(model_id).join(CACHE_FILENAME);

        // 1. Real inspect_and_specialize_cached on a fake bundle fails specialization
        // and must NOT persist specialization_cache.json.
        let real_rec = reg
            .inspect_and_specialize_cached(model_id, None, None)
            .expect("inspect fake bundle");
        assert!(
            !real_rec.inspection.specialized,
            "fake bundle should report specialized == false"
        );
        assert!(real_rec.digest_verified);
        assert!(
            !cache_path.exists(),
            "failed specialization must not create specialization_cache.json"
        );
        assert!(reg.load_cached_specialization(model_id).is_none());

        // 2. Repeated failed specializations must never hit memory or disk cache.
        let calls = AtomicUsize::new(0);
        for expected_calls in 1..=2 {
            let rec = reg
                .inspect_and_specialize_cached_with(model_id, None, None, |p| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(fake_inspection(p, false))
                })
                .expect("failed specialization returns Ok record");
            assert!(!rec.inspection.specialized);
            assert_eq!(calls.load(Ordering::SeqCst), expected_calls);
            assert!(!cache_path.exists());
        }

        // 3. Pre-existing polluted disk & memory cache entries with specialized == false
        // must be ignored and evicted.
        let polluted = CachedSpecializationRecord {
            model_id: model_id.to_string(),
            bundle_path: bundle_dir.clone(),
            bundle_kind: "mlmodelc".to_string(),
            sha256: digest.clone(),
            expected_sha256: Some(digest.clone()),
            digest_verified: true,
            cached_at_unix_sec: 123,
            inspection: fake_inspection(&bundle_dir, false),
        };
        fs::write(
            &cache_path,
            serde_json::to_string_pretty(&polluted).expect("serialize polluted"),
        )
        .expect("write polluted cache");
        assert!(
            reg.load_cached_specialization(model_id).is_none(),
            "load_cached_specialization must reject specialized == false"
        );
        assert!(
            !cache_path.exists(),
            "load_cached_specialization must evict polluted disk cache file"
        );

        // Re-plant polluted entries in both disk and memory cache, then run a succeeding specialization.
        fs::write(
            &cache_path,
            serde_json::to_string_pretty(&polluted).expect("serialize polluted"),
        )
        .expect("rewrite polluted cache");
        let mem_key = format!(
            "{}::{}::{}::{}",
            dir.path().display(),
            model_id,
            bundle_dir.display(),
            digest
        );
        if let Ok(mut guard) = memory_cache().lock() {
            guard.insert(mem_key.clone(), polluted);
        }

        let ok_rec = reg
            .inspect_and_specialize_cached_with(model_id, None, None, |p| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(fake_inspection(p, true))
            })
            .expect("succeeding specialization");
        assert!(ok_rec.inspection.specialized);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert!(
            cache_path.exists(),
            "successful specialization must persist specialization_cache.json"
        );

        // 4. Subsequent call hits memory cache without invoking inspect_fn.
        let mem_hit = reg
            .inspect_and_specialize_cached_with(model_id, None, None, |_| {
                panic!("memory cache should satisfy successful specialization")
            })
            .expect("memory cache hit");
        assert!(mem_hit.inspection.specialized);
        assert_eq!(mem_hit.cached_at_unix_sec, ok_rec.cached_at_unix_sec);

        // 5. Clearing memory cache still hits persisted specialization_cache.json on disk.
        if let Ok(mut guard) = memory_cache().lock() {
            guard.remove(&mem_key);
        }
        let disk_hit = reg
            .inspect_and_specialize_cached_with(model_id, None, None, |_| {
                panic!("disk cache should satisfy successful specialization")
            })
            .expect("disk cache hit");
        assert!(disk_hit.inspection.specialized);
        assert_eq!(disk_hit.cached_at_unix_sec, ok_rec.cached_at_unix_sec);
    }

    #[test]
    fn test_digest_verified_semantics() {
        let dir = TempAssetDir::new("digest_verified");
        let reg = CoreAiAssetRegistry::new(dir.path());
        let model_id = "digest-semantics-model";
        let bundle_dir = create_fake_bundle(dir.path(), model_id);
        let digest = compute_asset_sha256(&bundle_dir).expect("compute digest");

        // No sha256.txt and expected_sha256: None => digest_verified MUST be false.
        let rec_unverified = reg
            .inspect_and_specialize_cached_with(model_id, None, None, |p| {
                Ok(fake_inspection(p, true))
            })
            .expect("inspect without expected digest");
        assert!(!rec_unverified.digest_verified);
        assert!(rec_unverified.expected_sha256.is_none());
        assert_eq!(rec_unverified.sha256, digest);

        // Also check real inspect_and_specialize_cached without expected digest or sha256.txt.
        let unverified_model = "digest-semantics-real";
        let _real_bundle = create_fake_bundle(dir.path(), unverified_model);
        let real_unverified = reg
            .inspect_and_specialize_cached(unverified_model, None, None)
            .expect("real inspect without expected digest");
        assert!(!real_unverified.digest_verified);
        assert!(real_unverified.expected_sha256.is_none());

        // Explicit matching expected_sha256 (even uppercase) => digest_verified MUST be true.
        let upper_digest = digest.to_ascii_uppercase();
        let rec_explicit = reg
            .inspect_and_specialize_cached_with(model_id, None, Some(&upper_digest), |_| {
                panic!("should hit cache while refreshing digest_verified")
            })
            .expect("inspect with matching explicit digest");
        assert!(rec_explicit.digest_verified);
        assert_eq!(
            rec_explicit.expected_sha256.as_deref(),
            Some(digest.as_str())
        );

        // Calling again with None (and still no sha256.txt) MUST report digest_verified == false.
        let rec_again_unverified = reg
            .inspect_and_specialize_cached_with(model_id, None, None, |_| {
                panic!("should still hit cache")
            })
            .expect("cached inspect without expected digest");
        assert!(!rec_again_unverified.digest_verified);
        assert!(rec_again_unverified.expected_sha256.is_none());

        // Explicit mismatched expected_sha256 => Err.
        let wrong_digest = "0".repeat(64);
        assert!(
            reg.inspect_and_specialize_cached_with(model_id, None, Some(&wrong_digest), |p| {
                Ok(fake_inspection(p, true))
            })
            .is_err(),
            "explicit digest mismatch must return Err"
        );

        // Sidecar sha256.txt matching bundle => digest_verified MUST be true.
        reg.write_expected_digest(model_id, &digest)
            .expect("write sha256.txt");
        let rec_sidecar = reg
            .inspect_and_specialize_cached_with(model_id, None, None, |_| {
                panic!("should hit cache with sidecar verification")
            })
            .expect("inspect with matching sha256.txt");
        assert!(rec_sidecar.digest_verified);
        assert_eq!(
            rec_sidecar.expected_sha256.as_deref(),
            Some(digest.as_str())
        );

        // Tampering with bundle weights against sha256.txt => Err.
        fs::write(bundle_dir.join("weights.bin"), b"\xFF\xFFtampered").expect("tamper weights");
        assert!(
            reg.inspect_and_specialize_cached_with(model_id, None, None, |p| {
                Ok(fake_inspection(p, true))
            })
            .is_err(),
            "tampered bundle against sha256.txt must return Err"
        );
    }

    #[test]
    fn test_streaming_sha256_multi_chunk_file_and_bundle() {
        let dir = TempAssetDir::new("streaming_sha256");

        // Multi-chunk single file (> 3 * 64 KB) to exercise streaming read loop.
        let payload_len = HASH_BUFFER_SIZE * 3 + 12_345;
        let payload: Vec<u8> = (0..payload_len)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8)
            .collect();
        let single_file = dir.path().join("weights.safetensors");
        fs::write(&single_file, &payload).expect("write large single file");

        let expected_single = hex::encode(Sha256::digest(&payload));
        let actual_single = compute_asset_sha256(&single_file).expect("stream hash single file");
        assert_eq!(actual_single, expected_single);

        // Multi-chunk bundle directory with nested files.
        let bundle = dir.path().join("large.mlpackage");
        let nested = bundle.join("Data").join("com.apple.CoreML");
        fs::create_dir_all(&nested).expect("create nested dirs");
        let meta_bytes = b"{\"format\":\"mlpackage\"}";
        fs::write(bundle.join("Manifest.json"), meta_bytes).expect("write manifest");
        fs::write(nested.join("weight.bin"), &payload).expect("write nested large weight");

        let mut manual = Sha256::new();
        let rel1 = PathBuf::from("Data")
            .join("com.apple.CoreML")
            .join("weight.bin");
        let rel2 = PathBuf::from("Manifest.json");
        let mut entries: Vec<(PathBuf, &[u8])> = vec![(rel1, &payload), (rel2, meta_bytes)];
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        for (rel, data) in entries {
            manual.update(rel.to_string_lossy().as_bytes());
            manual.update([0u8]);
            manual.update((data.len() as u64).to_le_bytes());
            manual.update(data);
        }
        let expected_bundle = hex::encode(manual.finalize());
        let actual_bundle = compute_asset_sha256(&bundle).expect("stream hash bundle");
        assert_eq!(actual_bundle, expected_bundle);
    }

    #[cfg(unix)]
    #[test]
    fn test_symlinked_bundle_entries_and_cycle_detection() {
        use std::os::unix::fs::symlink;

        let dir = TempAssetDir::new("symlink_bundle");

        // External blob file (> 64 KB) + external directory with a weight shard.
        let external_blob = dir.path().join("blob_weights.bin");
        let blob_bytes: Vec<u8> = (0..(HASH_BUFFER_SIZE + 4096))
            .map(|i| ((i.wrapping_mul(17) + 5) & 0xFF) as u8)
            .collect();
        fs::write(&external_blob, &blob_bytes).expect("write external blob");

        let external_dir = dir.path().join("external_shards");
        fs::create_dir_all(&external_dir).expect("create external shard dir");
        let shard_bytes = b"shard-0001-tensor-data";
        fs::write(external_dir.join("shard0.bin"), shard_bytes).expect("write shard");

        // Bundle A uses symlinks for weights.bin and shards/ directory.
        let symlink_bundle = dir.path().join("symlinked.mlmodelc");
        fs::create_dir_all(&symlink_bundle).expect("create symlink bundle");
        fs::write(symlink_bundle.join("metadata.json"), b"{\"v\":1}").expect("write meta");
        symlink(&external_blob, symlink_bundle.join("weights.bin")).expect("symlink weight file");
        symlink(&external_dir, symlink_bundle.join("shards")).expect("symlink shard dir");

        // Bundle B has regular files with identical content at the same relative paths.
        let regular_bundle = dir.path().join("regular.mlmodelc");
        fs::create_dir_all(regular_bundle.join("shards")).expect("create regular bundle");
        fs::write(regular_bundle.join("metadata.json"), b"{\"v\":1}").expect("write meta");
        fs::write(regular_bundle.join("weights.bin"), &blob_bytes).expect("write weights");
        fs::write(
            regular_bundle.join("shards").join("shard0.bin"),
            shard_bytes,
        )
        .expect("write shard");

        let digest_symlink =
            compute_asset_sha256(&symlink_bundle).expect("hash bundle with symlinks");
        let digest_symlink_repeat =
            compute_asset_sha256(&symlink_bundle).expect("re-hash bundle with symlinks");
        let digest_regular =
            compute_asset_sha256(&regular_bundle).expect("hash equivalent regular bundle");
        assert_eq!(
            digest_symlink, digest_symlink_repeat,
            "symlink bundle hash must be deterministic"
        );
        assert_eq!(
            digest_symlink, digest_regular,
            "symlinked weights must be hashed by target file content, not skipped"
        );

        // Mutating the symlink target changes the bundle digest.
        let mut modified = blob_bytes.clone();
        modified[0] ^= 0xFF;
        fs::write(&external_blob, &modified).expect("mutate external blob");
        let digest_after_mutation =
            compute_asset_sha256(&symlink_bundle).expect("hash mutated symlink bundle");
        assert_ne!(
            digest_after_mutation, digest_symlink,
            "mutating symlink target must change bundle SHA-256"
        );

        // Broken symlink inside bundle fails cleanly.
        let broken_bundle = dir.path().join("broken.mlmodelc");
        fs::create_dir_all(&broken_bundle).expect("create broken bundle");
        symlink(
            dir.path().join("does_not_exist.bin"),
            broken_bundle.join("weights.bin"),
        )
        .expect("create broken symlink");
        assert!(
            compute_asset_sha256(&broken_bundle).is_err(),
            "broken symlink inside bundle must return Err"
        );

        // Symlink self-loop (loop -> .) fails cleanly without infinite recursion.
        let self_loop_bundle = dir.path().join("self_loop.mlmodelc");
        fs::create_dir_all(&self_loop_bundle).expect("create self loop bundle");
        symlink(".", self_loop_bundle.join("loop")).expect("create self-loop symlink");
        assert!(
            compute_asset_sha256(&self_loop_bundle).is_err(),
            "self-loop directory symlink must fail cleanly"
        );

        // Symlink parent-loop (sub/back -> ..) fails cleanly.
        let parent_loop_bundle = dir.path().join("parent_loop.mlmodelc");
        fs::create_dir_all(parent_loop_bundle.join("sub")).expect("create parent loop bundle");
        symlink("..", parent_loop_bundle.join("sub").join("back"))
            .expect("create parent-loop symlink");
        assert!(
            compute_asset_sha256(&parent_loop_bundle).is_err(),
            "parent-loop directory symlink must fail cleanly"
        );

        // Mutual directory cycle (a/to_b -> ../b, b/to_a -> ../a) fails cleanly.
        let mutual_loop_bundle = dir.path().join("mutual_loop.mlmodelc");
        fs::create_dir_all(mutual_loop_bundle.join("a")).expect("create dir a");
        fs::create_dir_all(mutual_loop_bundle.join("b")).expect("create dir b");
        symlink("../b", mutual_loop_bundle.join("a").join("to_b")).expect("symlink a->b");
        symlink("../a", mutual_loop_bundle.join("b").join("to_a")).expect("symlink b->a");
        assert!(
            compute_asset_sha256(&mutual_loop_bundle).is_err(),
            "mutual directory symlink cycle must fail cleanly"
        );

        // Direct symlink-to-symlink loop (x -> y, y -> x) fails cleanly.
        let direct_loop_bundle = dir.path().join("direct_loop.mlmodelc");
        fs::create_dir_all(&direct_loop_bundle).expect("create direct loop bundle");
        symlink("y", direct_loop_bundle.join("x")).expect("symlink x->y");
        symlink("x", direct_loop_bundle.join("y")).expect("symlink y->x");
        assert!(
            compute_asset_sha256(&direct_loop_bundle).is_err(),
            "direct symlink-to-symlink loop must fail cleanly"
        );
    }

    #[test]
    fn test_external_bundle_specialization_cache_isolated_from_model_dir() {
        let root_dir = TempAssetDir::new("external_cache_root");
        let outside_dir = TempAssetDir::new("external_cache_outside");
        let reg = CoreAiAssetRegistry::new(root_dir.path());

        // Create an external custom bundle completely outside `<root_dir>`.
        let ext_bundle = outside_dir.path().join("custom_model.mlmodelc");
        fs::create_dir_all(&ext_bundle).expect("create external bundle");
        fs::write(ext_bundle.join("metadata.json"), b"{\"name\":\"ext-v1\"}").expect("write meta");
        fs::write(ext_bundle.join("weights.bin"), b"\xAA\xBB\xCC\xDDext")
            .expect("write external weights");
        let ext_sha = compute_asset_sha256(&ext_bundle).expect("compute external sha256");

        let model_id = "external-only-model";
        let model_dir = root_dir.path().join(model_id);
        let expected_ext_cache = root_dir
            .path()
            .join(EXTERNAL_CACHE_DIR)
            .join(&ext_sha)
            .join(CACHE_FILENAME);

        // 1. Failed specialization (`specialized == false`) must NOT write under `_external/` or `<model_id>/`.
        let failed = reg
            .inspect_and_specialize_cached_with(model_id, Some(&ext_bundle), Some(&ext_sha), |p| {
                Ok(fake_inspection(p, false))
            })
            .expect("failed external inspect");
        assert!(!failed.inspection.specialized);
        assert!(failed.digest_verified);
        assert!(
            !expected_ext_cache.exists(),
            "failed external specialization must not create cache file"
        );
        assert!(
            !model_dir.exists(),
            "<root_dir>/<model_id>/ must remain untouched for external bundle"
        );

        // 2. Successful specialization persists strictly under `<root_dir>/_external/<sha256>/specialization_cache.json`.
        let calls = AtomicUsize::new(0);
        let ok_rec = reg
            .inspect_and_specialize_cached_with(model_id, Some(&ext_bundle), Some(&ext_sha), |p| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(fake_inspection(p, true))
            })
            .expect("successful external inspect");
        assert!(ok_rec.inspection.specialized);
        assert!(ok_rec.digest_verified);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(
            expected_ext_cache.exists(),
            "external specialization must persist to <root_dir>/_external/<sha256>/specialization_cache.json"
        );
        assert!(
            !model_dir.exists(),
            "<root_dir>/<model_id>/ must remain completely untouched"
        );
        assert!(reg.load_cached_specialization(model_id).is_none());
        assert!(reg.load_external_cached_specialization(&ext_sha).is_some());

        // `_external` must never be reported as an installed model by `list_installed_assets`.
        let installed = reg.list_installed_assets().expect("list installed assets");
        assert!(
            installed.iter().all(|d| d.model_id != EXTERNAL_CACHE_DIR),
            "_external cache directory must not appear in list_installed_assets"
        );

        // 3. Clearing in-memory cache still hits `<root_dir>/_external/<sha256>/specialization_cache.json`.
        let mem_key = format!(
            "{}::{}::{}::{}",
            root_dir.path().display(),
            model_id,
            ext_bundle.display(),
            ext_sha
        );
        if let Ok(mut guard) = memory_cache().lock() {
            guard.remove(&mem_key);
        }
        let disk_hit = reg
            .inspect_and_specialize_cached_with(model_id, Some(&ext_bundle), None, |_| {
                panic!("external disk cache should satisfy repeat lookup")
            })
            .expect("external disk cache hit");
        assert!(disk_hit.inspection.specialized);
        assert!(!disk_hit.digest_verified);
        assert_eq!(disk_hit.cached_at_unix_sec, ok_rec.cached_at_unix_sec);
        assert!(!model_dir.exists());

        // 4. Existing `<root_dir>/<model_id>/` bundle, `sha256.txt`, and local cache remain untouched
        // when specializing a different external bundle for the same `model_id`.
        let managed_id = "managed-with-external-override";
        let local_bundle = create_fake_bundle(root_dir.path(), managed_id);
        let local_sha = compute_asset_sha256(&local_bundle).expect("local sha");
        reg.write_expected_digest(managed_id, &local_sha)
            .expect("write local sha256.txt");
        let local_rec = reg
            .inspect_and_specialize_cached_with(managed_id, None, None, |p| {
                Ok(fake_inspection(p, true))
            })
            .expect("specialize local bundle");
        assert!(local_rec.inspection.specialized);
        let local_cache_path = root_dir.path().join(managed_id).join(CACHE_FILENAME);
        let local_cache_before = fs::read_to_string(&local_cache_path).expect("read local cache");

        // Specialize external bundle under the same `managed_id` without explicit expected_sha256:
        // must NOT fail against local `sha256.txt` and must NOT overwrite `<managed_id>/specialization_cache.json`.
        let ext_override = reg
            .inspect_and_specialize_cached_with(managed_id, Some(&ext_bundle), None, |p| {
                Ok(fake_inspection(p, true))
            })
            .expect("external override for managed model_id");
        assert!(ext_override.inspection.specialized);
        assert_eq!(ext_override.model_id, managed_id);
        assert_eq!(ext_override.sha256, ext_sha);
        let local_cache_after =
            fs::read_to_string(&local_cache_path).expect("read local cache after external");
        assert_eq!(
            local_cache_before, local_cache_after,
            "<root_dir>/<model_id>/specialization_cache.json must be byte-for-byte untouched"
        );

        // Passing an explicit path inside `<root_dir>/<managed_id>/` still uses the local model cache.
        let local_explicit = reg
            .inspect_and_specialize_cached_with(managed_id, Some(&local_bundle), None, |_| {
                panic!("explicit path inside model_dir should reuse local specialization cache")
            })
            .expect("explicit local bundle hit");
        assert_eq!(local_explicit.sha256, local_sha);
        assert!(local_explicit.digest_verified);

        // Passing a `..` escape path out of `<root_dir>/<managed_id>/` is treated as external, not local.
        let sibling_ext = root_dir
            .path()
            .join("sibling_outside")
            .join("escape.mlmodelc");
        fs::create_dir_all(&sibling_ext).expect("create sibling bundle");
        fs::write(sibling_ext.join("weights.bin"), b"escape-test-weights").expect("write escape");
        let sibling_sha = compute_asset_sha256(&sibling_ext).expect("sibling sha");
        let escaped_path = root_dir
            .path()
            .join(managed_id)
            .join("..")
            .join("sibling_outside")
            .join("escape.mlmodelc");
        let escaped_rec = reg
            .inspect_and_specialize_cached_with(managed_id, Some(&escaped_path), None, |p| {
                Ok(fake_inspection(p, true))
            })
            .expect("inspect escaped external bundle");
        assert!(escaped_rec.inspection.specialized);
        assert!(
            root_dir
                .path()
                .join(EXTERNAL_CACHE_DIR)
                .join(&sibling_sha)
                .join(CACHE_FILENAME)
                .exists(),
            "parent-traversal bundle outside <model_id> must cache under _external/<sha256>/"
        );
        assert_eq!(
            fs::read_to_string(&local_cache_path).expect("re-read local cache"),
            local_cache_before,
            "local cache must still be untouched after parent-traversal external bundle"
        );
    }

    #[test]
    fn test_identical_external_bundles_share_content_addressed_cache_across_paths() {
        let root_dir = TempAssetDir::new("external_shared_cache_root");
        let outside_a = TempAssetDir::new("external_shared_cache_a");
        let outside_b = TempAssetDir::new("external_shared_cache_b");
        let reg = CoreAiAssetRegistry::new(root_dir.path());

        let bundle_a = outside_a.path().join("copy_a.mlmodelc");
        let bundle_b = outside_b.path().join("copy_b.mlmodelc");
        for bundle in [&bundle_a, &bundle_b] {
            fs::create_dir_all(bundle).expect("create external bundle dir");
            fs::write(bundle.join("metadata.json"), b"{\"name\":\"shared-ext\"}")
                .expect("write metadata");
            fs::write(
                bundle.join("weights.bin"),
                b"\x10\x20\x30\x40identical-coreai-weights",
            )
            .expect("write weights");
        }

        let sha_a = compute_asset_sha256(&bundle_a).expect("hash bundle A");
        let sha_b = compute_asset_sha256(&bundle_b).expect("hash bundle B");
        assert_eq!(
            sha_a, sha_b,
            "identical bundles must share the same SHA-256"
        );

        let shared_cache_path = root_dir
            .path()
            .join(EXTERNAL_CACHE_DIR)
            .join(&sha_a)
            .join(CACHE_FILENAME);
        let root_prefix = format!("{}::", root_dir.path().display());
        let clear_test_memory_cache = || {
            if let Ok(mut guard) = memory_cache().lock() {
                guard.retain(|k, _| !k.starts_with(&root_prefix));
            }
        };

        let calls = AtomicUsize::new(0);
        let rec_a1 = reg
            .inspect_and_specialize_cached_with("ext-model-a", Some(&bundle_a), Some(&sha_a), |p| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(fake_inspection(p, true))
            })
            .expect("initial specialization for external bundle A");
        assert!(rec_a1.inspection.specialized);
        assert!(rec_a1.digest_verified);
        assert_eq!(rec_a1.model_id, "ext-model-a");
        assert_eq!(rec_a1.bundle_path, bundle_a);
        assert_eq!(rec_a1.bundle_kind, "mlmodelc");
        assert_eq!(rec_a1.inspection.path, bundle_a.to_string_lossy());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(
            shared_cache_path.exists(),
            "content-addressed cache must exist at _external/<sha256>/specialization_cache.json"
        );

        // Alternate across both paths repeatedly while clearing memory_cache() before each lookup;
        // every subsequent lookup must hit `_external/<sha256>/specialization_cache.json` without
        // re-invoking `inspect_fn`.
        for (model_id, path, expected_opt) in [
            ("ext-model-b", &bundle_b, None),
            ("ext-model-a", &bundle_a, Some(sha_a.as_str())),
            ("ext-model-b", &bundle_b, Some(sha_b.as_str())),
            ("ext-model-a", &bundle_a, None),
        ] {
            clear_test_memory_cache();
            let hit = reg
                .inspect_and_specialize_cached_with(model_id, Some(path), expected_opt, |_| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    panic!("disk cache at _external/<sha256> should satisfy alternating lookup");
                })
                .expect("content-addressed disk cache hit");
            assert!(hit.inspection.specialized);
            assert_eq!(hit.model_id, model_id);
            assert_eq!(hit.bundle_path, *path);
            assert_eq!(hit.bundle_kind, "mlmodelc");
            assert_eq!(hit.inspection.path, path.to_string_lossy());
            assert_eq!(hit.sha256, sha_a);
            assert_eq!(hit.expected_sha256.as_deref(), expected_opt);
            assert_eq!(hit.digest_verified, expected_opt.is_some());
            assert_eq!(hit.cached_at_unix_sec, rec_a1.cached_at_unix_sec);
        }

        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "inspect_fn must be invoked only once across alternating external paths"
        );
    }
}
