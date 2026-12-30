//! Three-Valued Logic (`ProvenTrue` / `ProvenFalse` / `Unknown`) Media Map & Observation Ledger.
//!
//! Ensures AI editing agents distinguish continuous proven absence from unanalyzed `gaps`
//! across video/audio assets, and validates viewing receipts before accepting visual claims.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum number of unreferenced viewing receipts retained per asset in `MediaAssetEntry::issued_receipts`.
pub const MAX_ISSUED_RECEIPTS_PER_ASSET: usize = 256;

static RECEIPT_ISSUE_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TruthValue {
    ProvenTrue,
    ProvenFalse,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordTimestamp {
    pub word_id: String,
    pub text: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyzedSpan {
    pub analysis_key: String,
    pub model_id: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub continuous: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaObservation {
    pub id: String,
    pub asset_id: String,
    pub analysis_key: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub speaker: Option<String>,
    pub receipt_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaAssetEntry {
    pub asset_id: String,
    pub display_name: String,
    pub media_path: String,
    pub duration_sec: f64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub words: Vec<WordTimestamp>,
    pub analyzed_spans: Vec<AnalyzedSpan>,
    pub issued_receipts: HashSet<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MediaMap {
    pub assets: BTreeMap<String, MediaAssetEntry>,
    pub observations: Vec<MediaObservation>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    receipt_order: BTreeMap<String, VecDeque<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaMapQuery {
    pub asset_id: Option<String>,
    pub analysis_key: Option<String>,
    pub text_contains: Option<String>,
    pub include_candidates_from_unknown: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnanalyzedGap {
    pub asset_id: String,
    pub analysis_key: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub suggested_capability: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaMapQueryResult {
    pub truth: TruthValue,
    pub matches: Vec<MediaObservation>,
    pub gaps: Vec<UnanalyzedGap>,
}

fn sec_to_ms(sec: f64) -> i64 {
    (sec * 1000.0).round() as i64
}

/// Returns `true` when `receipt_id` belongs to an automated operator output (`None` or a
/// `coreai:*` receipt issued for CoreAI visual/media operators) rather than a human viewing
/// receipt (such as `rcpt_*` from contact sheets or frame captures).
pub fn is_automated_operator_receipt(receipt_id: Option<&str>) -> bool {
    receipt_id.is_none_or(|r| r.starts_with("coreai:"))
}

impl MediaMap {
    pub fn demo_populated() -> Self {
        let mut map = Self::default();
        let mut issued = HashSet::new();
        issued.insert("rcpt_contact_01".to_string());

        map.assets.insert(
            "aroll-01".to_string(),
            MediaAssetEntry {
                asset_id: "aroll-01".to_string(),
                display_name: "opening-aroll.mp4".to_string(),
                media_path: "@project/media/opening-aroll.mp4".to_string(),
                duration_sec: 18.0,
                width: Some(1920),
                height: Some(1080),
                words: vec![
                    WordTimestamp {
                        word_id: "w1".into(),
                        text: "彻底告别".into(),
                        start_sec: 0.5,
                        end_sec: 1.1,
                        confidence: 0.99,
                    },
                    WordTimestamp {
                        word_id: "w2".into(),
                        text: "Electron".into(),
                        start_sec: 1.1,
                        end_sec: 1.7,
                        confidence: 0.98,
                    },
                    WordTimestamp {
                        word_id: "w18".into(),
                        text: "内置328个特效".into(),
                        start_sec: 5.2,
                        end_sec: 6.4,
                        confidence: 0.99,
                    },
                ],
                analyzed_spans: vec![
                    AnalyzedSpan {
                        analysis_key: "speech.transcript".into(),
                        model_id: "sensevoice-small-int8".into(),
                        start_sec: 0.0,
                        end_sec: 18.0,
                        continuous: true,
                    },
                    AnalyzedSpan {
                        analysis_key: "visual.description".into(),
                        model_id: "qwen3-5-2b-mlx4".into(),
                        start_sec: 0.0,
                        end_sec: 12.0,
                        continuous: false,
                    },
                ],
                issued_receipts: issued,
            },
        );
        map.assets.insert(
            "broll-02".to_string(),
            MediaAssetEntry {
                asset_id: "broll-02".to_string(),
                display_name: "product-closeup.mp4".to_string(),
                media_path: "@project/media/product-closeup.mp4".to_string(),
                duration_sec: 10.0,
                width: Some(3840),
                height: Some(2160),
                words: vec![],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );

        map.observations.push(MediaObservation {
            id: "obs_01".into(),
            asset_id: "aroll-01".into(),
            analysis_key: "speech.transcript".into(),
            start_sec: 0.5,
            end_sec: 4.5,
            text: "彻底告别 Electron，用 Rust 与 GPUI 释放 Metal 120Hz 性能".into(),
            speaker: Some("S1".into()),
            receipt_id: None,
        });
        map.observations.push(MediaObservation {
            id: "obs_02".into(),
            asset_id: "aroll-01".into(),
            analysis_key: "speech.transcript".into(),
            start_sec: 5.2,
            end_sec: 11.0,
            text: "内置 328 个 AE 级特效与 46 个 Apple 原生 CoreAI 模型".into(),
            speaker: Some("S1".into()),
            receipt_id: None,
        });
        map
    }

    /// Issues an authentic viewing receipt for `asset_id`.
    ///
    /// Automated CoreAI operators pass a `coreai:*` `context_tag` and receive a `coreai:rcpt_*`
    /// receipt so `MediaMap::upsert_observation` can replace stale automated observations on
    /// re-runs without touching human viewing receipts (`rcpt_*`).
    pub fn issue_viewing_receipt(&mut self, asset_id: &str, context_tag: &str) -> Option<String> {
        let asset = self.assets.get_mut(asset_id)?;
        let prefix = if context_tag.starts_with("coreai:") {
            "coreai:rcpt_"
        } else {
            "rcpt_"
        };
        let mut rcpt;
        loop {
            let seq = RECEIPT_ISSUE_SEQ.fetch_add(1, Ordering::Relaxed);
            let mut h = Sha256::new();
            h.update(asset_id.as_bytes());
            h.update(context_tag.as_bytes());
            h.update((asset.issued_receipts.len() as u64).to_le_bytes());
            h.update(seq.to_le_bytes());
            rcpt = format!("{prefix}{}", &hex::encode(h.finalize())[..12]);
            if !asset.issued_receipts.contains(&rcpt) {
                break;
            }
        }

        let queue = self.receipt_order.entry(asset_id.to_string()).or_default();
        if queue.is_empty() && !asset.issued_receipts.is_empty() {
            let mut pre_existing: Vec<String> = asset.issued_receipts.iter().cloned().collect();
            pre_existing.sort();
            queue.extend(pre_existing);
        }
        asset.issued_receipts.insert(rcpt.clone());
        queue.push_back(rcpt.clone());

        if asset.issued_receipts.len() > MAX_ISSUED_RECEIPTS_PER_ASSET {
            let referenced: HashSet<&str> = self
                .observations
                .iter()
                .filter(|o| o.asset_id == asset_id)
                .filter_map(|o| o.receipt_id.as_deref())
                .collect();

            // Reconcile queue against `asset.issued_receipts`, removing stale or duplicate entries
            // while preserving earliest insertion order.
            let mut seen = HashSet::with_capacity(queue.len());
            queue.retain(|r| asset.issued_receipts.contains(r) && seen.insert(r.clone()));

            // Include any receipts inserted directly into `asset.issued_receipts` outside
            // `issue_viewing_receipt` at the front in deterministic order so bounded eviction
            // covers them too.
            if seen.len() < asset.issued_receipts.len() {
                let mut untracked: Vec<String> = asset
                    .issued_receipts
                    .iter()
                    .filter(|r| !seen.contains(*r))
                    .cloned()
                    .collect();
                untracked.sort();
                for r in untracked.into_iter().rev() {
                    queue.push_front(r);
                }
            }

            // Evict oldest unreferenced receipts while always keeping receipts referenced by
            // existing observations on this asset and the newly issued receipt.
            let mut idx = 0;
            while asset.issued_receipts.len() > MAX_ISSUED_RECEIPTS_PER_ASSET && idx < queue.len() {
                let is_evictable = {
                    let candidate = &queue[idx];
                    candidate != &rcpt && !referenced.contains(candidate.as_str())
                };
                if is_evictable {
                    if let Some(evicted) = queue.remove(idx) {
                        asset.issued_receipts.remove(&evicted);
                    }
                } else {
                    idx += 1;
                }
            }
        }

        Some(rcpt)
    }

    /// Upserts an `AnalyzedSpan` on `asset_id`, deduplicating by `(analysis_key, start_ms, end_ms)`.
    /// Updates `asset.duration_sec` only when `span.end_sec` exceeds the recorded duration.
    pub fn upsert_analyzed_span(&mut self, asset_id: &str, mut span: AnalyzedSpan) -> bool {
        let Some(asset) = self.assets.get_mut(asset_id) else {
            return false;
        };
        span.start_sec = span.start_sec.max(0.0);
        span.end_sec = span.end_sec.max(span.start_sec);
        if span.end_sec > asset.duration_sec {
            asset.duration_sec = span.end_sec;
        }
        let start_ms = sec_to_ms(span.start_sec);
        let end_ms = sec_to_ms(span.end_sec);
        if let Some(existing) = asset.analyzed_spans.iter_mut().find(|s| {
            s.analysis_key == span.analysis_key
                && sec_to_ms(s.start_sec) == start_ms
                && sec_to_ms(s.end_sec) == end_ms
        }) {
            *existing = span;
        } else {
            asset.analyzed_spans.push(span);
        }
        true
    }

    /// Removes stale observations for `(asset_id, analysis_key)` whose time range falls within
    /// `[start_sec, end_sec]` (or all observations for that `(asset_id, analysis_key)` when
    /// `span` is `None`).
    pub fn clear_observations_for_key(
        &mut self,
        asset_id: &str,
        analysis_key: &str,
        span: Option<(f64, f64)>,
    ) {
        self.observations.retain(|o| {
            if o.asset_id != asset_id || o.analysis_key != analysis_key {
                return true;
            }
            match span {
                None => false,
                Some((st, en)) => {
                    let s_ms = sec_to_ms(st);
                    let e_ms = sec_to_ms(en);
                    let os_ms = sec_to_ms(o.start_sec);
                    let oe_ms = sec_to_ms(o.end_sec);
                    !(os_ms >= s_ms && oe_ms <= e_ms)
                }
            }
        });
    }

    /// Records or idempotently updates a `MediaObservation`.
    ///
    /// Visual/screen observations require an authentic Viva viewing receipt (`receipt_id`).
    /// Human viewing receipt observations (e.g. `rcpt_*`, where `is_automated_operator_receipt`
    /// is `false`) deduplicate only when `(asset_id, analysis_key, start_ms, end_ms, text)` all
    /// match so multiple distinct manual observations on the same interval are preserved.
    /// Automated operator observations (`None` or `coreai:*`) replace stale automated records
    /// sharing `(asset_id, analysis_key, start_ms, end_ms)` without modifying human observations.
    pub fn record_receipt_observation(&mut self, obs: MediaObservation) -> anyhow::Result<()> {
        self.upsert_observation(obs)
    }

    /// Upserts a `MediaObservation` while distinguishing automated operator output
    /// (`is_automated_operator_receipt`: `None` or `coreai:*`, keyed by
    /// `(asset_id, analysis_key, start_ms, end_ms)`) from human viewing-receipt observations
    /// (e.g. `rcpt_*`, deduplicated only when `(asset_id, analysis_key, start_ms, end_ms, text)`
    /// all match).
    pub fn upsert_observation(&mut self, obs: MediaObservation) -> anyhow::Result<()> {
        let Some(asset) = self.assets.get(&obs.asset_id) else {
            anyhow::bail!("Unknown asset '{}'", obs.asset_id);
        };
        if obs.analysis_key.starts_with("visual.") || obs.analysis_key.starts_with("screen.") {
            let Some(ref rcpt) = obs.receipt_id else {
                anyhow::bail!(
                    "Visual/screen observations require an authentic Viva viewing receipt_id"
                );
            };
            if !asset.issued_receipts.contains(rcpt) {
                anyhow::bail!(
                    "Unverified receipt_id '{rcpt}' for asset '{}'",
                    obs.asset_id
                );
            }
        }
        let start_ms = sec_to_ms(obs.start_sec);
        let end_ms = sec_to_ms(obs.end_sec);
        let is_auto = is_automated_operator_receipt(obs.receipt_id.as_deref());
        let existing = if !is_auto {
            self.observations.iter_mut().find(|o| {
                !is_automated_operator_receipt(o.receipt_id.as_deref())
                    && o.asset_id == obs.asset_id
                    && o.analysis_key == obs.analysis_key
                    && sec_to_ms(o.start_sec) == start_ms
                    && sec_to_ms(o.end_sec) == end_ms
                    && o.text == obs.text
            })
        } else {
            self.observations.iter_mut().find(|o| {
                is_automated_operator_receipt(o.receipt_id.as_deref())
                    && o.asset_id == obs.asset_id
                    && o.analysis_key == obs.analysis_key
                    && sec_to_ms(o.start_sec) == start_ms
                    && sec_to_ms(o.end_sec) == end_ms
            })
        };
        if let Some(existing) = existing {
            *existing = obs;
        } else {
            self.observations.push(obs);
        }
        Ok(())
    }

    fn is_observation_continuously_covered(&self, obs: &MediaObservation) -> bool {
        let Some(asset) = self.assets.get(&obs.asset_id) else {
            return false;
        };
        asset.analyzed_spans.iter().any(|s| {
            s.analysis_key == obs.analysis_key
                && s.continuous
                && s.start_sec <= obs.start_sec + 1e-3
                && s.end_sec >= obs.end_sec - 1e-3
        })
    }

    /// Evaluates a query using strict Three-Valued Logic (`ProvenTrue` / `ProvenFalse` / `Unknown`).
    ///
    /// Observations backed by a `continuous: true` `AnalyzedSpan` count as verified (`ProvenTrue`).
    /// Partial/single-frame observations outside continuous coverage are treated as unverified
    /// gap candidates: when `include_candidates_from_unknown` is `false`, they are filtered out;
    /// when `true`, they are returned alongside `gaps` while preserving `TruthValue::Unknown` if
    /// no continuously verified match exists.
    pub fn query(&self, q: &MediaMapQuery) -> MediaMapQueryResult {
        let key = q.analysis_key.as_deref().unwrap_or("speech.transcript");
        let needle = q.text_contains.as_ref().map(|s| s.to_lowercase());

        let mut verified_matches = Vec::new();
        let mut unknown_candidates = Vec::new();
        for o in &self.observations {
            if let Some(ref aid) = q.asset_id
                && &o.asset_id != aid
            {
                continue;
            }
            if let Some(ref k) = q.analysis_key
                && &o.analysis_key != k
            {
                continue;
            }
            if let Some(ref n) = needle
                && !o.text.to_lowercase().contains(n)
            {
                continue;
            }
            if self.is_observation_continuously_covered(o) {
                verified_matches.push(o.clone());
            } else {
                unknown_candidates.push(o.clone());
            }
        }

        let mut gaps = Vec::new();
        for asset in self.assets.values() {
            if let Some(ref aid) = q.asset_id
                && &asset.asset_id != aid
            {
                continue;
            }
            let mut spans: Vec<(f64, f64)> = asset
                .analyzed_spans
                .iter()
                .filter(|s| s.analysis_key == key && s.continuous)
                .map(|s| (s.start_sec.max(0.0), s.end_sec.min(asset.duration_sec)))
                .collect();
            spans.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            let mut cursor = 0.0;
            for (st, en) in spans {
                if st > cursor + 1e-3 {
                    gaps.push(UnanalyzedGap {
                        asset_id: asset.asset_id.clone(),
                        analysis_key: key.to_string(),
                        start_sec: cursor,
                        end_sec: st,
                        suggested_capability: key.to_string(),
                    });
                }
                cursor = cursor.max(en);
            }
            if cursor + 1e-3 < asset.duration_sec {
                gaps.push(UnanalyzedGap {
                    asset_id: asset.asset_id.clone(),
                    analysis_key: key.to_string(),
                    start_sec: cursor,
                    end_sec: asset.duration_sec,
                    suggested_capability: key.to_string(),
                });
            }
        }

        let truth = if !verified_matches.is_empty() {
            TruthValue::ProvenTrue
        } else if gaps.is_empty() {
            if unknown_candidates.is_empty() {
                TruthValue::ProvenFalse
            } else {
                TruthValue::ProvenTrue
            }
        } else {
            TruthValue::Unknown
        };

        let mut matches = verified_matches;
        if q.include_candidates_from_unknown || (truth == TruthValue::ProvenTrue && gaps.is_empty())
        {
            matches.extend(unknown_candidates);
        }

        MediaMapQueryResult {
            truth,
            matches,
            gaps,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{ALL_46_MODEL_IDS, global_model_catalog};

    #[test]
    fn test_all_46_coreai_models_registered() {
        assert_eq!(ALL_46_MODEL_IDS.len(), 46);
        let cat = global_model_catalog();
        assert_eq!(cat.len(), 46);
        for &id in ALL_46_MODEL_IDS {
            let m = cat.get(id).unwrap_or_else(|| panic!("Missing model {id}"));
            assert!(!m.apple_framework.is_empty());
        }
    }

    #[test]
    fn test_three_valued_media_map_reports_unknown_when_gaps_exist() {
        let map = MediaMap::demo_populated();
        // Query across all assets for a term not found: broll-02 is unanalyzed, so truth MUST be Unknown (not ProvenFalse!)
        let res = map.query(&MediaMapQuery {
            asset_id: None,
            analysis_key: Some("speech.transcript".into()),
            text_contains: Some("不存在的台词".into()),
            include_candidates_from_unknown: false,
        });
        assert_eq!(res.truth, TruthValue::Unknown);
        assert!(!res.gaps.is_empty());

        // Query scoped strictly to aroll-01 (which has continuous 0..18s transcript coverage): ProvenFalse!
        let res_proven = map.query(&MediaMapQuery {
            asset_id: Some("aroll-01".into()),
            analysis_key: Some("speech.transcript".into()),
            text_contains: Some("不存在的台词".into()),
            include_candidates_from_unknown: false,
        });
        assert_eq!(res_proven.truth, TruthValue::ProvenFalse);
        assert!(res_proven.gaps.is_empty());
    }

    fn map_with_single_asset(asset_id: &str) -> MediaMap {
        let mut map = MediaMap::default();
        map.assets.insert(
            asset_id.to_string(),
            MediaAssetEntry {
                asset_id: asset_id.to_string(),
                display_name: format!("{asset_id}.mp4"),
                media_path: format!("@project/media/{asset_id}.mp4"),
                duration_sec: 12.0,
                width: Some(1920),
                height: Some(1080),
                words: Vec::new(),
                analyzed_spans: Vec::new(),
                issued_receipts: HashSet::new(),
            },
        );
        map
    }

    #[test]
    fn test_manual_receipt_observations_protected_and_auto_upserts_idempotent() {
        let mut map = map_with_single_asset("clip-01");
        let rcpt = map
            .issue_viewing_receipt("clip-01", "contact_sheet:frame0")
            .expect("issue receipt");

        // 1. Two distinct manual receipt-backed observations on identical [0.0, 2.0] interval BOTH survive.
        map.record_receipt_observation(MediaObservation {
            id: "obs_m1".into(),
            asset_id: "clip-01".into(),
            analysis_key: "visual.observation".into(),
            start_sec: 0.0,
            end_sec: 2.0,
            text: "Subject holds silver laptop facing camera".into(),
            speaker: None,
            receipt_id: Some(rcpt.clone()),
        })
        .expect("record first manual observation");
        map.record_receipt_observation(MediaObservation {
            id: "obs_m2".into(),
            asset_id: "clip-01".into(),
            analysis_key: "visual.observation".into(),
            start_sec: 0.0,
            end_sec: 2.0,
            text: "Lower-third banner mentions Viva v0.2".into(),
            speaker: None,
            receipt_id: Some(rcpt.clone()),
        })
        .expect("record second distinct manual observation");

        let manual_obs: Vec<&MediaObservation> = map
            .observations
            .iter()
            .filter(|o| o.asset_id == "clip-01" && o.analysis_key == "visual.observation")
            .collect();
        assert_eq!(
            manual_obs.len(),
            2,
            "both distinct manual receipt observations on [0.0, 2.0] must survive"
        );

        // Re-submitting an exact duplicate (same asset, key, interval, text) stays idempotent.
        map.record_receipt_observation(MediaObservation {
            id: "obs_m1_dup".into(),
            asset_id: "clip-01".into(),
            analysis_key: "visual.observation".into(),
            start_sec: 0.0,
            end_sec: 2.0,
            text: "Subject holds silver laptop facing camera".into(),
            speaker: None,
            receipt_id: Some(rcpt.clone()),
        })
        .expect("deduplicate identical manual observation");
        assert_eq!(
            map.observations
                .iter()
                .filter(|o| o.asset_id == "clip-01" && o.analysis_key == "visual.observation")
                .count(),
            2,
            "exact duplicate manual observation must deduplicate in place"
        );

        // 2. Automated operator observation (`receipt_id: None`) on [0.0, 2.0] replaces stale auto output.
        map.upsert_observation(MediaObservation {
            id: "obs_auto_1".into(),
            asset_id: "clip-01".into(),
            analysis_key: "speech.transcript".into(),
            start_sec: 0.0,
            end_sec: 2.0,
            text: "initial rough transcript".into(),
            speaker: Some("S1".into()),
            receipt_id: None,
        })
        .expect("first auto upsert");
        map.upsert_observation(MediaObservation {
            id: "obs_auto_2".into(),
            asset_id: "clip-01".into(),
            analysis_key: "speech.transcript".into(),
            start_sec: 0.0,
            end_sec: 2.0,
            text: "refined transcript after re-run".into(),
            speaker: Some("S1".into()),
            receipt_id: None,
        })
        .expect("second auto upsert");

        let auto_obs: Vec<&MediaObservation> = map
            .observations
            .iter()
            .filter(|o| {
                o.asset_id == "clip-01"
                    && o.analysis_key == "speech.transcript"
                    && o.receipt_id.is_none()
            })
            .collect();
        assert_eq!(
            auto_obs.len(),
            1,
            "re-running an automated operator observation on [0.0, 2.0] must stay idempotent"
        );
        assert_eq!(auto_obs[0].text, "refined transcript after re-run");

        // 3. A manual receipt-backed note on the same non-visual key & [0.0, 2.0] must NOT overwrite
        // the automatic observation, nor be overwritten by a subsequent automatic re-run.
        map.record_receipt_observation(MediaObservation {
            id: "obs_manual_note".into(),
            asset_id: "clip-01".into(),
            analysis_key: "speech.transcript".into(),
            start_sec: 0.0,
            end_sec: 2.0,
            text: "editorial note: slight room echo".into(),
            speaker: None,
            receipt_id: Some(rcpt),
        })
        .expect("manual receipt note on speech.transcript");
        map.upsert_observation(MediaObservation {
            id: "obs_auto_3".into(),
            asset_id: "clip-01".into(),
            analysis_key: "speech.transcript".into(),
            start_sec: 0.0,
            end_sec: 2.0,
            text: "third auto transcript pass".into(),
            speaker: Some("S1".into()),
            receipt_id: None,
        })
        .expect("third auto upsert");

        let speech_obs: Vec<&MediaObservation> = map
            .observations
            .iter()
            .filter(|o| o.asset_id == "clip-01" && o.analysis_key == "speech.transcript")
            .collect();
        assert_eq!(
            speech_obs.len(),
            2,
            "automatic upsert and manual receipt observation on identical interval must coexist"
        );
        assert!(
            speech_obs
                .iter()
                .any(|o| o.receipt_id.is_none() && o.text == "third auto transcript pass")
        );
        assert!(
            speech_obs
                .iter()
                .any(|o| o.receipt_id.is_some() && o.text == "editorial note: slight room echo")
        );
    }

    #[test]
    fn test_issued_receipts_bounded_at_256_retaining_referenced_receipts() {
        let mut map = map_with_single_asset("clip-bounded");
        let mut issued = Vec::with_capacity(300);

        for i in 0..300usize {
            // Use the same context tag to also verify receipts stay unique once capped at 256.
            let rcpt = map
                .issue_viewing_receipt("clip-bounded", "coreai:ocr")
                .expect("issue receipt");
            issued.push(rcpt.clone());

            // Pin receipt #0 and receipt #4 by referencing them from observations on this asset.
            if i == 0 || i == 4 {
                map.record_receipt_observation(MediaObservation {
                    id: format!("obs_pinned_{i}"),
                    asset_id: "clip-bounded".into(),
                    analysis_key: "visual.observation".into(),
                    start_sec: i as f64,
                    end_sec: (i + 1) as f64,
                    text: format!("pinned observation for receipt {i}"),
                    speaker: None,
                    receipt_id: Some(rcpt),
                })
                .expect("record pinned observation");
            }
        }

        // All 300 issued receipt IDs must be distinct.
        let unique_issued: HashSet<&String> = issued.iter().collect();
        assert_eq!(unique_issued.len(), 300);

        let asset = map.assets.get("clip-bounded").expect("asset present");
        assert_eq!(
            asset.issued_receipts.len(),
            MAX_ISSUED_RECEIPTS_PER_ASSET,
            "issued_receipts must be bounded at MAX_ISSUED_RECEIPTS_PER_ASSET (256)"
        );

        // Referenced receipts (#0 and #4) MUST be retained despite being among the oldest.
        assert!(
            asset.issued_receipts.contains(&issued[0]),
            "referenced receipt #0 must be retained"
        );
        assert!(
            asset.issued_receipts.contains(&issued[4]),
            "referenced receipt #4 must be retained"
        );

        // Oldest 44 unreferenced receipts (#1, #2, #3, #5..=#45) must have been evicted in FIFO order.
        let mut evicted_count = 0usize;
        for (idx, rcpt) in issued.iter().enumerate() {
            if idx == 0 || idx == 4 {
                continue;
            }
            if evicted_count < 44 {
                assert!(
                    !asset.issued_receipts.contains(rcpt),
                    "oldest unreferenced receipt #{idx} ({rcpt}) should have been evicted"
                );
                evicted_count += 1;
            } else {
                assert!(
                    asset.issued_receipts.contains(rcpt),
                    "recent unreferenced receipt #{idx} ({rcpt}) should remain retained"
                );
            }
        }
        assert_eq!(evicted_count, 44);

        // Serde JSON roundtrip preserves receipt insertion order and continues FIFO eviction.
        let json = serde_json::to_string(&map).expect("serialize media map");
        let mut reloaded: MediaMap = serde_json::from_str(&json).expect("deserialize media map");
        let next_rcpt = reloaded
            .issue_viewing_receipt("clip-bounded", "coreai:ocr")
            .expect("issue receipt after reload");
        let reloaded_asset = reloaded.assets.get("clip-bounded").expect("reloaded asset");
        assert_eq!(
            reloaded_asset.issued_receipts.len(),
            MAX_ISSUED_RECEIPTS_PER_ASSET
        );
        assert!(reloaded_asset.issued_receipts.contains(&next_rcpt));
        assert!(reloaded_asset.issued_receipts.contains(&issued[0]));
        assert!(reloaded_asset.issued_receipts.contains(&issued[4]));
        assert!(
            !reloaded_asset.issued_receipts.contains(&issued[46]),
            "next oldest unreferenced receipt (#46) must be evicted after reload"
        );
        assert!(
            reloaded_asset.issued_receipts.contains(&issued[47]),
            "receipt #47 must remain retained"
        );

        // Legacy JSON without `receipt_order` still deserializes cleanly.
        let legacy_json = r#"{"assets":{"legacy":{"asset_id":"legacy","display_name":"l.mp4","media_path":"@project/media/l.mp4","duration_sec":5.0,"width":null,"height":null,"words":[],"analyzed_spans":[],"issued_receipts":["rcpt_old_01"]}},"observations":[]}"#;
        let legacy_map: MediaMap =
            serde_json::from_str(legacy_json).expect("deserialize legacy MediaMap JSON");
        assert!(
            legacy_map
                .assets
                .get("legacy")
                .expect("legacy asset")
                .issued_receipts
                .contains("rcpt_old_01")
        );
    }

    #[test]
    fn test_automated_coreai_visual_rerun_replaces_in_place_preserving_human_receipt() {
        assert!(is_automated_operator_receipt(None));
        assert!(is_automated_operator_receipt(Some("coreai:ocr")));
        assert!(is_automated_operator_receipt(Some(
            "coreai:rcpt_0123456789ab"
        )));
        assert!(!is_automated_operator_receipt(Some("rcpt_0123456789ab")));

        let mut map = map_with_single_asset("clip-vis");
        let human_rcpt = map
            .issue_viewing_receipt("clip-vis", "contact_sheet:frame0")
            .expect("issue human receipt");
        assert!(human_rcpt.starts_with("rcpt_"));
        assert!(!is_automated_operator_receipt(Some(&human_rcpt)));

        for (analysis_key, context_tag, human_text, auto_text_v1, auto_text_v2) in [
            (
                "visual.decision",
                "coreai:intern-decision-2b-mlx4",
                "Human review: crisp hero shot suitable for opener",
                "Automated v1: indoor desk scene",
                "Automated v2: indoor desk scene with laptop and key light",
            ),
            (
                "visual.ocr",
                "coreai:ocr",
                "Human verified title: VIVA STUDIO",
                "VIVA STUD10",
                "VIVA STUDIO v0.2.2",
            ),
        ] {
            // Human viewing-receipt observation on [1.0, 3.0].
            map.record_receipt_observation(MediaObservation {
                id: format!("human_{analysis_key}"),
                asset_id: "clip-vis".into(),
                analysis_key: analysis_key.into(),
                start_sec: 1.0,
                end_sec: 3.0,
                text: human_text.into(),
                speaker: None,
                receipt_id: Some(human_rcpt.clone()),
            })
            .expect("record human visual observation");

            // First automated CoreAI run on the exact same [1.0, 3.0] span.
            let auto_rcpt_1 = map
                .issue_viewing_receipt("clip-vis", context_tag)
                .expect("issue first coreai receipt");
            assert!(auto_rcpt_1.starts_with("coreai:"));
            assert!(is_automated_operator_receipt(Some(&auto_rcpt_1)));

            map.upsert_observation(MediaObservation {
                id: format!("auto_v1_{analysis_key}"),
                asset_id: "clip-vis".into(),
                analysis_key: analysis_key.into(),
                start_sec: 1.0,
                end_sec: 3.0,
                text: auto_text_v1.into(),
                speaker: None,
                receipt_id: Some(auto_rcpt_1),
            })
            .expect("first automated visual upsert");

            // Re-run automated CoreAI operator with a fresh coreai:* receipt and changed text.
            let auto_rcpt_2 = map
                .issue_viewing_receipt("clip-vis", context_tag)
                .expect("issue second coreai receipt");
            assert!(auto_rcpt_2.starts_with("coreai:"));

            map.upsert_observation(MediaObservation {
                id: format!("auto_v2_{analysis_key}"),
                asset_id: "clip-vis".into(),
                analysis_key: analysis_key.into(),
                start_sec: 1.0,
                end_sec: 3.0,
                text: auto_text_v2.into(),
                speaker: None,
                receipt_id: Some(auto_rcpt_2.clone()),
            })
            .expect("second automated visual upsert replaces stale auto observation");

            let entries: Vec<&MediaObservation> = map
                .observations
                .iter()
                .filter(|o| o.asset_id == "clip-vis" && o.analysis_key == analysis_key)
                .collect();
            assert_eq!(
                entries.len(),
                2,
                "{analysis_key}: expected 1 human + 1 replaced automated observation"
            );
            assert!(
                entries.iter().any(|o| {
                    o.receipt_id.as_deref() == Some(human_rcpt.as_str()) && o.text == human_text
                }),
                "{analysis_key}: human rcpt_* observation must remain untouched"
            );
            assert!(
                entries.iter().any(|o| {
                    o.receipt_id.as_deref() == Some(auto_rcpt_2.as_str()) && o.text == auto_text_v2
                }),
                "{analysis_key}: latest automated coreai:* observation must replace stale output in place"
            );
            assert!(
                entries.iter().all(|o| o.text != auto_text_v1),
                "{analysis_key}: stale automated observation text must not remain"
            );
        }

        // Unissued coreai:* receipt on visual.* must still be rejected by receipt validation.
        let forged = map.upsert_observation(MediaObservation {
            id: "forged_coreai".into(),
            asset_id: "clip-vis".into(),
            analysis_key: "visual.ocr".into(),
            start_sec: 1.0,
            end_sec: 3.0,
            text: "forged".into(),
            speaker: None,
            receipt_id: Some("coreai:forged_not_issued".into()),
        });
        assert!(
            forged.is_err(),
            "unverified coreai:* receipt must still fail issued_receipts validation"
        );
    }
}
