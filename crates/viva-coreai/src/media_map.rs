//! Three-Valued Logic (`ProvenTrue` / `ProvenFalse` / `Unknown`) Media Map & Observation Ledger.
//!
//! Ensures AI editing agents distinguish continuous proven absence from unanalyzed `gaps`
//! across video/audio assets, and validates viewing receipts before accepting visual claims.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};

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

    pub fn issue_viewing_receipt(&mut self, asset_id: &str, context_tag: &str) -> Option<String> {
        let asset = self.assets.get_mut(asset_id)?;
        let mut h = Sha256::new();
        h.update(asset_id.as_bytes());
        h.update(context_tag.as_bytes());
        h.update((asset.issued_receipts.len() as u64).to_le_bytes());
        let rcpt = format!("rcpt_{}", &hex::encode(h.finalize())[..12]);
        asset.issued_receipts.insert(rcpt.clone());
        Some(rcpt)
    }

    /// Records a visual observation only if backed by an authentic Viva viewing receipt (`receipt_id`).
    pub fn record_receipt_observation(&mut self, obs: MediaObservation) -> anyhow::Result<()> {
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
        self.observations.push(obs);
        Ok(())
    }

    /// Evaluates a query using strict Three-Valued Logic (`ProvenTrue` / `ProvenFalse` / `Unknown`).
    pub fn query(&self, q: &MediaMapQuery) -> MediaMapQueryResult {
        let key = q.analysis_key.as_deref().unwrap_or("speech.transcript");
        let needle = q.text_contains.as_ref().map(|s| s.to_lowercase());

        let matches: Vec<MediaObservation> = self
            .observations
            .iter()
            .filter(|o| {
                if let Some(ref aid) = q.asset_id
                    && &o.asset_id != aid
                {
                    return false;
                }
                if let Some(ref k) = q.analysis_key
                    && &o.analysis_key != k
                {
                    return false;
                }
                if let Some(ref n) = needle
                    && !o.text.to_lowercase().contains(n)
                {
                    return false;
                }
                true
            })
            .cloned()
            .collect();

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

        let truth = if !matches.is_empty() {
            TruthValue::ProvenTrue
        } else if gaps.is_empty() {
            TruthValue::ProvenFalse
        } else {
            TruthValue::Unknown
        };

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
}
