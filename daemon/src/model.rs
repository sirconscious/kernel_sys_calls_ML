//! The exported model (see python/sysids/export.py) and its scoring formula:
//!
//!   v_i   = (1 + ln count_i) * idf_i      for every known n-gram in the window
//!   score = intercept + sum_i weight_i * v_i / ||v||_2
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use rustc_hash::FxHashMap;
use serde::Deserialize;

const FORMAT_VERSION: u32 = 1;
const TOKEN_BITS: u32 = 12;
const MAX_NGRAM: usize = 4;

#[derive(Deserialize)]
struct Feature {
    ngram: Vec<u16>,
    idf: f64,
    weight: f64,
}

#[derive(Deserialize)]
pub struct TestVector {
    pub tokens: Vec<u16>,
    pub score: f64,
}

#[derive(Deserialize)]
struct ModelFile {
    format_version: u32,
    window: usize,
    stride: usize,
    ngram_max: usize,
    threshold: f64,
    alert_k: u32,
    alert_m: u32,
    tokens: Vec<String>,
    x86_64_to_token: Vec<u16>,
    intercept: f64,
    features: Vec<Feature>,
    #[serde(default)]
    test_vectors: Vec<TestVector>,
}

pub struct Model {
    pub window: usize,
    pub stride: usize,
    pub ngram_max: usize,
    pub threshold: f64,
    pub alert_k: u32,
    pub alert_m: u32,
    pub tokens: Vec<String>,
    pub test_vectors: Vec<TestVector>,
    nr_to_token: Vec<u16>,
    intercept: f64,
    index: FxHashMap<u64, u32>,
    idf: Vec<f64>,
    weight: Vec<f64>,
}

/// Packs an n-gram of 12-bit token ids (n <= 4) into one hash key.
#[inline]
fn key(gram: &[u16]) -> u64 {
    let mut k = gram.len() as u64;
    for (i, &t) in gram.iter().enumerate() {
        k |= (t as u64) << (8 + TOKEN_BITS as usize * i);
    }
    k
}

impl Model {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let f: ModelFile = serde_json::from_str(&text).context("parsing model JSON")?;
        if f.format_version != FORMAT_VERSION {
            bail!("model format {} not supported (expected {FORMAT_VERSION})", f.format_version);
        }
        if f.tokens.len() >= 1 << TOKEN_BITS || f.ngram_max > MAX_NGRAM || f.ngram_max == 0 {
            bail!("model too large: {} tokens, n-grams up to {}", f.tokens.len(), f.ngram_max);
        }
        if f.window == 0 || f.stride == 0 || f.alert_m == 0 || f.alert_m > 32 {
            bail!("invalid window/stride/alert settings in model");
        }
        let mut index = FxHashMap::default();
        let (mut idf, mut weight) = (Vec::new(), Vec::new());
        for (i, feat) in f.features.iter().enumerate() {
            if feat.ngram.is_empty() || feat.ngram.len() > f.ngram_max {
                bail!("feature {i} has a bad n-gram length");
            }
            index.insert(key(&feat.ngram), i as u32);
            idf.push(feat.idf);
            weight.push(feat.weight);
        }
        Ok(Model {
            window: f.window,
            stride: f.stride,
            ngram_max: f.ngram_max,
            threshold: f.threshold,
            alert_k: f.alert_k,
            alert_m: f.alert_m,
            tokens: f.tokens,
            test_vectors: f.test_vectors,
            nr_to_token: f.x86_64_to_token,
            intercept: f.intercept,
            index,
            idf,
            weight,
        })
    }

    /// Token for an x86_64 syscall number; 0 (unknown) when out of range.
    #[inline]
    pub fn token(&self, nr: i32) -> u16 {
        usize::try_from(nr).ok().and_then(|i| self.nr_to_token.get(i).copied()).unwrap_or(0)
    }

    pub fn n_features(&self) -> usize {
        self.idf.len()
    }

    /// Linear score (logit) of one window. `scratch` is reused between calls.
    pub fn score(&self, window: &[u16], scratch: &mut FxHashMap<u32, u32>) -> f64 {
        scratch.clear();
        for n in 1..=self.ngram_max.min(window.len()) {
            for gram in window.windows(n) {
                if let Some(&f) = self.index.get(&key(gram)) {
                    *scratch.entry(f).or_insert(0) += 1;
                }
            }
        }
        if scratch.is_empty() {
            return self.intercept;
        }
        let (mut dot, mut sumsq) = (0.0, 0.0);
        for (&f, &c) in scratch.iter() {
            let v = (1.0 + (c as f64).ln()) * self.idf[f as usize];
            dot += self.weight[f as usize] * v;
            sumsq += v * v;
        }
        self.intercept + dot / sumsq.sqrt()
    }

    pub fn token_names(&self, window: &[u16]) -> Vec<&str> {
        window.iter().map(|&t| self.tokens.get(t as usize).map_or("<unk>", |s| s.as_str())).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_distinct_for_lengths_and_orders() {
        assert_ne!(key(&[1]), key(&[1, 0]));
        assert_ne!(key(&[1, 2]), key(&[2, 1]));
        assert_ne!(key(&[4095, 4095, 4095]), key(&[4095, 4095, 4095, 0]));
    }
}
