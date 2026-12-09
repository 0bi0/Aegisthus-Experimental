// Turning the model's raw scores (logits) into a chosen token

use anyhow::Result;
use candle_core::{Tensor, D};
use rand::distributions::{Distribution, WeightedIndex};
use rand::Rng;

// Pick the next token from raw logits.
// - `temperature` < 1 is more predictable, > 1 more random; 0 always picks the most likely token.
// - `top_k` keeps only the k most likely tokens before sampling
pub fn sample_next(
    logits: &[f32],
    temperature: f32,
    top_k: Option<usize>,
    rng: &mut impl Rng,
) -> Result<u32> {
    if temperature <= 0.0 {
        let (best, _) = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        return Ok(best as u32);
    }
    let mut scores: Vec<f32> = logits.iter().map(|l| l / temperature).collect();
    if let Some(k) = top_k {
        if k > 0 && k < scores.len() {
            let mut sorted = scores.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let threshold = sorted[k - 1];
            for s in scores.iter_mut() {
                if *s < threshold {
                    *s = f32::NEG_INFINITY;
                }
            }
        }
    }
    // softmax (subtract the max for numerical stability), then sample
    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let dist = WeightedIndex::new(&weights)?;
    Ok(dist.sample(rng) as u32)
}

// Sample from a 1-D logits tensor with plain softmax (no temperature or top-k)
pub fn sample_from_logits(logits: &Tensor, rng: &mut impl Rng) -> Result<u32> {
    let probs = candle_nn::ops::softmax(logits, D::Minus1)?.to_vec1::<f32>()?;
    let dist = WeightedIndex::new(&probs)?;
    Ok(dist.sample(rng) as u32)
}
