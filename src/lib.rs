// Aegisthus: a small GPT-style language model, written from scratch on top of candle.
//
// - `model`     the network, tokenizer, sampling and checkpoint loading
// - `training`  shared training code (the `tokenize` and `train` programs live here too)
// - `interface` the command-line interface used by `main.rs`

pub mod interface;
pub mod model;
pub mod training;

// Re-exported at the crate root so older code (such as the bigram example) keeps compiling
pub use model::sampling::sample_from_logits;
pub use training::data::{Dataset, TokenDataset};