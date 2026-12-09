// Aegisthus Experimental | 30-125M Parameters | 09/12/2026

// GPT-style Language Model, written in Rust on top of candle
// Thanks to https://karpathy.ai/zero-to-hero.html for the learning material

// [DISCLAIMER]
// This project was built as a learning exercise for understanding ML and is not intended for production use

/* Project structure:
 *   src/ - Core architecture and training code
 *   src/training/ - Training code, including the `tokenize` and `train` programmes
 *   src/interface/ - Command-line interface for the model
 *   src/model/ - Model architecture, tokenizer, sampling, and checkpoint loading
 */

fn main() -> anyhow::Result<()> {
    aegisthus::interface::run()
}