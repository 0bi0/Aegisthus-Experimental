// Model constants and size presets.

pub const VOCAB_SIZE: usize = 50304; // 50257 GPT-2 tokens, padded to a multiple of 64
pub const REAL_VOCAB: usize = 50257;
pub const EOT: u32 = 50256; // <|endoftext|>, which separates stories

// Everything that defines the *shape* of the network. A checkpoint can only be loaded
// into a model built with the same values it was trained with
#[derive(Clone, Copy, Debug)]
pub struct ModelConfig {
    pub n_layer: usize,
    pub n_head: usize,
    pub n_embd: usize,
    // The context window: how many tokens the model can look at when predicting the next one
    pub block_size: usize,
    pub dropout: f32,
}

impl ModelConfig {
    pub const PRESETS: &'static [&'static str] = &["tinystories", "fineweb"];

    pub fn preset(name: &str) -> Option<Self> {
        match name {
            // ~30M parameters
            "tinystories" => Some(Self { n_layer: 6, n_head: 6, n_embd: 384, block_size: 256, dropout: 0.0 }),
            // GPT-2 small, ~124M parameters
            "fineweb" => Some(Self { n_layer: 12, n_head: 12, n_embd: 768, block_size: 1024, dropout: 0.0 }),
            _ => None,
        }
    }
}
