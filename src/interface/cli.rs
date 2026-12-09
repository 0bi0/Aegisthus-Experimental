// Command-line arguments
use clap::Parser;
use std::path::PathBuf;

// Aegisthus: a small GPT-style language model that continues your story
#[derive(Parser, Debug)]
#[command(name = "aegisthus", version)]
pub struct Cli {
    // The beginning of the story. Leave empty to start a fresh one
    #[arg(short, long, default_value = "")]
    pub prompt: String,

    // Write at least this many words (it then finishes the current sentence)
    #[arg(short, long, default_value_t = 100)]
    pub length: usize,

    // 0 = always the likeliest word; higher = more surprising, lower = safer
    #[arg(short, long, default_value_t = 0.8)]
    pub temperature: f32,

    // Only choose from the K likeliest tokens at each step (0 = off)
    #[arg(long, default_value_t = 50)]
    pub top_k: usize,

    // Fix the random seed to get the same output every time
    #[arg(long)]
    pub seed: Option<u64>,

    // Which model size to use (must match how it was trained)
    #[arg(long, default_value = "tinystories")]
    pub preset: String,

    // Path to the trained weights (.safetensors)
    // Default: data/tokenized/<dataset>/ckpt_<preset>.safetensors
    #[arg(short, long)]
    pub checkpoint: Option<PathBuf>,
}
