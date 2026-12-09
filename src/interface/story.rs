// Continue a story from a prompt, printing it as it is written

use super::cli::Cli;
use crate::model::{checkpoint, ModelConfig, Tokenizer, EOT};
use anyhow::{anyhow, Result};
use candle_core::Device;
use rand::{rngs::StdRng, SeedableRng};
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

// Once the word target is reached, keep going only until the sentence ends,
// but for at most this many more tokens
const FINISH_SENTENCE_BUDGET: usize = 60;
// Safety cap on the total number of tokens, per requested word
const MAX_TOKENS_PER_WORD: usize = 4;

pub fn run(cli: Cli) -> Result<()> {
    let cfg = ModelConfig::preset(&cli.preset).ok_or_else(|| {
        anyhow!("unknown preset `{}` (available: {})", cli.preset, ModelConfig::PRESETS.join(", "))
    })?;
    let ckpt = match &cli.checkpoint {
        Some(p) => p.to_string_lossy().into_owned(),
        None => checkpoint::default_checkpoint(&cli.preset),
    };

    let device = Device::cuda_if_available(0)?;
    eprintln!("device: {:?}", device.location());
    let model = checkpoint::load_model(&cfg, &ckpt, &device)?;
    let tokenizer = Tokenizer::new()?;

    let seed = cli.seed.unwrap_or_else(|| {
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64
    });
    let mut rng = StdRng::seed_from_u64(seed);
    let top_k = if cli.top_k == 0 { None } else { Some(cli.top_k) };

    // A trailing space would split the next word's leading space off as its own token
    let prompt = cli.prompt.trim_end();
    let mut context = tokenizer.encode_prompt(prompt);
    let mut new_tokens: Vec<u32> = Vec::new();
    let mut printed = 0usize; // bytes of the continuation already shown
    let mut reached_at: Option<usize> = None; // token count when the word target was hit
    let max_tokens = cli.length * MAX_TOKENS_PER_WORD + FINISH_SENTENCE_BUDGET;

    let mut stdout = std::io::stdout();
    print!("{prompt}");
    stdout.flush()?;

    while new_tokens.len() < max_tokens {
        // The story may only end (<|endoftext|>) once we have written enough words
        let next = model.next_token(&context, cli.temperature, top_k, reached_at.is_some(), &mut rng)?;
        if next == EOT {
            break;
        }
        context.push(next);
        new_tokens.push(next);

        // Stream whatever text is now decodable.
        if let Some(text) = tokenizer.decode(&new_tokens) {
            print!("{}", &text[printed..]);
            stdout.flush()?;
            printed = text.len();

            if reached_at.is_none() && text.split_whitespace().count() >= cli.length {
                reached_at = Some(new_tokens.len());
            }
            if let Some(at) = reached_at {
                if ends_sentence(&text) || new_tokens.len() >= at + FINISH_SENTENCE_BUDGET {
                    break;
                }
            }
        }
    }
    println!();

    if cli.seed.is_none() {
        eprintln!("(seed {seed}; pass --seed {seed} to get this exact story again)");
    }
    Ok(())
}

// True if the text ends with . ! or ? (optionally followed by a closing quote)
fn ends_sentence(text: &str) -> bool {
    text.trim_end()
        .trim_end_matches(|c: char| matches!(c, '"' | '\'' | '”' | '’'))
        .ends_with(|c: char| matches!(c, '.' | '!' | '?'))
}
