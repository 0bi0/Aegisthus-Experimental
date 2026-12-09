// Text <-> token ids, using the GPT-2 byte-pair encoding (50,257 tokens)

use super::config::EOT;
use anyhow::Result;
use tiktoken_rs::{r50k_base, CoreBPE};

pub struct Tokenizer {
    bpe: CoreBPE,
}

impl Tokenizer {
    pub fn new() -> Result<Self> {
        Ok(Self { bpe: r50k_base()? })
    }

    // Turn a prompt into token ids. Every training story starts with <|endoftext|>,
    // so the prompt does too
    pub fn encode_prompt(&self, prompt: &str) -> Vec<u32> {
        let mut ids = vec![EOT];
        ids.extend(self.bpe.encode_ordinary(prompt).into_iter().map(|t| t as u32));
        ids
    }

    // Token ids -> text. Returns `None` if the ids end in the middle of a multi-byte
    // character (the next token will complete it)
    pub fn decode(&self, ids: &[u32]) -> Option<String> {
        self.bpe
            .decode(ids.iter().map(|&t| t.try_into().unwrap()).collect::<Vec<_>>())
            .ok()
    }

    // Like `decode`, but drops trailing tokens until the text is valid
    pub fn decode_lossy(&self, ids: &[u32]) -> String {
        let mut ids = ids.to_vec();
        loop {
            if let Some(text) = self.decode(&ids) {
                return text;
            }
            if ids.pop().is_none() {
                return String::new();
            }
        }
    }
}
