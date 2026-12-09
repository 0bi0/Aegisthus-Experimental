// Training data: a character-level dataset (for the small experiments) and a
// memory-mapped pre-tokenized dataset (for the real training run)
use anyhow::Result;
use candle_core::{Device, Tensor};
use memmap2::Mmap;
use rand::Rng;
use std::collections::{BTreeSet, HashMap};

pub struct Dataset {
    pub vocab_size: usize,
    chars: Vec<char>,
    stoi: HashMap<char, u32>,
    train: Vec<u32>,
    val: Vec<u32>,
}

impl Dataset {
    // Read a text file, build a char-level vocabulary, and split 90/10 into train/val
    pub fn load(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        // BTreeSet iterates in sorted (code point) order, like Python's sorted(set(text))
        let chars: Vec<char> = text.chars().collect::<BTreeSet<_>>().into_iter().collect();
        let stoi: HashMap<char, u32> =
            chars.iter().enumerate().map(|(i, &c)| (c, i as u32)).collect();
        let data: Vec<u32> = text.chars().map(|c| stoi[&c]).collect();
        let n = (0.9 * data.len() as f64) as usize;
        Ok(Self {
            vocab_size: chars.len(),
            chars,
            stoi,
            train: data[..n].to_vec(),
            val: data[n..].to_vec(),
        })
    }

    pub fn encode(&self, s: &str) -> Vec<u32> {
        s.chars().map(|c| self.stoi[&c]).collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        ids.iter().map(|&i| self.chars[i as usize]).collect()
    }

    // Random batch of (inputs, targets), both shaped (batch_size, block_size)
    // Targets are the inputs shifted by one position
    pub fn get_batch(
        &self,
        train: bool,
        batch_size: usize,
        block_size: usize,
        rng: &mut impl Rng,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let data = if train { &self.train } else { &self.val };
        let mut xs = Vec::with_capacity(batch_size * block_size);
        let mut ys = Vec::with_capacity(batch_size * block_size);
        for _ in 0..batch_size {
            let i = rng.gen_range(0..data.len() - block_size);
            xs.extend_from_slice(&data[i..i + block_size]);
            ys.extend_from_slice(&data[i + 1..i + block_size + 1]);
        }
        let x = Tensor::from_vec(xs, (batch_size, block_size), device)?;
        let y = Tensor::from_vec(ys, (batch_size, block_size), device)?;
        Ok((x, y))
    }
}

// Pre-tokenized corpus: one or more `<prefix>*.bin` files of little-endian u16 token ids,
// memory-mapped so the OS pages data in on demand (works for corpora far larger than RAM)
pub struct TokenDataset {
    shards: Vec<Mmap>,
}

impl TokenDataset {
    pub fn open(dir: &str, prefix: &str) -> Result<Self> {
        let mut paths: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.extension().map_or(false, |x| x == "bin")
                    && p.file_name().and_then(|n| n.to_str()).map_or(false, |n| n.starts_with(prefix))
            })
            .collect();
        paths.sort();
        if paths.is_empty() {
            anyhow::bail!("no {prefix}*.bin files found in {dir}");
        }
        let shards = paths
            .iter()
            .map(|p| -> Result<Mmap> {
                let f = std::fs::File::open(p)?;
                Ok(unsafe { Mmap::map(&f)? })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { shards })
    }

    pub fn n_tokens(&self) -> usize {
        self.shards.iter().map(|m| m.len() / 2).sum()
    }

    // Random (inputs, targets) batch, each (batch_size, block_size) u32. Windows never
    // cross shard boundaries; shards are picked in proportion to their size
    pub fn get_batch(
        &self,
        batch_size: usize,
        block_size: usize,
        rng: &mut impl Rng,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let usable: Vec<usize> = self
            .shards
            .iter()
            .map(|m| (m.len() / 2).saturating_sub(block_size + 1))
            .collect();
        let total: usize = usable.iter().sum();
        let mut xs = Vec::with_capacity(batch_size * block_size);
        let mut ys = Vec::with_capacity(batch_size * block_size);
        for _ in 0..batch_size {
            let mut r = rng.gen_range(0..total);
            let mut s = 0;
            while r >= usable[s] {
                r -= usable[s];
                s += 1;
            }
            let bytes = &self.shards[s][2 * r..2 * (r + block_size + 1)];
            let toks: Vec<u32> = bytes
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]) as u32)
                .collect();
            xs.extend_from_slice(&toks[..block_size]);
            ys.extend_from_slice(&toks[1..]);
        }
        Ok((
            Tensor::from_vec(xs, (batch_size, block_size), device)?,
            Tensor::from_vec(ys, (batch_size, block_size), device)?,
        ))
    }
}
