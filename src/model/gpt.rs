// The GPT architecture: attention, MLP, transformer blocks, and the full model

use super::config::{ModelConfig, EOT, REAL_VOCAB, VOCAB_SIZE};
use super::sampling::sample_next;
use anyhow::Result;
use candle_core::{Device, IndexOp, Tensor, D};
use candle_nn::{layer_norm, loss, ops, Embedding, Init, LayerNorm, Linear, Module, VarBuilder};
use rand::Rng;

fn linear(vb: VarBuilder, in_dim: usize, out_dim: usize, std: f64) -> Result<Linear> {
    let w = vb.get_with_hints((out_dim, in_dim), "weight", Init::Randn { mean: 0., stdev: std })?;
    let b = vb.get_with_hints(out_dim, "bias", Init::Const(0.))?;
    Ok(Linear::new(w, Some(b)))
}

fn embed(vb: VarBuilder, n: usize, dim: usize) -> Result<Embedding> {
    let w = vb.get_with_hints((n, dim), "weight", Init::Randn { mean: 0., stdev: 0.02 })?;
    Ok(Embedding::new(w, dim))
}

fn maybe_dropout(x: &Tensor, p: f32, train: bool) -> Result<Tensor> {
    if train && p > 0.0 { Ok(ops::dropout(x, p)?) } else { Ok(x.clone()) }
}

// Causal self-attention with all heads fused into single matmuls
struct Attention {
    c_attn: Linear, // n_embd -> 3*n_embd (q, k, v)
    c_proj: Linear,
    mask: Tensor, // (block, block) u8, 1 = masked (future)
    n_head: usize,
    dropout: f32,
}

impl Attention {
    fn new(vb: VarBuilder, cfg: &ModelConfig, mask: &Tensor) -> Result<Self> {
        let proj_std = 0.02 / ((2 * cfg.n_layer) as f64).sqrt(); // GPT-2 residual scaling
        Ok(Self {
            c_attn: linear(vb.pp("c_attn"), cfg.n_embd, 3 * cfg.n_embd, 0.02)?,
            c_proj: linear(vb.pp("c_proj"), cfg.n_embd, cfg.n_embd, proj_std)?,
            mask: mask.clone(),
            n_head: cfg.n_head,
            dropout: cfg.dropout,
        })
    }

    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let (b, t, c) = x.dims3()?;
        let hs = c / self.n_head;
        let qkv = self.c_attn.forward(x)?; // (B,T,3C)
        let split = |i: usize| -> Result<Tensor> {
            Ok(qkv
                .narrow(D::Minus1, i * c, c)?
                .reshape((b, t, self.n_head, hs))?
                .transpose(1, 2)?
                .contiguous()?) // (B,H,T,hs)
        };
        let (q, k, v) = (split(0)?, split(1)?, split(2)?);
        let att = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * (hs as f64).powf(-0.5))?; // (B,H,T,T)
        let mask = self.mask.i((..t, ..t))?.broadcast_as(att.dims())?;
        let neg_inf = Tensor::full(f32::NEG_INFINITY, att.dims(), att.device())?;
        let att = mask.where_cond(&neg_inf, &att)?;
        let att = ops::softmax(&att, D::Minus1)?;
        let att = maybe_dropout(&att, self.dropout, train)?;
        let y = att.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, t, c))?;
        let y = self.c_proj.forward(&y)?;
        maybe_dropout(&y, self.dropout, train)
    }
}

struct Mlp {
    fc: Linear,
    proj: Linear,
    dropout: f32,
}

impl Mlp {
    fn new(vb: VarBuilder, cfg: &ModelConfig) -> Result<Self> {
        let proj_std = 0.02 / ((2 * cfg.n_layer) as f64).sqrt();
        Ok(Self {
            fc: linear(vb.pp("fc"), cfg.n_embd, 4 * cfg.n_embd, 0.02)?,
            proj: linear(vb.pp("proj"), 4 * cfg.n_embd, cfg.n_embd, proj_std)?,
            dropout: cfg.dropout,
        })
    }

    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let x = self.fc.forward(x)?.gelu()?;
        let x = self.proj.forward(&x)?;
        maybe_dropout(&x, self.dropout, train)
    }
}

struct Block {
    attn: Attention,
    mlp: Mlp,
    ln1: LayerNorm,
    ln2: LayerNorm,
}

impl Block {
    fn new(vb: VarBuilder, cfg: &ModelConfig, mask: &Tensor) -> Result<Self> {
        Ok(Self {
            attn: Attention::new(vb.pp("attn"), cfg, mask)?,
            mlp: Mlp::new(vb.pp("mlp"), cfg)?,
            ln1: layer_norm(cfg.n_embd, 1e-5, vb.pp("ln1"))?,
            ln2: layer_norm(cfg.n_embd, 1e-5, vb.pp("ln2"))?,
        })
    }

    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let x = (x + self.attn.forward(&self.ln1.forward(x)?, train)?)?;
        let x = (&x + self.mlp.forward(&self.ln2.forward(&x)?, train)?)?;
        Ok(x)
    }
}

pub struct Gpt {
    wte: Embedding,
    wpe: Embedding,
    blocks: Vec<Block>,
    ln_f: LayerNorm,
    device: Device,
    block_size: usize,
}

impl Gpt {
    pub fn new(vb: VarBuilder, cfg: &ModelConfig, device: &Device) -> Result<Self> {
        let mask: Vec<u8> = (0..cfg.block_size)
            .flat_map(|i| (0..cfg.block_size).map(move |j| u8::from(j > i)))
            .collect();
        let mask = Tensor::from_vec(mask, (cfg.block_size, cfg.block_size), device)?;
        let blocks = (0..cfg.n_layer)
            .map(|i| Block::new(vb.pp(format!("blocks.{i}")), cfg, &mask))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            wte: embed(vb.pp("wte"), VOCAB_SIZE, cfg.n_embd)?,
            wpe: embed(vb.pp("wpe"), cfg.block_size, cfg.n_embd)?,
            blocks,
            ln_f: layer_norm(cfg.n_embd, 1e-5, vb.pp("ln_f"))?,
            device: device.clone(),
            block_size: cfg.block_size,
        })
    }

    pub fn forward(&self, idx: &Tensor, targets: Option<&Tensor>, train: bool) -> Result<(Tensor, Option<Tensor>)> {
        let (_b, t) = idx.dims2()?;
        let tok = self.wte.forward(idx)?;
        let pos = self.wpe.forward(&Tensor::arange(0u32, t as u32, &self.device)?)?;
        let mut x = tok.broadcast_add(&pos)?;
        for blk in &self.blocks {
            x = blk.forward(&x, train)?;
        }
        let x = self.ln_f.forward(&x)?;
        // weight tying: the output head reuses the token embedding matrix
        let logits = x.broadcast_matmul(&self.wte.embeddings().t()?.contiguous()?)?; // (B,T,V)
        let loss = match targets {
            None => None,
            Some(y) => {
                let (b, t, c) = logits.dims3()?;
                Some(loss::cross_entropy(&logits.reshape((b * t, c))?, &y.reshape(b * t)?)?)
            }
        };
        Ok((logits, loss))
    }

    // Predict one token to follow `context`.
    // Only the last `block_size` tokens are used (the model's context window).
    // If `allow_eot = false` forbids ending the story (the <|endoftext|> token)
    pub fn next_token(
        &self,
        context: &[u32],
        temperature: f32,
        top_k: Option<usize>,
        allow_eot: bool,
        rng: &mut impl Rng,
    ) -> Result<u32> {
        let start = context.len().saturating_sub(self.block_size);
        let cond = &context[start..];
        let x = Tensor::from_slice(cond, cond.len(), &self.device)?.unsqueeze(0)?;
        let (logits, _) = self.forward(&x, None, false)?;
        // keep only real tokens (ids >= 50257 are padding and never valid)
        let last = logits.i((0, cond.len() - 1))?.narrow(0, 0, REAL_VOCAB)?;
        let mut scores = last.to_vec1::<f32>()?;
        if !allow_eot {
            scores[EOT as usize] = f32::NEG_INFINITY;
        }
        sample_next(&scores, temperature, top_k, rng)
    }

    // Generate up to `max_new_tokens`, stopping early at <|endoftext|>.
    // Returns the context plus the new tokens
    pub fn generate(
        &self,
        mut idx: Vec<u32>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: Option<usize>,
        rng: &mut impl Rng,
    ) -> Result<Vec<u32>> {
        for _ in 0..max_new_tokens {
            let next = self.next_token(&idx, temperature, top_k, true, rng)?;
            if next == EOT {
                break;
            }
            idx.push(next);
        }
        Ok(idx)
    }
}
