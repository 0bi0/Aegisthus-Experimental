// Bigram language model: each token looks up the logits for the next token in a table
use anyhow::Result;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{embedding, loss, AdamW, Embedding, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use rand::{rngs::StdRng, Rng, SeedableRng};
use aegisthus::{sample_from_logits, Dataset};

// Hyperparameters
const BATCH_SIZE: usize = 32;
const BLOCK_SIZE: usize = 8;
const MAX_ITERS: usize = 3000;
const EVAL_INTERVAL: usize = 300;
const LEARNING_RATE: f64 = 1e-2;
const EVAL_ITERS: usize = 200;

struct BigramLanguageModel {
    token_embedding_table: Embedding,
    device: Device,
}

impl BigramLanguageModel {
    fn new(vb: VarBuilder, vocab_size: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            token_embedding_table: embedding(vocab_size, vocab_size, vb.pp("token_embedding_table"))?,
            device: device.clone(),
        })
    }

    // idx, targets: (B, T) u32 tensors. Returns logits (B, T, C) and optional loss
    fn forward(&self, idx: &Tensor, targets: Option<&Tensor>) -> Result<(Tensor, Option<Tensor>)> {
        let logits = self.token_embedding_table.forward(idx)?; // (B,T,C)
        let loss = match targets {
            None => None,
            Some(y) => {
                let (b, t, c) = logits.dims3()?;
                let l = logits.reshape((b * t, c))?;
                let y = y.reshape(b * t)?;
                Some(loss::cross_entropy(&l, &y)?)
            }
        };
        Ok((logits, loss))
    }

    fn generate(&self, mut idx: Vec<u32>, max_new_tokens: usize, rng: &mut impl Rng) -> Result<Vec<u32>> {
        for _ in 0..max_new_tokens {
            let x = Tensor::from_slice(&idx, idx.len(), &self.device)?.unsqueeze(0)?; // (1,T)
            let (logits, _) = self.forward(&x, None)?;
            let last = logits.i((0, idx.len() - 1))?; // (C,)
            idx.push(sample_from_logits(&last, rng)?);
        }
        Ok(idx)
    }
}

fn estimate_loss(
    model: &BigramLanguageModel,
    data: &Dataset,
    rng: &mut StdRng,
    device: &Device,
) -> Result<(f32, f32)> {
    let mut out = [0f32; 2];
    for (slot, train) in [true, false].into_iter().enumerate() {
        let mut sum = 0f32;
        for _ in 0..EVAL_ITERS {
            let (x, y) = data.get_batch(train, BATCH_SIZE, BLOCK_SIZE, rng, device)?;
            let (_, loss) = model.forward(&x, Some(&y))?;
            sum += loss.unwrap().to_scalar::<f32>()?;
        }
        out[slot] = sum / EVAL_ITERS as f32;
    }
    Ok((out[0], out[1]))
}

fn main() -> Result<()> {
    let device = Device::cuda_if_available(0)?;
    let _ = device.set_seed(1337); // errors on CPU (unsupported); safe to ignore
    let mut rng = StdRng::seed_from_u64(1337);

    // wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
    let data = Dataset::load("input.txt")?;

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = BigramLanguageModel::new(vb, data.vocab_size, &device)?;

    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW { lr: LEARNING_RATE, ..Default::default() },
    )?;

    for iter in 0..MAX_ITERS {
        if iter % EVAL_INTERVAL == 0 {
            let (tr, va) = estimate_loss(&model, &data, &mut rng, &device)?;
            println!("step {iter}: train loss {tr:.4}, val loss {va:.4}");
        }
        let (xb, yb) = data.get_batch(true, BATCH_SIZE, BLOCK_SIZE, &mut rng, &device)?;
        let (_, loss) = model.forward(&xb, Some(&yb))?;
        opt.backward_step(&loss.unwrap())?;
    }

    // generate from the model, starting from token 0 (a newline in tinyshakespeare)
    let out = model.generate(vec![0], 500, &mut rng)?;
    println!("{}", data.decode(&out));
    Ok(())
}