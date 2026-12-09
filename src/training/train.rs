// Train the GPT on pre-tokenized data (see tokenize.rs).
//
// usage: train <tinystories|fineweb> <tokenized_dir> [--resume]
//   <tokenized_dir> must contain train_*.bin and val_*.bin

use aegisthus::model::{checkpoint, Gpt, ModelConfig, Tokenizer, EOT};
use aegisthus::training::config::{TrainConfig, GRAD_CLIP};
use aegisthus::training::data::TokenDataset;
use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use rand::{rngs::StdRng, SeedableRng};
use std::time::Instant;

fn estimate_loss(model: &Gpt, data: &TokenDataset, tcfg: &TrainConfig, block_size: usize, rng: &mut StdRng, dev: &Device) -> Result<f32> {
    let mut sum = 0f32;
    for _ in 0..tcfg.eval_iters {
        let (x, y) = data.get_batch(tcfg.batch_size, block_size, rng, dev)?;
        let (_, loss) = model.forward(&x, Some(&y), false)?;
        sum += loss.unwrap().to_scalar::<f32>()?;
    }
    Ok(sum / tcfg.eval_iters as f32)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let preset = args.get(1).ok_or_else(|| anyhow!("usage: train <tinystories|fineweb> <tokenized_dir> [--resume]"))?;
    let dir = args.get(2).ok_or_else(|| anyhow!("missing <tokenized_dir>"))?;
    let resume = args.iter().any(|a| a == "--resume");
    let mcfg = ModelConfig::preset(preset).ok_or_else(|| anyhow!("unknown preset `{preset}`"))?;
    let tcfg = TrainConfig::preset(preset).ok_or_else(|| anyhow!("unknown preset `{preset}`"))?;

    let device = Device::cuda_if_available(0)?;
    println!("device: {:?}", device.location());
    let _ = device.set_seed(1337);
    let mut rng = StdRng::seed_from_u64(1337);

    let train = TokenDataset::open(dir, "train_")?;
    let val = TokenDataset::open(dir, "val_")?;
    println!("train: {:.1}M tokens, val: {:.1}M tokens", train.n_tokens() as f64 / 1e6, val.n_tokens() as f64 / 1e6);

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = Gpt::new(vb, &mcfg, &device)?;
    let ckpt = checkpoint::path_in(dir, preset);
    if resume {
        varmap.load(&ckpt)?; // weights only; optimizer state and step counter are not restored
        println!("loaded {ckpt}");
    }
    let vars = varmap.all_vars();
    let n_params: usize = vars.iter().map(|v| v.as_tensor().elem_count()).sum();
    println!("{:.1}M parameters", n_params as f64 / 1e6);

    let mut opt = AdamW::new(
        vars.clone(),
        ParamsAdamW { lr: tcfg.max_lr, beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1 },
    )?;

    let tokens_per_step = tcfg.batch_size * tcfg.grad_accum * mcfg.block_size;
    for iter in 0..tcfg.max_iters {
        if iter % tcfg.eval_interval == 0 || iter == tcfg.max_iters - 1 {
            let v = estimate_loss(&model, &val, &tcfg, mcfg.block_size, &mut rng, &device)?;
            println!("step {iter}: val loss {v:.4}");
            varmap.save(&ckpt)?;
        }

        let t0 = Instant::now();
        opt.set_learning_rate(tcfg.lr_at(iter));
        let mut step_loss = 0f32;
        let mut acc: Vec<Option<Tensor>> = vec![None; vars.len()];
        let mut grad_norm = 0f64;

        for micro in 0..tcfg.grad_accum {
            let (x, y) = train.get_batch(tcfg.batch_size, mcfg.block_size, &mut rng, &device)?;
            let (_, loss) = model.forward(&x, Some(&y), true)?;
            let loss = loss.unwrap();
            step_loss += loss.to_scalar::<f32>()? / tcfg.grad_accum as f32;
            let loss = (loss / tcfg.grad_accum as f64)?;
            let mut grads = loss.backward()?;
            let last = micro == tcfg.grad_accum - 1;

            // sum gradients across micro-batches
            for (i, v) in vars.iter().enumerate() {
                if let Some(g) = grads.get(v.as_tensor()) {
                    let g = match acc[i].take() {
                        Some(prev) => (prev + g)?,
                        None => g.clone(),
                    };
                    acc[i] = Some(g);
                }
            }
            if last {
                // clip the global gradient norm, write the summed grads back, and step
                let mut sq = 0f64;
                for a in acc.iter().flatten() {
                    sq += a.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
                }
                grad_norm = sq.sqrt();
                let scale = if grad_norm > GRAD_CLIP { GRAD_CLIP / grad_norm } else { 1.0 };
                for (i, v) in vars.iter().enumerate() {
                    if let Some(a) = acc[i].take() {
                        grads.insert(v.as_tensor(), (a * scale)?);
                    }
                }
                opt.step(&grads)?;
            }
        }

        if iter % 10 == 0 {
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "step {iter}: loss {step_loss:.4}, gnorm {grad_norm:.2}, lr {:.2e}, {:.0} tok/s",
                tcfg.lr_at(iter),
                tokens_per_step as f64 / dt
            );
        }
    }

    // sample from the trained model, starting from <|endoftext|>
    let tokenizer = Tokenizer::new()?;
    let out = model.generate(vec![EOT], 300, 0.8, Some(50), &mut rng)?;
    println!("{}", tokenizer.decode_lossy(&out[1..]));
    Ok(())
}
