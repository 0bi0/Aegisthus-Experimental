// Hyperparameters for a training run (as opposed to the model's shape: see model/config.rs)

// Largest allowed global gradient norm; bigger gradients are scaled down to this
pub const GRAD_CLIP: f64 = 1.0;

#[derive(Clone, Copy, Debug)]
pub struct TrainConfig {
    pub batch_size: usize,    // sequences per forward/backward pass (what uses GPU memory)
    pub grad_accum: usize,    // passes summed before each weight update
    pub max_iters: usize,     // number of weight updates (steps)
    pub eval_interval: usize, // steps between validation runs (and checkpoint saves)
    pub eval_iters: usize,    // batches averaged per validation run
    pub max_lr: f64,
    pub min_lr: f64,
    pub warmup_iters: usize,
}

impl TrainConfig {
    pub fn preset(name: &str) -> Option<Self> {
        match name {
            // 8 * 8 * 256 = ~16k tokens per step, 4k steps = ~66M tokens
            "tinystories" => Some(Self {
                batch_size: 8, grad_accum: 8, max_iters: 4_000,
                eval_interval: 500, eval_iters: 50,
                max_lr: 3e-4, min_lr: 3e-5, warmup_iters: 200,
            }),
            // ~0.5M tokens per step, one pass over 10BT = ~19k steps
            "fineweb" => Some(Self {
                batch_size: 8, grad_accum: 64, max_iters: 19_073,
                eval_interval: 250, eval_iters: 20,
                max_lr: 6e-4, min_lr: 6e-5, warmup_iters: 715,
            }),
            _ => None,
        }
    }

    // Learning rate at step `it`: linear warmup, then cosine decay down to `min_lr`
    pub fn lr_at(&self, it: usize) -> f64 {
        if it < self.warmup_iters {
            return self.max_lr * (it + 1) as f64 / self.warmup_iters as f64;
        }
        if it >= self.max_iters {
            return self.min_lr;
        }
        let ratio = (it - self.warmup_iters) as f64 / (self.max_iters - self.warmup_iters) as f64;
        let coeff = 0.5 * (1.0 + (std::f64::consts::PI * ratio).cos());
        self.min_lr + coeff * (self.max_lr - self.min_lr)
    }
}
