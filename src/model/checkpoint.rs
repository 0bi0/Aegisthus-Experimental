// Saving locations and loading trained weights

use super::config::ModelConfig;
use super::gpt::Gpt;
use anyhow::{anyhow, bail, Result};
use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use std::path::Path;

// Where `train` saves the weights for `preset` inside the tokenized-data folder `dir`
pub fn path_in(dir: &str, preset: &str) -> String {
    format!("{dir}/ckpt_{preset}.safetensors")
}

// Where the `aegisthus` command looks by default (relative to the folder you run it from)
pub fn default_checkpoint(preset: &str) -> String {
    let dir = match preset {
        "fineweb" => "data/tokenized/fineweb-edu",
        _ => "data/tokenized/tinystories",
    };
    path_in(dir, preset)
}

// Build the model and fill it with the trained weights from `path`
pub fn load_model(cfg: &ModelConfig, path: &str, device: &Device) -> Result<Gpt> {
    if !Path::new(path).exists() {
        bail!(
            "checkpoint not found: {path}\n\
             Train the model first (see the README), or point --checkpoint at your .safetensors file."
        );
    }
    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let model = Gpt::new(vb, cfg, device)?;
    varmap
        .load(path)
        .map_err(|e| anyhow!("could not load {path}: {e}\n(was it trained with the same --preset?)"))?;
    Ok(model)
}
