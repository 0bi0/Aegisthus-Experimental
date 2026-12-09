# Training Aegisthus on Linux

[← Back to the README](../README.md)

## What you need

- **Rust** and a **C compiler**
- An **NVIDIA GPU** with its driver installed, plus the **CUDA toolkit** (`nvcc`)

> [!TIP]
> **No NVIDIA GPU?** The code uses CUDA, which only works on NVIDIA cards. On AMD or Intel hardware it falls back to the CPU, which is fine for checking that everything runs but far too slow for real training. Leave off `--features cuda` when building.

## 1. Install the tools

```sh
# Debian-based distros (Debian, Ubuntu, Mint)
sudo apt update
sudo apt install build-essential curl git nvidia-cuda-toolkit
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Arch-based distros (Arch, Manjaro, CachyOS)
sudo pacman -Syu
sudo pacman -S base-devel git rustup cuda
rustup default stable
echo 'export PATH=/opt/cuda/bin:$PATH' >> ~/.bashrc     # fish: fish_add_path /opt/cuda/bin
echo 'export CUDA_PATH=/opt/cuda' >> ~/.bashrc           # fish: set -Ux CUDA_PATH /opt/cuda

# RHEL-based distros (Fedora, RHEL, Rocky)
sudo dnf install gcc gcc-c++ make curl git
# First add NVIDIA's CUDA repo for your release: https://developer.nvidia.com/cuda-downloads
sudo dnf install cuda-toolkit
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

Open a new terminal afterwards, then check:

```sh
cargo --version
nvidia-smi         # should list your GPU
nvcc --version     # should print the CUDA toolkit version
```

## 2. Get the data

All datasets go in a `data/` folder in the project root. Run these commands from the project root.

```
Aegisthus-Experimental/
└── data/
    ├── tinyshakespeare/input.txt
    ├── tinystories/
    │   ├── TinyStoriesV2-GPT4-train.txt
    │   └── TinyStoriesV2-GPT4-valid.txt
    ├── fineweb-edu/
    │   ├── sample/10BT/000_00000.parquet ... 012_00000.parquet
    │   └── val/013_00000.parquet
    └── tokenized/          (created later by the tokenizer)
```

> [!TIP]
> TinyStories alone is enough to train and learn from. FineWeb-Edu is very large, so skip it unless you want it.

**TinyShakespeare** (1 MB, only used by the small character-level experiment, not by the main training run):
```sh
mkdir -p data/tinyshakespeare
curl -L -o data/tinyshakespeare/input.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

**TinyStories** (about 2.2 GB):
```sh
mkdir -p data/tinystories
curl -L -o data/tinystories/TinyStoriesV2-GPT4-train.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
curl -L -o data/tinystories/TinyStoriesV2-GPT4-valid.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
```

**FineWeb-Edu, 10BT sample** (roughly 25-30 GB). This needs the Hugging Face CLI:
```sh
pip install -U huggingface_hub
hf download HuggingFaceFW/fineweb-edu --repo-type dataset \
  --include "sample/10BT/*" --local-dir data/fineweb-edu

# keep the last shard aside as the validation set
mkdir -p data/fineweb-edu/val
mv data/fineweb-edu/sample/10BT/013_00000.parquet data/fineweb-edu/val/
```

## 3. Build, tokenize and train

```sh
cargo build --release --features cuda
```
The first CUDA build takes several minutes while candle compiles its GPU kernels.

Tokenizing converts the text into numbers once, so training can read it quickly:
```sh
./target/release/tokenize data/tinystories/TinyStoriesV2-GPT4-train.txt data/tokenized/tinystories/train_000.bin
./target/release/tokenize data/tinystories/TinyStoriesV2-GPT4-valid.txt data/tokenized/tinystories/val_000.bin
```

Then train (about 2 hours on an RTX 3060 12GB):
```sh
./target/release/train tinystories data/tokenized/tinystories
```

For FineWeb-Edu:
```sh
for f in data/fineweb-edu/sample/10BT/*.parquet; do
  ./target/release/tokenize $f data/tokenized/fineweb-edu/train_$(basename $f .parquet).bin
done
./target/release/tokenize data/fineweb-edu/val/013_00000.parquet data/tokenized/fineweb-edu/val_013.bin
```

> [!TIP]
> **fish shell:** use `$(...)` → `(...)`, i.e. `train_(basename $f .parquet).bin`, and end the loop with `end` instead of `done`.

## 4. Use your model

Training saves the weights to `data/tokenized/tinystories/ckpt_tinystories.safetensors`. Then see [How to use](../../README.md#how-to-use) in the README.

## Troubleshooting

| Problem | Fix |
|---|---|
| Training prints `device: Cpu` | Rebuild with `--features cuda` |
| `CUDA_ERROR_OUT_OF_MEMORY` | In `src/training/config.rs`, lower `batch_size` and raise `grad_accum` by the same factor |
| `Unsupported cuda toolkit version: 13.x` during the build | Set `CUDARC_CUDA_VERSION=13000` before `cargo build` (fish: `set -x CUDARC_CUDA_VERSION 13000`) |
| `nvcc` not found | Add the toolkit's `bin` folder to `PATH` (Arch: `/opt/cuda/bin`) |
| nvcc complains about the host compiler | Point it at an older gcc, e.g. `NVCC_CCBIN=/usr/bin/gcc-14` |
| Build can't pick your GPU architecture | Set `CUDA_COMPUTE_CAP` to your GPU's value without the dot (RTX 3060 = `86`) |