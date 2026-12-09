# Training Aegisthus on macOS

[← Back to the README](../README.md)

> [!WARNING]
> There is no CUDA on macOS, so the model trains on the **CPU only**. That is fine for learning how the code works and for trying a few training steps, but a full run is far too slow. Treat this guide as a way to run the project, not to train a good model. (To get a usable model, train on a Linux or Windows machine with an NVIDIA GPU and copy the `.safetensors` file over.)

## 1. Install the tools

```sh
xcode-select --install
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

Open a new terminal afterwards, then check:
```sh
cargo --version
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
    └── tokenized/          (created later by the tokenizer)
```

**TinyStories** (about 2.2 GB):
```sh
mkdir -p data/tinystories
curl -L -o data/tinystories/TinyStoriesV2-GPT4-train.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
curl -L -o data/tinystories/TinyStoriesV2-GPT4-valid.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
```

**TinyShakespeare** (1 MB, only used by the small character-level experiment):
```sh
mkdir -p data/tinyshakespeare
curl -L -o data/tinyshakespeare/input.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

> [!NOTE]
> FineWeb-Edu is far too large to be useful on a CPU, so this guide leaves it out. The Linux guide shows how to get it.

## 3. Build, tokenize and train

```sh
cargo build --release
```

Tokenizing converts the text into numbers once, so training can read it quickly:
```sh
./target/release/tokenize data/tinystories/TinyStoriesV2-GPT4-train.txt data/tokenized/tinystories/train_000.bin
./target/release/tokenize data/tinystories/TinyStoriesV2-GPT4-valid.txt data/tokenized/tinystories/val_000.bin
```

Then train:
```sh
./target/release/train tinystories data/tokenized/tinystories
```

On a CPU, each step takes a long time. To just see it work, open `src/training/config.rs`, lower `max_iters` (for example to `20`) and `batch_size`, rebuild, and run it. Weights are saved every `eval_interval` steps.

## 4. Use your model

Training saves the weights to `data/tokenized/tinystories/ckpt_tinystories.safetensors`. Then see [How to use](../../README.md#how-to-use) in the README.