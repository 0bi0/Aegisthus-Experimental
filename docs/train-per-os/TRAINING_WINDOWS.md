# Training Aegisthus on Windows

[← Back to the README](../README.md)

All commands here are for **PowerShell**.

## What you need

- **Rust** and the **Visual Studio C++ build tools**
- An **NVIDIA GPU** with its driver installed, plus the **CUDA toolkit** (`nvcc`)

> [!TIP]
> **No NVIDIA GPU?** The code uses CUDA, which only works on NVIDIA cards. On AMD or Intel hardware it falls back to the CPU, which is fine for checking that everything runs but far too slow for real training. Leave off `--features cuda` when building.

## 1. Install the tools

```powershell
winget install Rustlang.Rustup
winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
winget install Nvidia.CUDA
```

Close and reopen PowerShell (use **Developer PowerShell for VS** so that CUDA can find the C++ compiler), then check:

```powershell
cargo --version
nvidia-smi         # should list your GPU
nvcc --version     # should print the CUDA toolkit version
```

## 2. Get the data

All datasets go in a `data\` folder in the project root. Run these commands from the project root.

```
Aegisthus-Experimental\
└── data\
    ├── tinyshakespeare\input.txt
    ├── tinystories\
    │   ├── TinyStoriesV2-GPT4-train.txt
    │   └── TinyStoriesV2-GPT4-valid.txt
    ├── fineweb-edu\
    │   ├── sample\10BT\000_00000.parquet ... 012_00000.parquet
    │   └── val\013_00000.parquet
    └── tokenized\          (created later by the tokenizer)
```

> [!TIP]
> TinyStories alone is enough to train and learn from. FineWeb-Edu is very large, so skip it unless you want it.

**TinyStories** (about 2.2 GB):
```powershell
New-Item -ItemType Directory -Force data\tinystories | Out-Null
curl.exe -L -o data\tinystories\TinyStoriesV2-GPT4-train.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
curl.exe -L -o data\tinystories\TinyStoriesV2-GPT4-valid.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
```

**TinyShakespeare** (1 MB, only used by the small character-level experiment):
```powershell
New-Item -ItemType Directory -Force data\tinyshakespeare | Out-Null
curl.exe -L -o data\tinyshakespeare\input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

**FineWeb-Edu, 10BT sample** (roughly 25-30 GB). This needs the Hugging Face CLI (and Python):
```powershell
pip install -U huggingface_hub
hf download HuggingFaceFW/fineweb-edu --repo-type dataset --include "sample/10BT/*" --local-dir data\fineweb-edu

# keep the last shard aside as the validation set
New-Item -ItemType Directory -Force data\fineweb-edu\val | Out-Null
Move-Item data\fineweb-edu\sample\10BT\013_00000.parquet data\fineweb-edu\val\
```

## 3. Build, tokenize and train

```powershell
$env:CUDA_COMPUTE_CAP = "86"      # your GPU's value without the dot (RTX 3060 = 86)
cargo build --release --features cuda
```
The first CUDA build takes several minutes while candle compiles its GPU kernels.

Tokenizing converts the text into numbers once, so training can read it quickly:
```powershell
.\target\release\tokenize.exe data\tinystories\TinyStoriesV2-GPT4-train.txt data\tokenized\tinystories\train_000.bin
.\target\release\tokenize.exe data\tinystories\TinyStoriesV2-GPT4-valid.txt data\tokenized\tinystories\val_000.bin
```

Then train (about 2 hours on an RTX 3060 12GB):
```powershell
.\target\release\train.exe tinystories data\tokenized\tinystories
```

For FineWeb-Edu:
```powershell
foreach ($f in Get-ChildItem data\fineweb-edu\sample\10BT\*.parquet) {
  .\target\release\tokenize.exe $f.FullName "data\tokenized\fineweb-edu\train_$($f.BaseName).bin"
}
.\target\release\tokenize.exe data\fineweb-edu\val\013_00000.parquet data\tokenized\fineweb-edu\val_013.bin
```

## 4. Use your model

Training saves the weights to `data\tokenized\tinystories\ckpt_tinystories.safetensors`. Then see [How to use](../../README.md#how-to-use) in the README (use `.\target\release\aegisthus.exe` instead of `aegisthus`).

## Troubleshooting

| Problem | Fix |
|---|---|
| Training prints `device: Cpu` | Rebuild with `--features cuda` |
| `CUDA_ERROR_OUT_OF_MEMORY` | In `src\training\config.rs`, lower `batch_size` and raise `grad_accum` by the same factor |
| `Unsupported cuda toolkit version: 13.x` during the build | Run `$env:CUDARC_CUDA_VERSION = "13000"` before `cargo build` |
| `nvcc` or `cl.exe` not found | Use **Developer PowerShell for VS**, and check that CUDA's `bin` folder is on `PATH` |