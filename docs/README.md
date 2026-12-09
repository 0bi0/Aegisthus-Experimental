## How to train

[← Back to the README](../README.md)

This model is not pre-trained; you will need to train it yourself. It is written in Rust on top of [candle](https://github.com/huggingface/candle). Pick the guide for your operating system:

| OS | Guide |
|---|---|
| Linux | [TRAINING_LINUX.md](docs/train-per-os/TRAINING_LINUX.md) |
| Windows | [TRAINING_WINDOWS.md](docs/train-per-os/TRAINING_WINDOWS.md) |
| macOS | [TRAINING_MACOS.md](docs/train-per-os/TRAINING_MACOS.md) (CPU only: no CUDA on macOS) |

> [!TIP]
> It is recommended to use an **NVIDIA GPU** for training, as CUDA is only supported on NVIDIA cards. On AMD, Intel, or Apple hardware, the code will fall back to CPU, which is fine for checking that everything runs but far too slow for real training. Leave off `--features cuda` when building if you are using non-NVIDIA hardware.


## How to use

Once the model is trained, give it the beginning of a story and it will continue it.


### Install the command

From the project root, install `aegisthus` once so you can run it from any folder:

```sh
cargo install --path . --bin aegisthus --features cuda
```

This builds the project and copies the program to `~/.cargo/bin` (`%USERPROFILE%\.cargo\bin` on Windows), which Rust's installer already added to your `PATH`. Leave off `--features cuda` if you are not using an NVIDIA GPU.

> [!NOTE]
> After changing the code, run the same command again with `--force` to replace the installed version.

If you would rather not install it, you can run it straight from the build folder (`./target/release/aegisthus`, or `.\target\release\aegisthus.exe` on Windows) or through Cargo:

```sh
cargo run --release --features cuda -- --length 100 --prompt "The small girl called Anna was born in"
```

### Options

| Option | Meaning | Default |
|---|---|---|
| `-p`, `--prompt` | The beginning of the story (empty = a fresh story) | empty |
| `-l`, `--length` | Minimum number of words to write | 100 |
| `-t`, `--temperature` | Lower = safer and more repetitive, higher = more surprising (0 = always the likeliest word) | 0.8 |
| `--top-k` | Only choose from the K likeliest tokens at each step (0 = off) | 50 |
| `--seed` | Fix the random seed to get the same story again | random |
| `-c`, `--checkpoint` | Path to the trained weights | `data/tokenized/tinystories/ckpt_tinystories.safetensors` |
| `--preset` | Model size (must match how it was trained) | `tinystories` |

Run `aegisthus --help` to see them all.


### Examples

```sh
# Start a brand new story (no prompt)
aegisthus --length 150

# A longer story
aegisthus --length 300 --prompt "One rainy morning, a little fox found a red umbrella"

# Safer and more predictable
aegisthus --temperature 0.5 --prompt "Tom and his dog went to the park"

# More surprising (and more likely to go off the rails)
aegisthus --temperature 1.2 --prompt "Once upon a time"

# The same story every time
aegisthus --seed 42 --prompt "Once upon a time"
```

If you do not pass `--seed`, the seed used is printed after the story so you can reproduce a story you liked.

### Troubleshooting

| Problem | Fix |
|---|---|
| `aegisthus: command not found` | Run the install command above, or use `./target/release/aegisthus`. Check that `~/.cargo/bin` is on your `PATH` |
| `checkpoint not found` | Train the model first, or pass `--checkpoint` with the full path to your `.safetensors` file |
| `could not load ... same --preset?` | The weights were trained with a different model size. Pass the `--preset` you trained with |
| `device: Cpu` is printed | It was built without CUDA. Reinstall with `--features cuda` (it still works, but slowly) |
| The story repeats itself or is gibberish | Try a lower `--temperature` |