<div align="center">

<img src=".github/assets/logo.png" width="180" height="180" alt="Logo"/>

# Aegisthus Experimental

</div>


## Information

**Aegisthus** (experimental due to being in early development) is an Artificial Intelligence (AI) model. This project is a foundation for teaching the fundamental concepts of Machine Learning (ML). This repo is not meant to be used in any production environment; it serves merely as a learning tool.


## How it works

Aegisthus is a small GPT-style language model. It learns by guessing the next piece of text, checking how wrong it was, and adjusting itself a tiny bit, over and over. Once trained, it writes new text by repeatedly guessing the next token. Here is the idea in simplified code:

```rust
// Training: repeat this thousands of times
let (x, y) = data.get_batch(..);                    // y is x shifted by one token
let (_, loss) = model.forward(&x, Some(&y), true)?; // guess the next tokens, measure the error
let grads = loss.backward()?;                       // backpropagation: how much is each weight to blame?
opt.step(&grads)?;                                  // gradient descent: nudge weights to shrink the error

// Generating: predict, sample, append, repeat
for _ in 0..n {
    let logits = model.forward(&context)?;          // a score for every possible next token
    let next = sample(softmax(logits.last()));      // pick one, weighted by probability
    context.push(next);
}
```

The real code in `src/training/train.rs` adds a few things on top (a learning-rate schedule, gradient accumulation and gradient clipping), but the loop is the same.


## How to train and use

This model is not pre-trained; you will need to train it yourself. It is written in Rust on top of [candle](https://github.com/huggingface/candle). Please consult the [guide](docs/README.md) for more information on how to train and use the model.

The model sits at around **~30M-125M** parameters post-training (30M for the TinyStories dataset, 125M for FineWeb-Edu).


## License

This project is licensed under the **MIT** License (see the [License](LICENSE) for further details).