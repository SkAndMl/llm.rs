# llm.rs

A CPU inference engine for GPT-2 Small and Large. The model, safetensors reader, attention, KV cache and linear layers are written in Rust. A PyO3 binding exposes the same forward pass to Python.

## Quick start

Use stable Rust with edition 2024 support. From the repository root, download the FP32 [GPT-2 Large weights](https://huggingface.co/openai-community/gpt2-large) and run the demo.

```sh
curl -fL https://huggingface.co/openai-community/gpt2-large/resolve/32b71b12589c2f8d625668d2335a01cac3249519/model.safetensors -o model-large.safetensors
cargo run --release --locked
```

The demo continues “Hello, my name is” for up to 30 tokens and prints prefill and decode timings. The checkpoint is about 3.25 GB. Loading it needs additional memory for temporary buffers and the cache.

## Rust API

[The demo](src/main.rs) uses `tiktoken-rs` for GPT-2 tokenization. Call `generate` for greedy decoding or `forward` for the final position’s logits.

```rust
use llm::{kvcache::KVCache, model::{Config, Gpt2}};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = Config::gpt2_large();
    let mut cache = KVCache::new(cfg.n_layer, cfg.n_ctx, cfg.d);
    let model = Gpt2::load("model-large.safetensors", cfg)?;
    let bpe = tiktoken_rs::r50k_base()?;
    let mut ids = bpe.encode_with_special_tokens("Hello, my name is");
    let continuation = model.generate(&mut ids, 30, &mut cache);
    println!("{}", bpe.decode(&continuation)?);
    Ok(())
}
```

`generate` appends to `ids` and returns just the new tokens. Use a fresh or reset cache for each independent prompt.

## Python API

Build the extension from the repository root. These are the versions used for the comparison below with Python 3.13.6.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install maturin==1.16.0 torch==2.16.0 transformers==5.27.1 pytest
maturin develop --release --locked --manifest-path bindings/python/Cargo.toml
```

```python
from llm_rs import LLM

model = LLM("model-large.safetensors", "large")
logits = model.forward([15496, 11, 616, 1438, 318])  # Hello, my name is
next_id = max(range(len(logits)), key=logits.__getitem__)
logits = model.forward([next_id])  # only the new token
model.reset_cache()
```

Each call returns 50,257 logits for the last input position. Pass at least one token and keep the total cached length at or below 1,024. For GPT-2 Small, use `Config::gpt2_small()` or `LLM("model.safetensors", "small")` with the matching weights.

## How inference works

1. The [loader](src/safetensors.rs) reads FP32 weights. [Model setup](src/model.rs) transposes GPT-2’s Conv1D matrices into rows of output weights.
2. Token and position embeddings feed pre-normalized transformer blocks. Each block applies causal self-attention and a GELU MLP with residual connections.
3. During prefill, each layer writes the prompt’s keys and values to a [preallocated cache](src/kvcache.rs). On subsequent calls, [attention](src/nn/attention.rs) appends new entries and reads the previous ones. Resetting the cache sets its length to zero.
4. The final layer norm feeds a vocabulary projection that reuses the token embeddings. Only the last position is projected.

| Model | Layers | Heads | Width | Context |
| --- | ---: | ---: | ---: | ---: |
| Small | 12 | 12 | 768 | 1,024 |
| Large | 36 | 20 | 1,280 | 1,024 |

## Correctness

```sh
cargo test --locked
python -m pytest -q -s tests/test_large.py

# Optional Small parity and cache tests
curl -fL https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors -o model.safetensors
python -m pytest -q tests/test.py
```

The Python tests also load Hugging Face reference models, which may download a second copy of the weights. [The Large test](tests/test_large.py) compares all 50,257 logits after a 128-token prompt and at three subsequent cached steps. Each step checks the greedy token and uses `torch.testing.assert_close` with `rtol=1e-4` and `atol=1e-4`. The Small cache test compares a full forward pass with token-by-token input.

On Apple M2, the largest absolute logit difference across the four Large comparisons was 0.0000229. All four greedy predictions matched.

## GPT-2 Large benchmarks

![GPT-2 Large on Apple M2. Rust had higher cached decode throughput at all five lengths. Hugging Face had lower prefill latency from 16 tokens onward.](docs/gpt2-large.svg)

| Prompt tokens | Rust prefill (ms) | HF prefill (ms) | Rust decode (tok/s) | HF decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 194 | 244 | 11.55 | 7.50 |
| 16 | 344 | 252 | 11.78 | 7.51 |
| 32 | 649 | 270 | 12.00 | 7.82 |
| 64 | 1299 | 470 | 11.53 | 6.24 |
| 128 | 2590 | 641 | 11.16 | 6.45 |

Rust decoded **1.53–1.85×** as many tokens per second in these runs. At 128 tokens, Hugging Face finished prefill in **641 ms** versus **2,590 ms** for Rust. Results varied, particularly at 64 tokens, where Hugging Face prefill ranged from 352 to 578 ms. See the individual [Rust](docs/rust.csv) and [Hugging Face](docs/hf.csv) samples.

### Reproduce the comparison

After building the Python extension, run the two engines sequentially.

```sh
python benchmark.py rust --runs 3
python benchmark.py hf --runs 3
```

- **Machine** — Apple M2, 8 CPU cores, 16 GB unified memory, macOS 26.5.2.
- **Rust** — [main at 6c5525e](https://github.com/SkAndMl/llm.rs/commit/6c5525ec98d856a1efd387676b29761f0109ec5d), rustc 1.100.1, Maturin release build, `-C target-cpu=native`, single-threaded. The [benchmark script](benchmark.py) in this repository supplies the prompts and repeated measurements.
- **Hugging Face** — Transformers 5.27.1, PyTorch 2.16.0 in inference mode, `logits_to_keep=1`, `torch.set_num_threads(1)`. This PyTorch build links Apple Accelerate. The intra-op setting does **not** guarantee single-core BLAS execution.
- **Protocol** — GPT-2 Large, FP32 CPU, batch size 1, one untimed prefill per prompt length, then three independent runs with empty caches. Each run times prefill and 29 cached single-token forward calls. Throughput is 29 divided by total decode time. The table reports the median of each metric separately.
- **Timing boundary** — Python calls include binding overhead and Rust’s conversion of logits to a Python list. Model loading, tokenization and greedy token selection are excluded. Rust ran first, then Hugging Face.

## Optimization history

Earlier development measurements for **128-token prefill**, separate from the three-run comparison above.

| Implementation | Time |
| --- | ---: |
| Original | 9.24 s |
| [2×2 NEON](https://github.com/SkAndMl/llm.rs/commit/f8e425f) | 6.93 s |
| [4×4 NEON](https://github.com/SkAndMl/llm.rs/commit/2bce80d) | 3.28 s |
| [Reordered loops](https://github.com/SkAndMl/llm.rs/commit/7fc5cf1) | 2.52 s |

That’s a **3.67× speedup** over the original implementation. The [matrix multiply](src/matmul.rs) visits output columns first so multiple groups of prompt tokens reuse the same weight rows. Packing experiments didn’t improve the measured result and were left out.

On AArch64 with NEON, complete 4×4 tiles use the handwritten kernel when the inner dimension is divisible by four. Other shapes and targets use portable dot products. Single-token decode takes the dot-product path.

## Limits and next steps

The engine handles one sequence at a time and supports the two GPT-2 configurations above. It uses FP32 throughout and has no GPU backend or quantization. The Rust demo uses greedy decoding. Sampling and batched requests are possible future extensions.

[MIT license](LICENSE)
