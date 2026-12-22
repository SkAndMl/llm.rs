import argparse
from statistics import median
from time import perf_counter

import torch
from llm_rs import LLM
from transformers import AutoModelForCausalLM, AutoTokenizer

p5 = "Hello, my name is"

p16 = p5 + " John and I live in a small town near the sea"

p32 = p16 + ". I like to walk along the beach every day and watch the sun go down"

p64 = (
    p32
    + ". In the early hours of the day, the streets are still quiet and the air is cool. I often take a book with me and sit by the water"
)

p128 = (
    p64
    + ". On some days I meet a friend and we talk about our plans for the week. We share stories about work, family and the things we hope to do in the future. When it is time to go home, I stop by a small shop to buy bread and milk. I am glad to live a quiet life"
)

prompts = [p5, p16, p32, p64, p128]

model_id = "openai-community/gpt2-large"
revision = "32b71b12589c2f8d625668d2335a01cac3249519"
DECODE_STEPS = 29


def rust_forward():
    model = LLM("model-large.safetensors", "large")

    def forward(ids, cache):
        if cache is None:
            model.reset_cache()
        logits = model.forward(ids)
        # The binding keeps the cache on the model.
        return logits, model

    return forward


def hf_forward():
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.float32
    ).eval()

    def forward(ids, cache):
        out = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits, out.past_key_values

    return forward


def measure(forward, ids):
    start = perf_counter()
    logits, cache = forward(ids, None)
    prefill_ms = (perf_counter() - start) * 1000

    decode_s = 0.0
    for _ in range(DECODE_STEPS):
        if isinstance(logits, list):
            token = [torch.tensor(logits).argmax().item()]
        else:
            token = logits.argmax(dim=-1)
        start = perf_counter()
        logits, cache = forward(token, cache)
        decode_s += perf_counter() - start
    return prefill_ms, DECODE_STEPS / decode_s


@torch.inference_mode()
def benchmark(engine, runs):
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    forward = rust_forward() if engine == "rust" else hf_forward()
    print("engine,tokens,run,prefill_ms,decode_tok_s", flush=True)
    for prompt in prompts:
        ids = tokenizer.encode(prompt)
        inputs = ids if engine == "rust" else torch.tensor([ids])
        forward(inputs, None)  # warmup with an empty cache
        samples = []
        for i in range(1, runs + 1):
            ms, rate = measure(forward, inputs)
            samples.append((ms, rate))
            print(f"{engine},{len(ids)},{i},{ms:.4f},{rate:.4f}", flush=True)
        times, rates = zip(*samples)
        print(f"{engine},{len(ids)},median,{median(times):.4f},{median(rates):.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["rust", "hf"])
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    benchmark(args.engine, args.runs)
