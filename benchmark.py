from time import perf_counter

import torch
from llm_rs import LLM
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(1)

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
tokenizer = AutoTokenizer.from_pretrained(model_id)


def benchmark_rust():

    model = LLM("model-large.safetensors", "large")
    stats = {}

    for prompt in prompts:
        generated = []

        ids: list[int] = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
        prompt_len = len(ids)
        stats[prompt_len] = {}

        # warmup
        model.forward(ids)
        model.reset_cache()

        start = perf_counter()
        logits = model.forward(ids)
        elapsed = perf_counter() - start
        stats[prompt_len]["prefill_time"] = elapsed

        generated.append(torch.tensor(logits).argmax(dim=-1).item())

        decode_times = []

        for _ in range(29):
            start = perf_counter()
            logits = model.forward(generated[-1:])
            elapsed = perf_counter() - start

            decode_times.append(elapsed)

            generated.append(torch.tensor(logits).argmax(dim=-1).item())

        stats[prompt_len]["decode_times"] = decode_times[:]
        stats[prompt_len]["tok_per_s"] = len(decode_times) / sum(decode_times)
        stats[prompt_len]["generated"] = tokenizer.decode(generated)

    return stats


def benchmark_hf():

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
    ).eval()
    stats = {}

    for prompt in prompts:
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        prompt_len = ids.shape[-1]
        stats[prompt_len] = {}

        generated = []

        with torch.inference_mode():
            # warmup
            model(ids, use_cache=True, logits_to_keep=1)

            start = perf_counter()

            out = model(
                ids,
                use_cache=True,
                logits_to_keep=1,
            )

            stats[prompt_len]["prefill_time"] = perf_counter() - start

            cache = out.past_key_values
            token = out.logits.argmax(dim=-1)
            generated.append(token.item())

            decode_times = []

            for _ in range(29):
                start = perf_counter()

                out = model(
                    token,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )

                elapsed = perf_counter() - start
                decode_times.append(elapsed)

                cache = out.past_key_values
                token = out.logits.argmax(dim=-1)
                generated.append(token.item())

            stats[prompt_len]["decode_times"] = decode_times[:]
            stats[prompt_len]["tok_per_s"] = len(decode_times) / sum(decode_times)
            stats[prompt_len]["generated"] = tokenizer.decode(generated)

    return stats


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "rust":
        stats = benchmark_rust()
    elif sys.argv[1] == "hf":
        stats = benchmark_hf()
    else:
        raise ValueError()

    for prompt_len in stats:
        prefill_time = stats[prompt_len]["prefill_time"]
        tok_per_s = stats[prompt_len]["tok_per_s"]
        print(
            f"Prompt len: {prompt_len}, prefill_time: {prefill_time * 1000:.4f}ms, tok/s: {tok_per_s:.2f}"
        )
