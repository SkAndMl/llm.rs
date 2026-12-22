import torch
from llm_rs import LLM
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark import model_id, p128, revision


@torch.inference_mode()
def test_large_prefill_and_cached_decode():
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    ids = tokenizer.encode(p128)
    assert len(ids) == 128

    # Load Rust first so its temporary weight buffers are freed before loading HF.
    rust = LLM("model-large.safetensors", "large")
    hf = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.float32
    ).eval()
    cache = None
    for step in range(4):
        out = hf(
            torch.tensor([ids]), cache=cache, use_cache=True, logits_to_keep=1
        )
        cache = out.cache
        expected = out.logits[0, -1]
        actual = torch.tensor(rust.forward(ids))
        max_error = (actual - expected).abs().max().item()
        print(f"step {step}: max absolute error {max_error:.6g}")
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        assert actual.argmax().item() == expected.argmax().item()
        ids = [expected.argmax().item()]
