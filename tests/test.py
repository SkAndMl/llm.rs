import pytest
import torch
from llm_rs import LLM
from transformers import AutoModelForCausalLM


@pytest.fixture(scope="session")
def hf_model():
    return AutoModelForCausalLM.from_pretrained("openai-community/gpt2").eval()


@pytest.fixture(scope="session")
def rs_model():
    return LLM("model.safetensors", "small")


def test_hf_parity(hf_model, rs_model):
    ids = [15496, 11, 616, 1438]

    with torch.inference_mode():
        hf_logits: torch.Tensor = hf_model(torch.tensor([ids])).logits[0, -1, :]

    rs_logits = torch.tensor(rs_model.forward(ids))

    torch.testing.assert_close(rs_logits, hf_logits, rtol=1e-4, atol=1e-4)
    assert rs_logits.argmax(dim=-1).item() == hf_logits.argmax(dim=-1).item()


def test_kv_cache(rs_model):
    ids = [15496, 11, 616, 1438]

    rs_model.reset_cache()
    full_logits = torch.tensor(rs_model.forward(ids))

    rs_model.reset_cache()
    for token in ids:
        cached_logits = torch.tensor(rs_model.forward([token]))

    torch.testing.assert_close(full_logits, cached_logits, rtol=1e-4, atol=1e-4)
    assert full_logits.argmax(dim=-1).item() == cached_logits.argmax(dim=-1).item()
