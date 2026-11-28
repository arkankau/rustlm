"""Loads a checkpoint written by the Rust trainer into Hugging Face's `GPT2LMHeadModel`.

Checks that HF computes the same logits as our reference implementation (which the
Rust test suite verifies against the Rust model), then samples text with HF. This
shows the trained model is a genuine GPT-2-format checkpoint: the same files an
inference program would load for the real GPT-2.

    pip install torch safetensors transformers
    python scripts/check_hf_compat.py checkpoints/shakespeare
"""

import json
import os
import sys

import torch
from safetensors.torch import load_file
from transformers import GPT2LMHeadModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference_gpt import forward  # noqa: E402


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/shakespeare"
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(ckpt, "tokenizer.json")) as f:
        vocab = json.load(f)["vocab"]
    stoi = {c: i for i, c in enumerate(vocab)}

    model = GPT2LMHeadModel.from_pretrained(ckpt)
    model.eval()
    weights = load_file(os.path.join(ckpt, "model.safetensors"))

    prompt = "ROMEO:\nBut soft, what light"
    ids = torch.tensor([[stoi[c] for c in prompt]])
    with torch.no_grad():
        hf_logits = model(ids).logits
        ref_logits = forward(weights, cfg, ids)
    diff = (hf_logits - ref_logits).abs().max().item()
    print(f"HF GPT2LMHeadModel vs reference logits: max abs diff {diff:.2e}")
    assert diff < 1e-4, "HF and reference disagree"

    # HF's generate() doesn't slide the context window, so stay within n_positions.
    max_new = cfg["n_positions"] - ids.shape[1]
    torch.manual_seed(0)
    out = model.generate(ids, max_new_tokens=max_new, do_sample=True, temperature=0.8, top_k=40, pad_token_id=0)
    print("--- sampled by Hugging Face transformers from the Rust-trained weights ---")
    print("".join(vocab[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
