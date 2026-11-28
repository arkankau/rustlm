"""Generates crates/train/tests/fixtures/gpt_reference.safetensors.

Runs a tiny GPT in PyTorch and records the weights, a batch, the logits, the loss, the
gradient of every parameter, and the loss over a few AdamW steps (with gradient
clipping). The Rust test `crates/train/tests/pytorch_reference.rs` replays the same
computation and checks it matches.

    pip install torch safetensors
    python scripts/gen_reference.py
"""

import json
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference_gpt import forward, param_shapes  # noqa: E402

CFG = {"vocab_size": 29, "n_positions": 12, "n_embd": 24, "n_layer": 2, "n_head": 3, "layer_norm_epsilon": 1e-5}
BATCH, SEQ = 3, 10
OPT = {"lr": 1e-2, "beta1": 0.9, "beta2": 0.99, "eps": 1e-8, "weight_decay": 0.1, "grad_clip": 1.0, "steps": 5}

OUT = os.path.join(os.path.dirname(__file__), "..", "crates", "train", "tests", "fixtures", "gpt_reference.safetensors")


def main():
    torch.manual_seed(0)
    # Random everything, including biases and layer-norm gains, so every code path
    # (not just the "identity" init) is exercised.
    params = {}
    for name, shape in param_shapes(CFG).items():
        if name.endswith("ln_1.weight") or name.endswith("ln_2.weight") or name == "ln_f.weight":
            t = 1.0 + 0.1 * torch.randn(shape)
        else:
            t = 0.2 * torch.randn(shape)
        params[name] = t.requires_grad_()

    ids = torch.randint(0, CFG["vocab_size"], (BATCH, SEQ))
    targets = torch.randint(0, CFG["vocab_size"], (BATCH, SEQ))

    tensors = {name: p.detach().clone() for name, p in params.items()}
    logits = forward(params, CFG, ids)
    loss = torch.nn.functional.cross_entropy(logits.view(-1, CFG["vocab_size"]), targets.view(-1))
    loss.backward()
    tensors["ids"] = ids.float()
    tensors["targets"] = targets.float()
    tensors["logits"] = logits.detach()
    tensors["loss"] = loss.detach().reshape(1)
    for name, p in params.items():
        tensors[f"grad.{name}"] = p.grad.detach().clone()

    # A few optimizer steps on the same batch. Weight decay only on matrices.
    decay = [p for n, p in params.items() if p.dim() >= 2]
    no_decay = [p for n, p in params.items() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": OPT["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
        lr=OPT["lr"], betas=(OPT["beta1"], OPT["beta2"]), eps=OPT["eps"],
    )
    losses = []
    for _ in range(OPT["steps"]):
        opt.zero_grad()
        logits = forward(params, CFG, ids)
        loss = torch.nn.functional.cross_entropy(logits.view(-1, CFG["vocab_size"]), targets.view(-1))
        losses.append(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), OPT["grad_clip"])
        opt.step()
    tensors["adamw_losses"] = torch.tensor(losses)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    meta = {"config": json.dumps(CFG), "optimizer": json.dumps(OPT), "torch_version": torch.__version__}
    save_file({k: v.contiguous() for k, v in tensors.items()}, OUT, metadata=meta)
    print(f"wrote {os.path.normpath(OUT)}: loss {tensors['loss'].item():.6f}, adamw losses {[round(l, 5) for l in losses]}")


if __name__ == "__main__":
    main()
