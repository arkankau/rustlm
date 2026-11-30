"""writes the fixtures crates/infer/tests/gpt2_reference.rs checks against

    ./scripts/download_gpt2.sh
    pip install torch transformers tiktoken safetensors
    python scripts/gen_gpt2_reference.py

* gpt2_tokens.json: token ids from openai's tiktoken for strings that stress the
  pre-tokenizer (checked against hugging face's tokenizer too)
* gpt2_prompts.json + gpt2_logits.safetensors: hugging face GPT2LMHeadModel's logits at the
  last position of a few prompts, and its greedy continuation
"""

import json
import os

import tiktoken
import torch
from safetensors.torch import save_file
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODEL = os.path.join(ROOT, "models", "gpt2")
OUT = os.path.join(ROOT, "crates", "infer", "tests", "fixtures")

TEXTS = [
    "Hello world",
    "Hello, world!",
    "  leading spaces",
    "trailing spaces   ",
    "a\n\nb",
    "line one\nline two\n\n\nline five\n",
    "\tTabbed\tline",
    "don't won't I'm you're we've they'll she'd",
    "DON'T SHOUT",
    "x = 42; y = 3.14159",
    "1234567890 and 12,345.67",
    "email@example.com https://example.com/path?q=1&r=2",
    "naïve café résumé",
    "Ünïcödé façade",
    "日本語のテキスト",
    "Привет мир",
    "مرحبا بالعالم",
    "emoji 👋🏽 and 🎉🎉",
    "<|endoftext|>Start of a new document",
    "ROMEO:\nBut soft, what light through yonder window breaks?\nIt is the east, and Juliet is the sun.",
    "    def f(x):\n        return x  # indented code\n",
    "mixed\r\nline endings\r\n",
    "''' triple quotes \"\"\" and `backticks`",
    "spaces before punctuation ! ? .",
    "Roman Ⅻ, half ½, squared ²",
    "हिन्दी",
]

PROMPTS = [
    "The meaning of life is",
    "Alan Turing was",
    "ROMEO:\nBut soft, what light",
]
GREEDY_TOKENS = 20


def main():
    os.makedirs(OUT, exist_ok=True)

    enc = tiktoken.get_encoding("gpt2")
    hf_tok = GPT2TokenizerFast.from_pretrained(MODEL)
    cases = []
    for text in TEXTS:
        ids = enc.encode(text, allowed_special={"<|endoftext|>"})
        hf_ids = hf_tok(text)["input_ids"]
        if hf_ids != ids:
            print(f"note: tiktoken and hugging face disagree on {text!r}")
        cases.append({"text": text, "ids": ids})
    with open(os.path.join(OUT, "gpt2_tokens.json"), "w") as f:
        json.dump(cases, f, ensure_ascii=False, indent=1)

    model = GPT2LMHeadModel.from_pretrained(MODEL, torch_dtype=torch.float32)
    model.eval()
    prompts, logits = [], {}
    for i, text in enumerate(PROMPTS):
        ids = enc.encode(text)
        x = torch.tensor([ids])
        with torch.no_grad():
            logits[f"prompt{i}"] = model(x).logits[0, -1].contiguous()
            out = model.generate(
                x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=GREEDY_TOKENS,
                do_sample=False,
                pad_token_id=enc.eot_token,
            )
        prompts.append({"text": text, "ids": ids, "greedy": out[0, len(ids):].tolist()})
        print(f"{text!r} -> {enc.decode(out[0, len(ids):].tolist())!r}")
    with open(os.path.join(OUT, "gpt2_prompts.json"), "w") as f:
        json.dump(prompts, f, ensure_ascii=False, indent=1)
    save_file(logits, os.path.join(OUT, "gpt2_logits.safetensors"))
    print(f"wrote {len(cases)} tokenizer cases and {len(prompts)} prompts to {OUT}")


if __name__ == "__main__":
    main()
