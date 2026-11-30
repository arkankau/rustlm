#!/usr/bin/env bash
# downloads openai's pretrained gpt-2 from hugging face into models/<size>/
#   ./scripts/download_gpt2.sh              # gpt2, 124M params, ~550 MB
#   ./scripts/download_gpt2.sh gpt2-medium  # 355M, ~1.5 GB (also gpt2-large, gpt2-xl)
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:-gpt2}"
case "$name" in
  gpt2 | gpt2-medium | gpt2-large | gpt2-xl) ;;
  *) echo "unknown model '$name', expected gpt2, gpt2-medium, gpt2-large or gpt2-xl" >&2; exit 1 ;;
esac
out="models/$name"
mkdir -p "$out"
base="https://huggingface.co/openai-community/$name/resolve/main"
for file in config.json vocab.json merges.txt model.safetensors; do
  if [ -s "$out/$file" ]; then
    echo "$out/$file already exists"
    continue
  fi
  echo "downloading $file"
  curl -fL --progress-bar -o "$out/$file.part" "$base/$file"
  mv "$out/$file.part" "$out/$file"
done
echo "saved $out ($(du -sh "$out" | cut -f1))"
