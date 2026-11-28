#!/usr/bin/env bash
# downloads tiny shakespeare (~1.1 MB) into data/
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
out=data/tinyshakespeare.txt
if [ -s "$out" ]; then
  echo "$out already exists"
  exit 0
fi
curl -fsSL -o "$out" https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
echo "saved $out ($(wc -c < "$out") bytes)"
