#!/usr/bin/env bash
# Downloads the Tiny Shakespeare corpus (~1.1 MB, 40k lines of Shakespeare's plays)
# used to train the character-level model.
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
