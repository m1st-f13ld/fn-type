#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
dir=models/gigaam-mlx
mkdir -p "$dir"
digest=bd05e44e75ee645e60675b9b74d9aee02a484914f07bede9cdcbf79466277351
file=$dir/weights.safetensors
verify() { printf '%s  %s\n' "$digest" "$1" | shasum -a 256 -c -; }
if test -f "$file"; then
    verify "$file"
else
    temp=$(mktemp "$dir/.download.XXXXXXXX")
    trap 'rm -f "$temp"' EXIT
    curl -fL --retry 3 --connect-timeout 15 --max-time 1200 \
        'https://huggingface.co/aystream/GigaAM-v4-e2e-rnnt-mlx/resolve/d9bf6960e5987a19fc4d4b60544b61c509f4b6e4/weights.safetensors' -o "$temp"
    verify "$temp"
    mv "$temp" "$file"
fi
# Vocabulary in token ID order, extracted from tokenizer.model at the same revision.
printf '%s  %s\n' 73b3f2e0d0eca5d15cf153d5611108ac8f3552926c2c58df16679ec6829a2c3d assets/pieces.txt | shasum -a 256 -c -
