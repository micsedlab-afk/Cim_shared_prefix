#!/bin/bash
set -eu
mkdir -p data
cd data
rev=060db6499f32faf8b98477b0a26969ef7d8b9987
for f in config.json tokenizer.json model.safetensors; do
  if ! test -s "$f"; then
    curl -fLSs --retry 3 "https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/$rev/$f" -o "$f.tmp"
    mv "$f.tmp" "$f"
  fi
done
sha256sum --check <<'HASH'
88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342  model.safetensors
c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539  tokenizer.json
479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b  config.json
HASH
for book in 1342 2701; do
  if ! test -s "$book.txt"; then
    curl -fLSs --retry 3 "https://www.gutenberg.org/cache/epub/$book/pg$book.txt" -o "$book.txt"
  fi
done
sha256sum --check <<'HASH'
db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883  1342.txt
b5e88b71a1cda068e9ab1d94344c9d932338ba6da1a66def97a1aecd9cfcc87d  2701.txt
HASH
