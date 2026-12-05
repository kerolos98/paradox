"""Encode local text data into a resumable uint16/uint32 token stream."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from train_tokenizer import input_files, iter_text


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-field", default="text")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size > 2**32:
        raise ValueError("tokenizer vocabulary is too large for uint32 storage")
    dtype = np.dtype(np.uint16 if vocab_size <= 2**16 else np.uint32)
    files = input_files(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_data = args.output.with_name(args.output.name + ".tmp")
    token_digest = hashlib.sha256()
    token_count = 0
    try:
        with temporary_data.open("wb") as target:
            for text in iter_text(files, args.text_field):
                ids = tokenizer.encode(text).ids
                encoded = np.asarray(ids, dtype=dtype)
                payload = encoded.tobytes()
                target.write(payload)
                token_digest.update(payload)
                token_count += encoded.size
        if token_count < 2:
            raise ValueError("input data must produce at least two tokens")
        os.replace(temporary_data, args.output)
    finally:
        if temporary_data.exists():
            temporary_data.unlink()

    manifest = {
        "format": "raw-token-stream",
        "dtype": dtype.name,
        "num_tokens": int(token_count),
        "vocab_size": int(vocab_size),
        "tokens_sha256": token_digest.hexdigest(),
        "tokenizer_sha256": sha256_file(args.tokenizer),
    }
    manifest_path = args.output.with_name(args.output.name + ".json")
    temporary_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
    try:
        temporary_manifest.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary_manifest, manifest_path)
    finally:
        if temporary_manifest.exists():
            temporary_manifest.unlink()
    print(f"Saved {token_count:,} tokens to {args.output}")


if __name__ == "__main__":
    main()
