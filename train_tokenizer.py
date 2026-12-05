"""Train a small ByteLevel BPE tokenizer from local .txt or .jsonl files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterator

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers


SPECIAL_TOKENS = ["[UNK]", "[PAD]", "[BOS]", "[EOS]"]


def input_files(path: Path) -> list[Path]:
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(
            file
            for file in path.rglob("*")
            if file.is_file() and file.suffix.lower() in {".txt", ".jsonl", ".csv"}
        )
    else:
        raise FileNotFoundError(f"input path does not exist: {path}")
    if not files:
        raise ValueError("input must contain at least one .txt, .jsonl, or .csv file")
    return files


def iter_text(files: list[Path], text_field: str) -> Iterator[str]:
    for path in files:
        with path.open(encoding="utf-8") as source:
            if path.suffix.lower() == ".csv":
                for row_number, record in enumerate(csv.DictReader(source), start=2):
                    text = record.get(text_field)
                    if not isinstance(text, str):
                        raise ValueError(
                            f"{path}:{row_number} field {text_field!r} must be text"
                        )
                    if text.strip():
                        yield text
                continue
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                if path.suffix.lower() == ".jsonl":
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError(f"{path}:{line_number} must be a JSON object")
                    text = record.get(text_field)
                    if not isinstance(text, str):
                        raise ValueError(
                            f"{path}:{line_number} field {text_field!r} must be text"
                        )
                else:
                    text = line.rstrip("\r\n")
                if text.strip():
                    yield text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--text-field", default="text")
    args = parser.parse_args()
    if args.vocab_size < 512:
        raise ValueError("vocab-size must be at least 512 for byte-level BPE")

    files = input_files(args.input)
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(
        iter_text(files, args.text_field),
        trainer=trainer,
    )
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")
    if bos_id is None or eos_id is None:
        raise RuntimeError("tokenizer training did not create BOS/EOS token IDs")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]",
        special_tokens=[("[BOS]", bos_id), ("[EOS]", eos_id)],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(args.output))
    print(f"Saved tokenizer with {tokenizer.get_vocab_size()} tokens to {args.output}")


if __name__ == "__main__":
    main()
