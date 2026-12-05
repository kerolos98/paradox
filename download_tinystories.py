"""Stream a reproducible-sized TinyStories text subset to a local file."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-stories", type=int, default=50_000)
    parser.add_argument("--split", default="train")
    args = parser.parse_args()
    if args.max_stories <= 0:
        raise ValueError("max-stories must be positive")

    stories = load_dataset(
        "roneneldan/TinyStories",
        split=args.split,
        streaming=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.output.with_name(args.output.name + ".tmp")
    story_count = 0
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
            for record in stories:
                text = record.get("text")
                if not isinstance(text, str):
                    raise ValueError("TinyStories record is missing its text field")
                text = " ".join(text.split())
                if text:
                    output.write(text + "\n")
                    story_count += 1
                if story_count >= args.max_stories:
                    break
        if story_count == 0:
            raise ValueError("TinyStories yielded no nonempty text records")
        os.replace(temporary_path, args.output)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    print(f"Saved {story_count:,} stories to {args.output}")


if __name__ == "__main__":
    main()
