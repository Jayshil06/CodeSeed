"""Generate the local instruction set without fetching repository histories."""

import json
from pathlib import Path

from corpus import build

if __name__ == "__main__":
    dst = Path(__file__).resolve().parents[1] / "data" / "legacy.jsonl"
    dst.parent.mkdir(exist_ok=True)
    train, _ = build()
    with dst.open("x", encoding="utf8") as stream:
        for record in train:
            stream.write(json.dumps(record._asdict()) + "\n")
    print(f"Generated {len(train)} instruction records.")
