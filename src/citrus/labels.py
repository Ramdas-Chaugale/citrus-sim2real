"""Reading and writing the label file that sits beside the rendered images.

One JSON line per image. A line is written as soon as its image is saved, so an
interrupted render keeps every label it finished and never has a label without
an image.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from citrus.spec import GRADES, Scene

LABEL_FILE = "labels.jsonl"


def image_name(scene: Scene) -> str:
    return f"{scene.index:06d}.png"


def append_label(out_dir: Path, scene: Scene) -> None:
    record = {"image": image_name(scene), **scene.to_dict()}
    with open(out_dir / LABEL_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def read_labels(out_dir: Path) -> list[dict]:
    path = out_dir / LABEL_FILE
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def done_indices(out_dir: Path) -> set[int]:
    """Indices whose label and image both exist, so a render can resume."""
    return {r["index"] for r in read_labels(out_dir) if (out_dir / r["image"]).exists()}


def check(out_dir: Path) -> dict:
    """Summary of a rendered folder, and any problems found in it."""
    records = read_labels(out_dir)
    problems = []
    seen = set()
    for r in records:
        if r["index"] in seen:
            problems.append(f"duplicate index {r['index']}")
        seen.add(r["index"])
        if not (out_dir / r["image"]).exists():
            problems.append(f"missing image {r['image']}")
        if r["grade"] not in GRADES:
            problems.append(f"unknown grade {r['grade']} on {r['image']}")
    return {
        "images": len(records),
        "by_grade": dict(Counter(r["grade"] for r in records)),
        "by_fruit": dict(Counter(r["fruit"] for r in records)),
        "problems": problems,
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(check(Path(sys.argv[1] if len(sys.argv) > 1 else "data/synth")), indent=2))
