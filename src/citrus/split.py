"""Train, validation and test split for the rendered images.

The split is stratified by grade and fruit, so each part has the same mix of
lemons, oranges and grades. It depends only on the image indices and a seed, so
the same folder always gives the same split, and adding more renders later does
not move an image that was already in the test set into training.
"""

from __future__ import annotations

import hashlib

PARTS = ("train", "val", "test")


def _bucket(index: int, seed: int) -> float:
    """A stable number in [0, 1) for each image index."""
    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign(
    records: list[dict], val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 0
) -> dict[int, str]:
    """Map each image index to 'train', 'val' or 'test'.

    Inside each (grade, fruit) group the images are ordered by their hash, and
    the first test_frac go to test and the next val_frac to validation. That
    keeps the groups balanced across the parts.
    """
    if not 0 <= val_frac < 1 or not 0 <= test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be in [0, 1) and sum to less than 1")
    groups: dict[tuple[str, str], list[int]] = {}
    for r in records:
        groups.setdefault((r["grade"], r["fruit"]), []).append(r["index"])
    out: dict[int, str] = {}
    for indices in groups.values():
        ordered = sorted(indices, key=lambda i: _bucket(i, seed))
        n = len(ordered)
        n_test = round(n * test_frac)
        n_val = round(n * val_frac)
        for k, i in enumerate(ordered):
            out[i] = "test" if k < n_test else "val" if k < n_test + n_val else "train"
    return out


def split(records: list[dict], **kwargs) -> dict[str, list[dict]]:
    """Group the label records into the three parts."""
    where = assign(records, **kwargs)
    parts: dict[str, list[dict]] = {p: [] for p in PARTS}
    for r in records:
        parts[where[r["index"]]].append(r)
    return parts
