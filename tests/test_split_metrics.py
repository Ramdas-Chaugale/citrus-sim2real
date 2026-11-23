from collections import Counter

import pytest

from citrus.metrics import confusion, report, wilson
from citrus.spec import sample_scenes
from citrus.split import assign, split


def _records(n=600, seed=1):
    return [s.to_dict() for s in sample_scenes(n, seed)]


def test_split_covers_every_image_once():
    recs = _records()
    parts = split(recs)
    seen = [r["index"] for rs in parts.values() for r in rs]
    assert sorted(seen) == [r["index"] for r in recs]


def test_split_sizes_and_balance():
    parts = split(_records(), val_frac=0.15, test_frac=0.15)
    assert abs(len(parts["test"]) - 90) <= 4
    assert abs(len(parts["val"]) - 90) <= 4
    grades = Counter(r["grade"] for r in parts["test"])
    assert max(grades.values()) - min(grades.values()) <= 3


def test_split_is_repeatable_and_seeded():
    recs = _records()
    assert assign(recs, seed=3) == assign(recs, seed=3)
    assert assign(recs, seed=3) != assign(recs, seed=4)


def test_more_renders_do_not_move_test_images_into_training():
    small, large = assign(_records(300)), assign(_records(900))
    moved = [i for i, part in small.items() if part == "test" and large[i] == "train"]
    # Group sizes change, so a few borderline images can move, but not many.
    assert len(moved) <= 5


def test_split_rejects_bad_fractions():
    with pytest.raises(ValueError):
        assign(_records(30), val_frac=0.6, test_frac=0.5)


def test_wilson_interval():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.404, abs=0.002)
    assert hi == pytest.approx(0.596, abs=0.002)
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(10, 10)[1] == 1.0


def test_confusion_and_report():
    truth = ["class_1", "class_1", "class_2", "reject", "reject", "reject"]
    pred = ["class_1", "reject", "class_2", "reject", "class_2", "reject"]
    assert confusion(truth, pred) == [[1, 0, 1], [0, 1, 0], [0, 1, 2]]
    r = report(truth, pred)
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["rejects_passed"]["count"] == 1 and r["rejects_passed"]["of"] == 3
    assert r["good_fruit_rejected"]["count"] == 1 and r["good_fruit_rejected"]["of"] == 3
    assert r["per_class"]["reject"]["recall"] == pytest.approx(2 / 3)
