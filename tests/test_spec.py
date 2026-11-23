import math
from collections import Counter

import pytest

from citrus.spec import (
    AREA_REJECT_FRACTION,
    BRUISE_REJECT_DEG,
    GRADES,
    VISIBLE_CONE_DEG,
    Defect,
    grade_of,
    sample_scene,
    sample_scenes,
)


def test_same_seed_same_scene():
    assert sample_scene(7, 1) == sample_scene(7, 1)
    assert sample_scene(7, 1) != sample_scene(7, 2)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_label_matches_the_defects_drawn(seed):
    for s in sample_scenes(300, seed):
        assert s.grade == grade_of(s.defects), s.index


def test_grades_are_balanced():
    counts = Counter(s.grade for s in sample_scenes(300, 1))
    assert counts == {g: 100 for g in GRADES}


def test_class_1_has_no_marks_and_others_do():
    for s in sample_scenes(90, 4):
        assert (len(s.defects) == 0) == (s.grade == "class_1")


def test_every_mark_is_on_the_camera_side():
    for s in sample_scenes(300, 5):
        for d in s.defects:
            assert 0.0 <= d.polar_deg <= VISIBLE_CONE_DEG + 1e-6


def test_both_fruits_appear():
    assert {s.fruit for s in sample_scenes(60, 1)} == {"orange", "lemon"}


def test_grading_rules():
    small = Defect("blemish", 10, 0, 5)
    assert grade_of([]) == "class_1"
    assert grade_of([small]) == "class_2"
    assert grade_of([Defect("mould", 10, 0, 5)]) == "reject"
    assert grade_of([Defect("bruise", 10, 0, BRUISE_REJECT_DEG)]) == "reject"
    assert grade_of([Defect("bruise", 10, 0, BRUISE_REJECT_DEG - 0.1)]) == "class_2"
    many = [Defect("blemish", 10, a, 10) for a in range(0, 360, 36)]
    assert sum(d.area_fraction() for d in many) > AREA_REJECT_FRACTION
    assert grade_of(many) == "reject"


def test_area_fraction_of_a_hemisphere_is_half():
    assert math.isclose(Defect("blemish", 0, 0, 90).area_fraction(), 0.5)


def test_direction_is_a_unit_vector_pointing_up_at_the_pole():
    assert Defect("blemish", 0, 0, 5).direction() == pytest.approx((0.0, 0.0, 1.0))
    x, y, z = Defect("blemish", 40, 123, 5).direction()
    assert math.isclose(x * x + y * y + z * z, 1.0)


def test_scene_round_trips_to_a_plain_dict():
    d = sample_scene(5, 1).to_dict()
    assert isinstance(d["defects"], list)
    assert d["grade"] in GRADES
