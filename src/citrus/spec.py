"""Scene parameters and grading rules for synthetic citrus images.

Everything random about a rendered image is decided here, in plain Python, before
Blender is involved. That keeps three things true:

* the grade label is computed from the same defect list that gets drawn, so the
  label cannot disagree with the picture;
* the same seed always gives the same scene, so any image can be rebuilt;
* the rules can be unit tested without Blender installed.

Units are metres and degrees.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

FRUITS = ("orange", "lemon")
GRADES = ("class_1", "class_2", "reject")
DEFECT_KINDS = ("blemish", "bruise", "mould")

# Grading rules. Real retailer specifications are stricter and product specific;
# these are a stand-in with the same shape: clean fruit is class 1, small surface
# marks are class 2, rot or large damage is rejected.
BRUISE_REJECT_DEG = 15.0  # a bruise this wide or wider is a reject
AREA_REJECT_FRACTION = 0.06  # total marked surface above this is a reject

# Angular radius ranges, in degrees, used when drawing each defect type.
BLEMISH_DEG = (3.0, 9.0)
SMALL_BRUISE_DEG = (6.0, 12.0)
LARGE_BRUISE_DEG = (16.0, 28.0)
MOULD_DEG = (8.0, 20.0)

# Defects are only placed within this angle of the top of the fruit, so the
# camera above the belt can see them. A real sorter rotates the fruit and takes
# several views; that is a later stage.
VISIBLE_CONE_DEG = 50.0


@dataclass(frozen=True)
class Defect:
    kind: str
    polar_deg: float  # angle from the top of the fruit, 0 = facing the camera
    azimuth_deg: float
    radius_deg: float  # angular radius of the mark

    def area_fraction(self) -> float:
        """Share of a sphere's surface covered by a cap of this angular radius."""
        return (1.0 - math.cos(math.radians(self.radius_deg))) / 2.0

    def direction(self) -> tuple[float, float, float]:
        """Unit vector from the fruit centre to the middle of the mark."""
        p, a = math.radians(self.polar_deg), math.radians(self.azimuth_deg)
        return (math.sin(p) * math.cos(a), math.sin(p) * math.sin(a), math.cos(p))


@dataclass(frozen=True)
class Scene:
    index: int
    seed: int
    fruit: str
    grade: str
    radius_m: float
    elongation: float  # length along x divided by width
    colour_jitter: float  # -1..1, shifts the peel colour
    spin_deg: float
    offset_m: tuple[float, float]
    defects: tuple[Defect, ...]
    light_energy_w: float
    light_azimuth_deg: float
    light_elevation_deg: float
    light_size_m: float
    camera_height_m: float
    camera_tilt_deg: float
    belt_tone: float  # 0 dark .. 1 light grey

    def to_dict(self) -> dict:
        d = asdict(self)
        d["defects"] = [asdict(x) for x in self.defects]
        return d


def grade_of(defects: tuple[Defect, ...] | list[Defect]) -> str:
    """Apply the grading rules to a list of defects."""
    if not defects:
        return "class_1"
    if any(d.kind == "mould" for d in defects):
        return "reject"
    if any(d.kind == "bruise" and d.radius_deg >= BRUISE_REJECT_DEG for d in defects):
        return "reject"
    if sum(d.area_fraction() for d in defects) > AREA_REJECT_FRACTION:
        return "reject"
    return "class_2"


def _defect(rng: random.Random, kind: str, radius_range: tuple[float, float]) -> Defect:
    # Uniform over the visible cap, not uniform in angle, so marks do not bunch
    # at the very top.
    cos_min = math.cos(math.radians(VISIBLE_CONE_DEG))
    polar = math.degrees(math.acos(rng.uniform(cos_min, 1.0)))
    return Defect(
        kind=kind,
        polar_deg=round(polar, 3),
        azimuth_deg=round(rng.uniform(0.0, 360.0), 3),
        radius_deg=round(rng.uniform(*radius_range), 3),
    )


def _defects_for(rng: random.Random, grade: str) -> tuple[Defect, ...]:
    if grade == "class_1":
        return ()
    if grade == "class_2":
        while True:
            marks = [_defect(rng, "blemish", BLEMISH_DEG) for _ in range(rng.randint(1, 3))]
            if rng.random() < 0.4:
                marks.append(_defect(rng, "bruise", SMALL_BRUISE_DEG))
            if grade_of(marks) == "class_2":
                return tuple(marks)
    # reject: one of three ways to fail
    route = rng.choice(("mould", "large_bruise", "many_blemishes"))
    if route == "mould":
        marks = [_defect(rng, "mould", MOULD_DEG)]
        marks += [_defect(rng, "blemish", BLEMISH_DEG) for _ in range(rng.randint(0, 2))]
        return tuple(marks)
    if route == "large_bruise":
        return (_defect(rng, "bruise", LARGE_BRUISE_DEG),)
    while True:
        marks = [_defect(rng, "blemish", (7.0, 12.0)) for _ in range(rng.randint(6, 10))]
        if grade_of(marks) == "reject":
            return tuple(marks)


def sample_scene(index: int, base_seed: int) -> Scene:
    """Build one scene. Grades are cycled so the three classes stay balanced."""
    seed = base_seed * 1_000_003 + index
    rng = random.Random(seed)
    grade = GRADES[index % len(GRADES)]
    fruit = rng.choice(FRUITS)
    if fruit == "orange":
        radius, elongation = rng.uniform(0.033, 0.042), rng.uniform(1.0, 1.08)
    else:
        radius, elongation = rng.uniform(0.026, 0.032), rng.uniform(1.25, 1.45)
    return Scene(
        index=index,
        seed=seed,
        fruit=fruit,
        grade=grade,
        radius_m=round(radius, 5),
        elongation=round(elongation, 4),
        colour_jitter=round(rng.uniform(-1.0, 1.0), 4),
        spin_deg=round(rng.uniform(0.0, 360.0), 3),
        offset_m=(round(rng.uniform(-0.01, 0.01), 5), round(rng.uniform(-0.01, 0.01), 5)),
        defects=_defects_for(rng, grade),
        light_energy_w=round(rng.uniform(1.5, 6.0), 3),
        light_azimuth_deg=round(rng.uniform(0.0, 360.0), 3),
        light_elevation_deg=round(rng.uniform(35.0, 85.0), 3),
        light_size_m=round(rng.uniform(0.05, 0.4), 4),
        camera_height_m=round(rng.uniform(0.30, 0.40), 4),
        camera_tilt_deg=round(rng.uniform(0.0, 15.0), 3),
        belt_tone=round(rng.uniform(0.02, 0.35), 4),
    )


def sample_scenes(n: int, base_seed: int) -> list[Scene]:
    return [sample_scene(i, base_seed) for i in range(n)]
