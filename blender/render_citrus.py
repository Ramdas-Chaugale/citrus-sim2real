"""Render synthetic citrus images with Blender, one scene at a time.

Run from the repository root:

    blender -b -P blender/render_citrus.py -- --out data/synth --n 300 --seed 1

Scene parameters and grade labels come from src/citrus/spec.py, so the drawing
and the label always agree. The render resumes where it stopped: images that
already have a label are skipped.

Tested against Blender 4.2 LTS. Cycles on the CPU, so no GPU is needed.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import bpy

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from citrus.labels import append_label, done_indices, image_name  # noqa: E402
from citrus.spec import Scene, sample_scene  # noqa: E402

PEEL = {
    # two linear RGB shades per fruit, blended with noise for natural variation
    "orange": ((0.80, 0.22, 0.015), (0.65, 0.14, 0.008)),
    "lemon": ((0.82, 0.62, 0.04), (0.70, 0.55, 0.02)),
}
BLEMISH_RGB = (0.10, 0.06, 0.02)
MOULD_RGB = (0.50, 0.58, 0.46)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synth")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--res", type=int, default=224)
    p.add_argument("--samples", type=int, default=32)
    return p.parse_args(argv)


def reset() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def jitter(rgb: tuple[float, float, float], amount: float) -> tuple[float, float, float, float]:
    # amount in -1..1; nudges red/green balance a little and brightness a little
    r, g, b = rgb
    return (r * (1 + 0.08 * amount), g * (1 - 0.12 * amount), b, 1.0)


def darker(rgb: tuple[float, float, float, float], k: float) -> tuple[float, float, float, float]:
    return (rgb[0] * k, rgb[1] * k, rgb[2] * k, 1.0)


def peel_material(scene: Scene) -> bpy.types.Material:
    mat = bpy.data.materials.new("peel")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]

    coord = nodes.new("ShaderNodeTexCoord")

    # Base colour: two shades mixed by a soft noise
    shade_a, shade_b = (jitter(c, scene.colour_jitter) for c in PEEL[scene.fruit])
    tone = nodes.new("ShaderNodeTexNoise")
    tone.inputs["Scale"].default_value = 3.0
    links.new(coord.outputs["Object"], tone.inputs["Vector"])
    base = nodes.new("ShaderNodeMix")
    base.data_type = "RGBA"
    base.inputs[6].default_value = shade_a
    base.inputs[7].default_value = shade_b
    links.new(tone.outputs["Fac"], base.inputs[0])
    colour = base.outputs[2]

    # Roughness starts at a waxy peel value and rises under mould
    rough_value = 0.45
    rough = None

    # Small irregularity on mark edges so they are not perfect circles
    edge_noise = nodes.new("ShaderNodeTexNoise")
    edge_noise.inputs["Scale"].default_value = 40.0
    links.new(coord.outputs["Object"], edge_noise.inputs["Vector"])

    unit = nodes.new("ShaderNodeVectorMath")
    unit.operation = "NORMALIZE"
    links.new(coord.outputs["Object"], unit.inputs[0])

    for d in scene.defects:
        dot = nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        links.new(unit.outputs["Vector"], dot.inputs[0])
        dot.inputs[1].default_value = d.direction()

        wobble = nodes.new("ShaderNodeMath")
        wobble.operation = "MULTIPLY_ADD"  # (noise * 0.04) - 0.02, added to the dot below
        links.new(edge_noise.outputs["Fac"], wobble.inputs[0])
        wobble.inputs[1].default_value = 0.04
        wobble.inputs[2].default_value = -0.02
        edge_dot = nodes.new("ShaderNodeMath")
        edge_dot.operation = "ADD"
        links.new(dot.outputs["Value"], edge_dot.inputs[0])
        links.new(wobble.outputs[0], edge_dot.inputs[1])

        edge = math.cos(math.radians(d.radius_deg))
        mask = nodes.new("ShaderNodeMapRange")
        mask.inputs["From Min"].default_value = edge - 0.004
        mask.inputs["From Max"].default_value = edge + 0.004
        mask.clamp = True
        links.new(edge_dot.outputs[0], mask.inputs["Value"])

        if d.kind == "blemish":
            mark = (*BLEMISH_RGB, 1.0)
        elif d.kind == "bruise":
            mark = darker(shade_a, 0.35)
        else:
            mark = (*MOULD_RGB, 1.0)

        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        links.new(mask.outputs["Result"], mix.inputs[0])
        links.new(colour, mix.inputs[6])
        mix.inputs[7].default_value = mark
        colour = mix.outputs[2]

        if d.kind == "mould":
            r = nodes.new("ShaderNodeMix")
            r.data_type = "FLOAT"
            links.new(mask.outputs["Result"], r.inputs[0])
            if rough is None:
                r.inputs[2].default_value = rough_value
            else:
                links.new(rough, r.inputs[2])
            r.inputs[3].default_value = 1.0
            rough = r.outputs[0]

    links.new(colour, bsdf.inputs["Base Color"])
    if rough is None:
        bsdf.inputs["Roughness"].default_value = rough_value
    else:
        links.new(rough, bsdf.inputs["Roughness"])

    # Peel pores: fine bump everywhere
    pores = nodes.new("ShaderNodeTexNoise")
    pores.inputs["Scale"].default_value = 220.0
    links.new(coord.outputs["Object"], pores.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    links.new(pores.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def plain_material(name: str, grey: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (grey, grey, grey, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.8
    return mat


def build(scene: Scene, res: int, samples: int) -> None:
    reset()
    s = bpy.context.scene

    # Belt
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    belt = bpy.context.active_object
    belt.data.materials.append(plain_material("belt", scene.belt_tone))

    # Fruit: a sphere stretched along x, resting on the belt
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=1.0)
    fruit = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    r = scene.radius_m
    fruit.scale = (r * scene.elongation, r, r * 0.96)
    fruit.location = (scene.offset_m[0], scene.offset_m[1], r * 0.96)
    fruit.rotation_euler = (0.0, 0.0, math.radians(scene.spin_deg))
    fruit.data.materials.append(peel_material(scene))

    # Key light: a soft area light from a random direction above the belt
    az, el = math.radians(scene.light_azimuth_deg), math.radians(scene.light_elevation_deg)
    dist = 0.5
    bpy.ops.object.light_add(
        type="AREA",
        location=(dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el)),
    )
    light = bpy.context.active_object
    light.data.energy = scene.light_energy_w
    light.data.size = scene.light_size_m
    aim(light, (0.0, 0.0, r))

    # Weak ambient light from the world
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.04
    s.world = world

    # Camera above the belt, slightly tilted
    tilt = math.radians(scene.camera_tilt_deg)
    h = scene.camera_height_m
    bpy.ops.object.camera_add(location=(0.0, -h * math.sin(tilt), h * math.cos(tilt)))
    cam = bpy.context.active_object
    cam.data.lens = 70.0
    aim(cam, (0.0, 0.0, r))
    s.camera = cam

    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = samples
    s.cycles.use_denoising = True
    s.render.resolution_x = res
    s.render.resolution_y = res
    s.render.image_settings.file_format = "PNG"
    s.view_settings.view_transform = "Standard"


def aim(obj: bpy.types.Object, target: tuple[float, float, float]) -> None:
    direction = (
        target[0] - obj.location.x,
        target[1] - obj.location.y,
        target[2] - obj.location.z,
    )
    from mathutils import Vector

    obj.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()


def main() -> None:
    args = parse_args()
    out = (REPO / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    done = done_indices(out)
    start = time.time()
    rendered = 0
    for i in range(args.n):
        if i in done:
            continue
        scene = sample_scene(i, args.seed)
        build(scene, args.res, args.samples)
        bpy.context.scene.render.filepath = str(out / image_name(scene))
        bpy.ops.render.render(write_still=True)
        append_label(out, scene)
        rendered += 1
        per = (time.time() - start) / rendered
        print(f"[{i + 1}/{args.n}] {scene.fruit} {scene.grade} {per:.1f}s per image", flush=True)
    print(f"done: {rendered} new images in {out}")


if __name__ == "__main__":
    main()
