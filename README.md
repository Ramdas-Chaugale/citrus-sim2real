# citrus-sim2real

Grade citrus fruit from a camera image, using a model trained **only on synthetic renders**, and measure honestly how well it holds up on photographs of real fruit.

Fruit grading on a packing line needs thousands of labelled images of every kind of defect, and some defects are rare. Rendering the fruit instead gives unlimited images with labels that come free. The open question is always the same: does a model trained on renders work on real fruit? This project builds the whole chain and measures that gap.

## Status

Work in progress. This README only describes what exists and runs.

| Stage | What it does | Status |
|---|---|---|
| 1. Synthetic data | Blender renders citrus with random peel colour, defects, lighting and camera pose. Labels are written by the same code that decides what to draw. | Working, about 4 s per image on a 4-core laptop CPU |
| 2. Physics | Rigid-body simulation of fruit settling on a conveyor, to give realistic poses | Not started |
| 3. Real test set | Photographs of real fruit, a calibrated camera, hand labels | Calibration script written and tested on simulated photos. Real photos not yet taken. |
| 4. Sim-to-real | Train on renders only, test on real photos, close the gap with domain randomisation | Trained on renders: 97.3% on held-out renders. Real photos not yet taken. |
| 5. Pick-and-place | Classifier output to belt coordinates to a simulated robot sorting into bins | Not started |

![Nine synthetic renders with their labels](docs/sample_renders.png)

## Grades

Three grades, in the same shape as a retailer specification. The real ones are stricter and product specific.

| Grade | Rule |
|---|---|
| `class_1` | no marks |
| `class_2` | small surface marks only |
| `reject` | any mould, a bruise 15 degrees wide or more, or marks covering more than 6% of the surface |

The rules live in `src/citrus/spec.py` and are unit tested.

## First result: renders only

MobileNetV3-small, ImageNet start, 10 epochs, about 8 minutes on a 4-core laptop CPU. Scored once on 225 held-out renders:

| | Result | 95% interval |
|---|---|---|
| Accuracy | 219 of 225, 97.3% | 94.3% to 98.8% |
| Rejects passed as sellable | 5 of 75 | 2.9% to 14.7% |
| Good fruit rejected | 0 of 150 | 0% to 2.5% |

| true \ predicted | class_1 | class_2 | reject |
|---|---|---|---|
| class_1 | 75 | 0 | 0 |
| class_2 | 1 | 74 | 0 |
| reject | 0 | 5 | 70 |

All six mistakes share a cause. The mark sat 34 to 50 degrees from the top of the fruit, near the edge of what the camera sees, so it looked thin and foreshortened. Three were bruises just over the 15 degree reject line (18 to 21 degrees), two were small mould patches (8 to 9 degrees), and one was a single tiny blemish. The model misses rejects more often than it throws away good fruit, which is the costly direction on a real line.

This is a score on renders from the same generator the model learned from, so it is an upper limit, not a claim about real fruit. Stage 3 and 4 will measure that.

## Known limits, stated up front

- Defects are placed only on the side facing the camera. A real sorter rotates the fruit and takes several views.
- Peel, defects and lighting are procedural, not scanned from real fruit. Whether that is good enough is exactly what stage 4 will measure.
- Mould is drawn as a flat pale patch, and blemishes as speckled dark spots. Real mould is fuzzy and real marks vary far more.

## Running it

Tests need only Python:

```bash
pip install pytest
pytest
```

Rendering needs [Blender 4.2 LTS](https://www.blender.org/download/lts/). From the repository root:

```bash
blender -b -P blender/render_citrus.py -- --out data/synth --n 30 --seed 1
python -m citrus.labels data/synth
```

Rendering runs on the CPU with Cycles, so no graphics card is needed. Renders resume where they stopped.

Training needs PyTorch and torchvision (the CPU builds are enough):

```bash
python -m citrus.train --data data/synth --out runs/baseline
```

It fine-tunes MobileNetV3-small, starting from ImageNet weights, on a fixed split of the renders: 70% train, 15% validation, 15% test, balanced by grade and fruit. The best epoch is picked on validation and the test part is scored once. The script writes `metrics.json` (accuracy, recall per grade, the confusion matrix, all with 95% intervals), `test_predictions.csv` and `model.pt` to the output folder.

Camera calibration needs OpenCV. Print `calibration/checkerboard_A4_9x6_25mm.pdf` at 100%, take 15 to 20 photos of it at different angles and positions with the camera you will use for the fruit, then:

```bash
python -m citrus.calibrate data/real/calibration --out data/real/camera.json
```

It finds the 54 inner corners in each photo, solves for the lens and distortion, drops photos that fit much worse than the rest, and reports the error in pixels and how much of the frame the board covered. The test builds photos through a known camera and checks the script gets that camera back to within 2%.

Two numbers are reported on their own because they cost money on a real line: rejects that were passed as sellable fruit, and good fruit that was thrown away.

## Layout

```
src/citrus/spec.py      scene parameters and grading rules, plain Python
src/citrus/labels.py    label file: write, read, resume, check
src/citrus/split.py     stable, balanced train / validation / test split
src/citrus/metrics.py   accuracy, confusion matrix, Wilson intervals
src/citrus/train.py     fine-tune and score the classifier (needs PyTorch)
src/citrus/calibrate.py   camera lens and distortion from checkerboard photos (needs OpenCV)
blender/render_citrus.py  builds and renders each scene in Blender
tests/                  sampling, grading, label, split and metric tests (no Blender or PyTorch needed)
```
