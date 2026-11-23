"""Fine-tune a small image classifier on the rendered citrus and score it.

Runs on a laptop CPU. The model is MobileNetV3-small: about 1.5 million
parameters, small enough to train in minutes without a graphics card and to run
on a packing-line camera box later.

    python -m citrus.train --data data/synth --out runs/baseline

The best epoch is chosen on the validation part. The test part is scored once,
at the end, with that epoch. Results go to <out>/metrics.json, the test
predictions to <out>/test_predictions.csv and the weights to <out>/model.pt.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from citrus.labels import read_labels
from citrus.metrics import report
from citrus.spec import GRADES
from citrus.split import split

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
SIZE = 224


def load_images(folder: Path, records: list[dict]) -> torch.Tensor:
    """All images of one part as a uint8 tensor (N, 3, H, W), held in memory."""
    out = torch.empty((len(records), 3, SIZE, SIZE), dtype=torch.uint8)
    for k, r in enumerate(records):
        im = Image.open(folder / r["image"]).convert("RGB")
        if im.size != (SIZE, SIZE):
            im = im.resize((SIZE, SIZE), Image.BILINEAR)
        out[k] = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)
    return out


def to_input(batch: torch.Tensor) -> torch.Tensor:
    return (batch.float() / 255.0 - MEAN) / STD


def augment(batch: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Cheap changes that do not change the grade.

    The camera looks down on the fruit, so turning or mirroring the picture
    gives another valid view. Brightness and contrast are jittered a little on
    top of the lighting already randomised in the renders.
    """
    x = batch.float() / 255.0
    n = x.shape[0]
    turns = torch.randint(0, 4, (n,), generator=gen)
    flips = torch.rand(n, generator=gen) < 0.5
    for i in range(n):
        xi = torch.rot90(x[i], int(turns[i]), dims=(1, 2))
        x[i] = torch.flip(xi, dims=(2,)) if flips[i] else xi
    gain = 1 + (torch.rand(n, 1, 1, 1, generator=gen) - 0.5) * 0.3
    shift = (torch.rand(n, 1, 1, 1, generator=gen) - 0.5) * 0.1
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * gain + mean + shift).clamp(0, 1)
    return (x - MEAN) / STD


def build_model(pretrained: bool) -> nn.Module:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    last = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last.in_features, len(GRADES))
    return model


@torch.no_grad()
def predict(model: nn.Module, images: torch.Tensor, batch: int = 64) -> torch.Tensor:
    """Class probabilities for a uint8 image tensor."""
    model.eval()
    probs = [
        torch.softmax(model(to_input(images[i : i + batch])), dim=1)
        for i in range(0, len(images), batch)
    ]
    return torch.cat(probs)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", type=Path, default=Path("data/synth"))
    ap.add_argument("--out", type=Path, default=Path("runs/baseline"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument(
        "--limit", type=int, default=0, help="use only this many images (for a quick check)"
    )
    ap.add_argument("--no-pretrained", action="store_true", help="start from random weights")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    gen = torch.Generator().manual_seed(args.seed)

    records = read_labels(args.data)
    if not records:
        raise SystemExit(f"no labels found in {args.data}")
    if args.limit:
        records = records[: args.limit]
    parts = split(records, seed=args.seed)
    print({p: len(rs) for p, rs in parts.items()})

    t0 = time.time()
    images = {p: load_images(args.data, rs) for p, rs in parts.items()}
    labels = {p: torch.tensor([GRADES.index(r["grade"]) for r in rs]) for p, rs in parts.items()}
    print(f"loaded images in {time.time() - t0:.0f} s")

    model = build_model(pretrained=not args.no_pretrained)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = -(-len(images["train"]) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch
    )
    loss_fn = nn.CrossEntropyLoss()

    args.out.mkdir(parents=True, exist_ok=True)
    history, best_acc, best_epoch = [], -1.0, -1
    t_train = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(images["train"]), generator=gen)
        total, seen = 0.0, 0
        for s in range(0, len(order), args.batch):
            idx = order[s : s + args.batch]
            x = augment(images["train"][idx], gen)
            loss = loss_fn(model(x), labels["train"][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
            seen += len(idx)
        val_pred = predict(model, images["val"]).argmax(dim=1)
        val_acc = (val_pred == labels["val"]).float().mean().item()
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total / seen, 4),
                "val_accuracy": round(val_acc, 4),
            }
        )
        print(history[-1], f"{time.time() - t_train:.0f} s")
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), args.out / "model.pt")
    train_seconds = time.time() - t_train

    model.load_state_dict(torch.load(args.out / "model.pt", weights_only=True))
    probs = predict(model, images["test"])
    pred = [GRADES[i] for i in probs.argmax(dim=1).tolist()]
    truth = [r["grade"] for r in parts["test"]]
    test = report(truth, pred)

    with open(args.out / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "fruit", "true", "pred", *[f"p_{g}" for g in GRADES]])
        for r, p, pr in zip(parts["test"], pred, probs.tolist(), strict=True):
            w.writerow([r["image"], r["fruit"], r["grade"], p, *[round(v, 4) for v in pr]])

    result = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "model": "mobilenet_v3_small",
        "parameters": sum(p.numel() for p in model.parameters()),
        "sizes": {p: len(rs) for p, rs in parts.items()},
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_acc, 4),
        "train_seconds": round(train_seconds),
        "history": history,
        "test": test,
    }
    with open(args.out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    acc, (lo, hi) = test["accuracy"], test["accuracy_95ci"]
    print(f"test accuracy {acc:.3f} (95% CI {lo:.3f} to {hi:.3f}) on {test['n']} images")
    print("confusion (rows true, cols predicted):", GRADES)
    for g, row in zip(GRADES, test["confusion"]["rows_true_cols_pred"], strict=True):
        print(f"  {g:8s} {row}")
    return result


if __name__ == "__main__":
    main()
