"""Work out the camera's lens and distortion from photos of the printed checkerboard.

Print calibration/checkerboard_A4_9x6_25mm.pdf at 100% and check that one square
measures 25 mm. Tape it flat to something stiff. Then take 15 to 20 photos with
the same camera and zoom you will use for the fruit:

* hold the board at different angles, up to about 45 degrees;
* move it so that, across all the photos, it reaches every corner of the frame;
* keep the whole board in view and in focus;
* keep the phone the same way round (all landscape or all portrait).

    python -m citrus.calibrate data/real/calibration --out data/real/camera.json

The result holds the camera matrix, the distortion terms and the error of each
photo. An overall error under about 1 pixel is good for this job.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

PATTERN = (9, 6)  # inner corners across, down
SQUARE_MM = 25.0
DETECT_MAX_SIDE = 1600  # find the board on a smaller copy, then refine at full size
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def board_points(pattern: tuple[int, int] = PATTERN, square_mm: float = SQUARE_MM) -> np.ndarray:
    """Corner positions on the flat board, in millimetres, z = 0."""
    cols, rows = pattern
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return grid


def find_corners(gray: np.ndarray, pattern: tuple[int, int] = PATTERN) -> np.ndarray | None:
    """Inner corners to sub-pixel accuracy, or None if the board is not found."""
    scale = min(1.0, DETECT_MAX_SIDE / max(gray.shape))
    small = (
        cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1
        else gray
    )
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(small, pattern, flags=flags)
    if not found:
        return None
    corners = (corners / scale).astype(np.float32)
    win = max(5, round(5 / scale))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
    return cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), criteria)


def coverage(corner_sets: list[np.ndarray], size: tuple[int, int], cells: int = 3) -> float:
    """Share of a cells x cells grid over the frame that some corner falls in.

    Calibration is only trusted where the board has been. Low coverage, most
    often the outer corners of the frame, means the distortion there is a guess.
    """
    w, h = size
    hit = np.zeros((cells, cells), bool)
    for c in corner_sets:
        pts = c.reshape(-1, 2)
        cx = np.clip((pts[:, 0] / w * cells).astype(int), 0, cells - 1)
        cy = np.clip((pts[:, 1] / h * cells).astype(int), 0, cells - 1)
        hit[cy, cx] = True
    return float(hit.mean())


def _solve(obj: list[np.ndarray], img: list[np.ndarray], size: tuple[int, int]):
    rms, k, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None)
    errors = []
    for o, i, r, t in zip(obj, img, rvecs, tvecs, strict=True):
        proj, _ = cv2.projectPoints(o, r, t, k, dist)
        errors.append(float(np.sqrt(np.mean(np.sum((proj - i) ** 2, axis=2)))))
    return rms, k, dist, errors


def calibrate(
    paths: list[Path], pattern: tuple[int, int] = PATTERN, square_mm: float = SQUARE_MM
) -> dict:
    """Calibrate from a list of photos and report what was used and why."""
    obj_pts, img_pts, used, skipped = [], [], [], []
    size = None
    grid = board_points(pattern, square_mm)
    for p in sorted(paths):
        image = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)  # applies the phone's rotation tag
        if image is None:
            skipped.append({"image": p.name, "reason": "could not read"})
            continue
        this_size = (image.shape[1], image.shape[0])
        if size is None:
            size = this_size
        if this_size != size:
            skipped.append({"image": p.name, "reason": f"size {this_size} differs from {size}"})
            continue
        corners = find_corners(image, pattern)
        if corners is None:
            skipped.append({"image": p.name, "reason": "board not found"})
            continue
        obj_pts.append(grid)
        img_pts.append(corners)
        used.append(p.name)

    if len(used) < 5:
        raise ValueError(f"need at least 5 usable photos, found {len(used)}: {skipped}")

    rms, k, dist, errors = _solve(obj_pts, img_pts, size)

    # One pass of outlier removal: a blurred or bent photo can pull the whole
    # answer off. Drop photos far worse than the rest and solve again.
    limit = max(1.0, 3 * float(np.median(errors)))
    keep = [i for i, e in enumerate(errors) if e <= limit]
    if len(keep) < len(errors) and len(keep) >= 5:
        for i, e in enumerate(errors):
            if i not in keep:
                skipped.append({"image": used[i], "reason": f"error {e:.2f} px, over {limit:.2f}"})
        obj_pts = [obj_pts[i] for i in keep]
        img_pts = [img_pts[i] for i in keep]
        used = [used[i] for i in keep]
        rms, k, dist, errors = _solve(obj_pts, img_pts, size)

    w, h = size
    fx, fy = float(k[0, 0]), float(k[1, 1])
    return {
        "image_size": [w, h],
        "pattern_inner_corners": list(pattern),
        "square_mm": square_mm,
        "camera_matrix": k.tolist(),
        "distortion": dist.ravel().tolist(),
        "rms_error_px": round(float(rms), 4),
        "field_of_view_deg": [
            round(float(np.degrees(2 * np.arctan(w / (2 * fx)))), 2),
            round(float(np.degrees(2 * np.arctan(h / (2 * fy)))), 2),
        ],
        "frame_coverage": round(coverage(img_pts, size), 3),
        "used": [{"image": n, "error_px": round(e, 4)} for n, e in zip(used, errors, strict=True)],
        "skipped": skipped,
    }


def undistort(image: np.ndarray, camera: dict) -> np.ndarray:
    """Remove lens distortion from a photo, using a saved calibration."""
    k = np.array(camera["camera_matrix"])
    dist = np.array(camera["distortion"])
    h, w = image.shape[:2]
    new_k, _ = cv2.getOptimalNewCameraMatrix(k, dist, (w, h), 0)
    return cv2.undistort(image, k, dist, None, new_k)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder", type=Path, help="folder of checkerboard photos")
    ap.add_argument("--out", type=Path, default=Path("data/real/camera.json"))
    ap.add_argument("--example", type=Path, help="also save an undistorted copy of this photo")
    args = ap.parse_args(argv)

    paths = [p for p in args.folder.iterdir() if p.suffix.lower() in IMAGE_TYPES]
    result = calibrate(paths)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"used {len(result['used'])} photos, skipped {len(result['skipped'])}")
    for s in result["skipped"]:
        print(f"  skipped {s['image']}: {s['reason']}")
    print(f"error {result['rms_error_px']:.3f} px (under about 1 px is good)")
    print(
        f"field of view {result['field_of_view_deg'][0]} x {result['field_of_view_deg'][1]} degrees"
    )
    cov = result["frame_coverage"]
    print(
        f"frame coverage {cov:.0%}"
        + ("" if cov >= 0.89 else ", take more photos with the board near the edges")
    )
    if args.example:
        image = cv2.imread(str(args.example))
        out = args.out.with_name(args.example.stem + "_undistorted.jpg")
        cv2.imwrite(str(out), undistort(image, result))
        print(f"wrote {out}")
    print(f"saved {args.out}")
    return result


if __name__ == "__main__":
    main()
