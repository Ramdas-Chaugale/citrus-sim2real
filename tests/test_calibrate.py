"""Calibration is checked on photos made by projecting the board through a known camera.

If the script gets that camera back, the corner finding and the solve are wired
up correctly. Real photos then only add real lens and print error.
"""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from citrus.calibrate import PATTERN, SQUARE_MM, board_points, calibrate, coverage  # noqa: E402

W, H = 960, 720
K_TRUE = np.array([[900.0, 0, 480.0], [0, 900.0, 360.0], [0, 0, 1]])
PX_PER_MM = 4.0
MARGIN_MM = 20.0


def _board_image():
    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1
    side = round(SQUARE_MM * PX_PER_MM)
    m = round(MARGIN_MM * PX_PER_MM)
    img = np.full((rows * side + 2 * m, cols * side + 2 * m), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[m + r * side : m + (r + 1) * side, m + c * side : m + (c + 1) * side] = 0
    return img


def _view(board, rvec, tvec):
    """Photo of the board seen by K_TRUE from the given pose, with no lens distortion."""
    r, _ = cv2.Rodrigues(np.array(rvec, float))
    # Board pixel -> board millimetres, with the first inner corner at (0, 0).
    to_mm = np.array(
        [
            [1 / PX_PER_MM, 0, -(MARGIN_MM + SQUARE_MM)],
            [0, 1 / PX_PER_MM, -(MARGIN_MM + SQUARE_MM)],
            [0, 0, 1],
        ]
    )
    h = K_TRUE @ np.column_stack([r[:, 0], r[:, 1], np.array(tvec, float)]) @ to_mm
    return cv2.warpPerspective(board, h, (W, H), borderValue=255)


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    folder = tmp_path_factory.mktemp("calib")
    board = _board_image()
    poses = [
        ([0.0, 0.0, 0.0], [-100, -60, 450]),
        ([0.4, 0.0, 0.0], [-160, -140, 420]),
        ([-0.4, 0.1, 0.0], [-30, 10, 430]),
        ([0.0, 0.45, 0.1], [-200, 0, 470]),
        ([0.0, -0.45, -0.1], [10, -120, 440]),
        ([0.3, 0.3, 0.2], [-120, -170, 500]),
        ([-0.3, -0.3, -0.2], [-80, 20, 480]),
        ([0.2, -0.35, 0.3], [-10, 0, 520]),
    ]
    for n, (rvec, tvec) in enumerate(poses):
        cv2.imwrite(str(folder / f"view_{n}.png"), _view(board, rvec, tvec))
    cv2.imwrite(str(folder / "blank.png"), np.full((H, W), 200, np.uint8))
    return folder


def test_board_points_spacing():
    pts = board_points()
    assert pts.shape == (54, 3)
    assert pts[1, 0] - pts[0, 0] == SQUARE_MM
    assert pts[PATTERN[0], 1] == SQUARE_MM


def test_coverage_counts_grid_cells():
    centre = np.array([[[W / 2, H / 2]]], np.float32)
    corners = np.array([[[1, 1]], [[W - 1, H - 1]]], np.float32)
    assert coverage([centre], (W, H)) == pytest.approx(1 / 9)
    assert coverage([centre, corners], (W, H)) == pytest.approx(3 / 9)


def test_calibration_recovers_known_camera(photos):
    result = calibrate(list(photos.iterdir()))
    k = np.array(result["camera_matrix"])
    assert k[0, 0] == pytest.approx(900, rel=0.02)
    assert k[1, 1] == pytest.approx(900, rel=0.02)
    assert k[0, 2] == pytest.approx(480, abs=10)
    assert k[1, 2] == pytest.approx(360, abs=10)
    assert result["rms_error_px"] < 0.5
    assert result["image_size"] == [W, H]
    assert {"image": "blank.png", "reason": "board not found"} in result["skipped"]
    assert len(result["used"]) == 8


def test_too_few_photos_is_an_error(photos):
    with pytest.raises(ValueError, match="at least 5"):
        calibrate(sorted(photos.iterdir())[:3])
