"""Write a printable A4 checkerboard for camera calibration.

10 x 7 squares of 25 mm, which gives 9 x 6 inner corners for
cv2.findChessboardCorners. Print at 100% (actual size), never "fit to page",
then measure one square with a ruler: it must be 25 mm.
"""

from PIL import Image, ImageDraw, ImageFont

DPI = 300
MM = DPI / 25.4
COLS, ROWS, SQUARE_MM = 10, 7, 25.0
PAGE_W_MM, PAGE_H_MM = 297.0, 210.0  # A4 landscape


def px(mm: float) -> int:
    return round(mm * MM)


def main(out: str = "calibration/checkerboard_A4_9x6_25mm.pdf") -> None:
    page = Image.new("L", (px(PAGE_W_MM), px(PAGE_H_MM)), 255)
    d = ImageDraw.Draw(page)
    board_w, board_h = COLS * SQUARE_MM, ROWS * SQUARE_MM
    x0, y0 = (PAGE_W_MM - board_w) / 2, (PAGE_H_MM - board_h) / 2 - 6
    for r in range(ROWS):
        for c in range(COLS):
            if (r + c) % 2 == 0:
                d.rectangle(
                    [px(x0 + c * SQUARE_MM), px(y0 + r * SQUARE_MM),
                     px(x0 + (c + 1) * SQUARE_MM) - 1, px(y0 + (r + 1) * SQUARE_MM) - 1],
                    fill=0,
                )
    # 100 mm scale bar to check the printer did not resize the page
    bar_y = y0 + board_h + 8
    d.rectangle([px(x0), px(bar_y), px(x0 + 100) - 1, px(bar_y + 1.5)], fill=0)
    try:
        font = ImageFont.truetype("arial.ttf", px(3.2))
    except OSError:
        font = ImageFont.load_default()
    d.text(
        (px(x0 + 104), px(bar_y - 1.2)),
        "This bar must measure 100 mm. Squares 25 mm. Inner corners 9 x 6. Print at 100%, not fit to page.",
        fill=0, font=font,
    )
    page.save(out, resolution=DPI)
    print(out)


if __name__ == "__main__":
    main()
