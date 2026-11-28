"""生成可打印的 A4 棋盘图（300 dpi）。"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "work" / "board_A4_25mm.png"

DPI = 300
MM_PER_INCH = 25.4
PX_PER_MM = DPI / MM_PER_INCH
PAGE_W = round(297 * PX_PER_MM)
PAGE_H = round(210 * PX_PER_MM)
COLS = 10
ROWS = 7
SQUARE_MM = 25.0


def main() -> int:
    canvas = np.full((PAGE_H, PAGE_W, 3), 255, np.uint8)
    square_px = SQUARE_MM * PX_PER_MM
    board_w = round(COLS * square_px)
    board_h = round(ROWS * square_px)
    left = (PAGE_W - board_w) / 2.0
    top = (PAGE_H - board_h) / 2.0
    cell_w = board_w / COLS
    cell_h = board_h / ROWS

    for row in range(ROWS):
        for column in range(COLS):
            if (row + column) % 2 != 0:
                continue
            x1 = round(left + column * cell_w)
            x2 = round(left + (column + 1) * cell_w)
            y1 = round(top + row * cell_h)
            y2 = round(top + (row + 1) * cell_h)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 0), -1)

    tick_w = round(1.0 * PX_PER_MM)
    gap = 50.0 * PX_PER_MM
    bar_right = PAGE_W - round(18 * PX_PER_MM)
    bar_left = round(bar_right - (2 * tick_w + gap))
    bar_top = round(top + board_h + 2 * PX_PER_MM)
    bar_bottom = bar_top + round(6 * PX_PER_MM)
    cv2.rectangle(canvas, (bar_left, bar_top),
                  (bar_left + tick_w, bar_bottom), (0, 0, 0), -1)
    second_left = round(bar_left + tick_w + gap)
    cv2.rectangle(canvas, (second_left, bar_top),
                  (second_left + tick_w, bar_bottom), (0, 0, 0), -1)

    label = "50 mm check"
    scale = 1.3
    thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                          scale, thickness)
    label_x = round((bar_left + second_left + tick_w - text_w) / 2.0)
    label_y = bar_bottom + text_h + round(3 * PX_PER_MM)
    cv2.putText(canvas, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thickness, cv2.LINE_AA)

    caption = "10x7 squares, 9x6 inner corners, square = 25.0 mm, print at 100%"
    scale = 1.2
    (text_w, text_h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX,
                                          scale, thickness)
    cv2.putText(canvas, caption, ((PAGE_W - text_w) // 2, PAGE_H - round(4 * PX_PER_MM)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness, cv2.LINE_AA)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(OUTPUT), canvas):
        print(f"无法写入 {OUTPUT}", file=sys.stderr)
        return 1

    width_mm = board_w / PX_PER_MM
    height_mm = board_h / PX_PER_MM
    actual_gap = (second_left - (bar_left + tick_w)) / PX_PER_MM
    print(f"已保存：{OUTPUT}（{PAGE_W}×{PAGE_H}，{DPI} dpi，1 mm={PX_PER_MM:.3f} px）")
    print(f"棋盘外框：{width_mm:.1f} × {height_mm:.1f} mm"
          f"（{board_w}×{board_h} px）")
    print(f"四周留白：左 {left / PX_PER_MM:.1f} mm，"
          f"右 {(PAGE_W - left - board_w) / PX_PER_MM:.1f} mm，"
          f"上 {top / PX_PER_MM:.1f} mm，"
          f"下 {(PAGE_H - top - board_h) / PX_PER_MM:.1f} mm")
    print(f"校准条：两条 1 mm 宽刻线，内间距 {actual_gap:.1f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
