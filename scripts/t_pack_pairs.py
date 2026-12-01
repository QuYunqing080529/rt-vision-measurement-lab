"""把提交截图拼成一题一图的对照图。"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GAP = 8
FOOTER = 36


def read(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"无法读取 {path}")
    return image


def label(image, text, x, y, background=False):
    if background:
        (width, height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(image, (x - 4, y - height - 6),
                      (x + width + 4, y + 6), (255, 255, 255), -1)
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 0, 0), 2, cv2.LINE_AA)
        return
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 255), 2, cv2.LINE_AA)


def horizontal(left_name, right_name, left_text, right_text, output,
               label_y=32, label_bg=False):
    left = read(RESULTS / left_name)
    right = read(RESULTS / right_name)
    height = max(left.shape[0], right.shape[0])
    canvas = np.full((height, left.shape[1] + GAP + right.shape[1], 3),
                     255, np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    x = left.shape[1] + GAP
    canvas[:right.shape[0], x:x + right.shape[1]] = right
    label(canvas, left_text, 10, label_y, background=label_bg)
    label(canvas, right_text, x + 10, label_y, background=label_bg)
    path = RESULTS / output
    cv2.imwrite(str(path), canvas)
    print(f"{output}: {canvas.shape[1]}×{canvas.shape[0]}")
    return path


def vertical(top_name, bottom_name, top_text, bottom_text, output, label_y=32,
             footer=False):
    top = read(RESULTS / top_name)
    bottom = read(RESULTS / bottom_name)
    width = max(top.shape[1], bottom.shape[1])
    bar = FOOTER if footer else 0
    canvas = np.full((top.shape[0] + bar + GAP + bottom.shape[0] + bar, width, 3),
                     255, np.uint8)
    canvas[:top.shape[0], :top.shape[1]] = top
    if footer:
        cv2.putText(canvas, top_text, (10, top.shape[0] + bar - 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1, cv2.LINE_AA)
    else:
        label(canvas, top_text, 10, label_y)
    y = top.shape[0] + bar + GAP
    canvas[y:y + bottom.shape[0], :bottom.shape[1]] = bottom
    if footer:
        cv2.putText(canvas, bottom_text,
                    (10, y + bottom.shape[0] + bar - 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1, cv2.LINE_AA)
    else:
        label(canvas, bottom_text, 10, y + label_y)
    path = RESULTS / output
    cv2.imwrite(str(path), canvas)
    print(f"{output}: {canvas.shape[1]}×{canvas.shape[0]}")
    return path


def main() -> int:
    horizontal("t1_zoom_180.png", "t1_zoom_420.png",
               "7.5 s (frame 180)", "17.5 s (frame 420)",
               "t1_screens_pair.png")
    horizontal("t2_track_a.png", "t2_track_b.png",
               "case A (pickup)", "case B (red car)",
               "t2_track_pair.png", label_y=30, label_bg=True)
    vertical("t2_recovery_a.png", "t2_recovery_b.png",
             "A frame 20 (source 290)", "B frame 18 (source 809)",
             "t2_recovery_pair.png", footer=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
