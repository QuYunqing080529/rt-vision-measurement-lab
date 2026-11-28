"""在任务二清晰视频上，用搜索窗 + 粗分割标出 6 个参考帧的人工中心。"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "work" / "vehicle_inputs"
OUTPUT_CSV = ROOT / "work" / "t2_reference_manual.csv"

FRAMES = (("a", 14), ("a", 18), ("a", 20), ("b", 12), ("b", 16), ("b", 18))
WINDOWS = {
    ("a", 14): (770, 205, 950, 355),
    ("a", 18): (755, 175, 920, 310),
    ("a", 20): (745, 155, 910, 295),
    ("b", 12): (600, 200, 765, 345),
    ("b", 16): (610, 165, 745, 280),
    ("b", 18): (615, 145, 750, 260),
}
DARK_THRESHOLD = 60
RED_LOW = ((0, 80, 40), (12, 255, 255))
RED_HIGH = ((168, 80, 40), (180, 255, 255))


def read_clean(case, frame):
    video = cv2.VideoCapture(str(INPUTS / f"{case}_clean.mp4"))
    try:
        if not video.set(cv2.CAP_PROP_POS_FRAMES, frame):
            raise ValueError(f"无法定位 {case} 帧 {frame}")
        ok, image = video.read()
        if not ok:
            raise ValueError(f"无法读取 {case} 帧 {frame}")
    finally:
        video.release()
    return image


def segment(case, crop):
    if case == "a":
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        mask = (gray < DARK_THRESHOLD).astype(np.uint8)
    else:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, *RED_LOW) | cv2.inRange(hsv, *RED_HIGH)
    kernel_size = 9 if case == "a" else 3
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            np.ones((kernel_size, kernel_size), np.uint8))


def largest_box(mask):
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, width, height, _ = (int(value) for value in stats[index])
    return x, y, width, height


def main() -> int:
    rows = []
    sizes = {}
    for case, frame in FRAMES:
        image = read_clean(case, frame)
        x0, y0, x1, y1 = WINDOWS[(case, frame)]
        crop = image[y0:y1, x0:x1]
        mask = segment(case, crop)
        box = largest_box(mask)
        if box is None:
            print(f"{case}{frame}: 搜索窗内没有分割结果", file=sys.stderr)
            return 1
        left, top, width, height = box
        center_x = x0 + left + width / 2.0
        center_y = y0 + top + height / 2.0
        method = (f"灰度阈值 gray<{DARK_THRESHOLD} + 9x9 闭运算 + 最大连通域外接框"
                  if case == "a" else "HSV 红色范围 + 3x3 闭运算 + 最大连通域外接框")
        window = f"{x0},{y0},{x1},{y1}"
        rows.append([case, frame, f"{center_x:.1f}", f"{center_y:.1f}",
                     method, window, width, height])
        sizes[(case, frame)] = (width, height)

        box_global = (x0 + left, y0 + top, x0 + left + width, y0 + top + height)
        pad = 50
        cx0 = max(box_global[0] - pad, 0)
        cy0 = max(box_global[1] - pad, 0)
        cx1 = min(box_global[2] + pad, image.shape[1])
        cy1 = min(box_global[3] + pad, image.shape[0])
        tile = image[cy0:cy1, cx0:cx1].copy()
        cv2.rectangle(tile, (box_global[0] - cx0, box_global[1] - cy0),
                      (box_global[2] - cx0, box_global[3] - cy0), (0, 255, 0), 2)
        cx = int(round(center_x)) - cx0
        cy = int(round(center_y)) - cy0
        cv2.drawMarker(tile, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        tile = cv2.resize(tile, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, f"{case.upper()} frame {frame}", (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        path = ROOT / "work" / f"t2_ref_{case}{frame}.png"
        if not cv2.imwrite(str(path), tile):
            print(f"无法写入 {path}", file=sys.stderr)
            return 1
        print(f"{case} 帧 {frame}: 中心=({center_x:.1f}, {center_y:.1f})，"
              f"框 {width}x{height} px，图 {path}")

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "frame", "manual_x_px", "manual_y_px",
                         "method", "window", "box_w", "box_h"])
        writer.writerows(rows)
    print(f"已写入：{OUTPUT_CSV}")

    a_frames = [frame for case, frame in FRAMES if case == "a"]
    a_sizes = [sizes[("a", frame)] for frame in a_frames]
    shrinks = all(
        later[0] < earlier[0] and later[1] < earlier[1]
        for earlier, later in zip(a_sizes, a_sizes[1:])
    )
    print(f"A 段三帧框尺寸：{a_sizes}，逐帧变小={shrinks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
