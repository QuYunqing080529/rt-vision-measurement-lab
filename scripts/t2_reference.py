"""任务二：在清晰帧上按统一口径人工框出整车，保存框、十字与复核图。

口径：目标车辆的**可见外轮廓**（含后视镜、车顶、保险杠），**不含**地面阴影与车道线。
六帧用同一口径逐帧人工读数，坐标写在 MANUAL_BOXES 里（原图像素 x1,y1,x2,y2），
中心取外接矩形中心。输出：
  results/t2_reference_manual.csv     六个中心 + 口径说明
  results/t2_reference_boxes.png      3×2 复核图（框 + 十字 + 帧号/坐标）
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VIDEOS = ROOT / "work" / "vehicle_inputs"

MANUAL_BOXES = {
    ("a", 14): (802, 228, 916, 330),
    ("a", 18): (793, 200, 886, 283),
    ("a", 20): (779, 176, 878, 268),
    ("b", 12): (638, 230, 713, 296),
    ("b", 16): (643, 196, 708, 254),
    ("b", 18): (645, 183, 705, 236),
}
ORDER = (("a", 14), ("a", 18), ("a", 20), ("b", 12), ("b", 16), ("b", 18))
METHOD = "人工框整车可见外轮廓（含后视镜/车顶/保险杠，不含地面阴影与车道线），中心取外接矩形中心"


def load(case, frame):
    video = cv2.VideoCapture(str(VIDEOS / f"{case}_clean.mp4"))
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = video.read()
    finally:
        video.release()
    if not ok:
        raise SystemExit(f"读不到 {case} {frame}")
    return image


def panel(case, frame, zoom=2.4, half=110):
    x1, y1, x2, y2 = MANUAL_BOXES[(case, frame)]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    image = load(case, frame)
    x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
    crop = image[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
    cv2.rectangle(crop, (x1 - x0, y1 - y0), (x2 - x0, y2 - y0), (0, 255, 255), 1)
    cv2.drawMarker(crop, (round(cx - x0), round(cy - y0)), (0, 0, 255),
                   cv2.MARKER_CROSS, 13, 1)
    crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    label = f"{case}{frame}  ({x1},{y1})-({x2},{y2})  c=({cx:.1f},{cy:.1f})"
    cv2.putText(crop, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
                cv2.LINE_AA)
    return crop


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    panels = []
    for case, frame in ORDER:
        x1, y1, x2, y2 = MANUAL_BOXES[(case, frame)]
        rows.append({
            "case": case,
            "frame": frame,
            "manual_x_px": f"{(x1 + x2) / 2:.1f}",
            "manual_y_px": f"{(y1 + y2) / 2:.1f}",
            "method": METHOD,
            "window": f"{x1},{y1},{x2},{y2}",
            "box_w": x2 - x1,
            "box_h": y2 - y1,
        })
        panels.append(panel(case, frame))

    path = RESULTS / "t2_reference_manual.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case", "frame", "manual_x_px",
                                                    "manual_y_px", "method", "window",
                                                    "box_w", "box_h"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"已写入：{path}")
    for row in rows:
        print(f"  {row['case']}{row['frame']}: ({row['manual_x_px']}, {row['manual_y_px']}) "
              f"{row['box_w']}x{row['box_h']}")

    height = max(item.shape[0] for item in panels)
    width = max(item.shape[1] for item in panels)
    grid = np.full((height * 2 + 8, width * 3 + 16, 3), 255, dtype=np.uint8)
    for index, item in enumerate(panels):
        row, column = divmod(index, 3)
        top = row * (height + 8)
        left = column * (width + 8)
        grid[top:top + item.shape[0], left:left + item.shape[1]] = item
    out = RESULTS / "t2_reference_boxes.png"
    cv2.imwrite(str(out), grid)
    print(f"已写入：{out}（{grid.shape[1]}×{grid.shape[0]}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
