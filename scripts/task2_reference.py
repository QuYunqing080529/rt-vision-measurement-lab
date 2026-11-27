"""任务二：在清晰视频上标出六个参考帧的人工中心（半自动 + 目视核对）。

做法：在指定的搜索窗里做一次很粗的颜色/亮度分割，取面积最大的连通域外接框，
用框中心作为人工参考中心；再把框画在 2× 放大图上，用肉眼确认框住了哪辆车。
这一步不使用任何检测模型或候选框，目的是给三种估计方法一个独立参考。

用法：
    python3 scripts/task2_reference.py
    python3 scripts/task2_reference.py --show
产出：
    results/task2_reference_manual.csv
    work/ref_<case><frame>.png   带框的放大图（供目视核对）
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab.inputs import vehicle_case_files  # noqa: E402

# 每个参考帧的搜索窗（原图像素）：x0, y0, x1, y1，按候选轨迹粗定位后手工放宽
WINDOWS = {
    ("a", 14): (750, 160, 970, 380),
    ("a", 18): (730, 150, 950, 370),
    ("a", 20): (700, 120, 940, 340),
    ("b", 12): (570, 180, 790, 400),
    ("b", 16): (570, 150, 790, 370),
    ("b", 18): (560, 110, 780, 330),
}

# 目标外观：A 是深色皮卡（暗），B 是中部红车（红）
MODES = {("a", 14): "dark", ("a", 18): "dark", ("a", 20): "dark",
         ("b", 12): "red", ("b", 16): "red", ("b", 18): "red"}


def load_clean(case: str, frame_index: int) -> np.ndarray:
    folder = vehicle_case_files(case)
    cap = cv2.VideoCapture(str(folder / f"{case}_clean.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"取不到 {case} clean 第 {frame_index} 帧")
    return frame


def mask_for(patch: np.ndarray, mode: str) -> np.ndarray:
    if mode == "dark":
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        mask = (gray < 85).astype(np.uint8) * 255
    else:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        red = ((h < 12) | (h > 168)) & (s > 90) & (v > 45)
        mask = red.astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def main() -> None:
    parser = argparse.ArgumentParser(description="任务二：六个参考帧的人工中心")
    parser.add_argument("--show", action="store_true", help="导出带框放大图")
    args = parser.parse_args()

    rows = []
    for (case, frame_index), window in WINDOWS.items():
        x0, y0, x1, y1 = window
        frame = load_clean(case, frame_index)
        patch = frame[y0:y1, x0:x1]
        mask = mask_for(patch, MODES[(case, frame_index)])
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise SystemExit(f"{case}{frame_index}: 搜索窗内没有分割出目标")
        blob = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(blob)
        bx, by, bw, bh = cv2.boundingRect(blob)
        cx = x0 + bx + bw / 2.0
        cy = y0 + by + bh / 2.0
        rows.append({"case": case, "frame": frame_index, "manual_x_px": cx,
                     "manual_y_px": cy, "area_px2": area,
                     "search_window": f"{x0},{y0},{x1},{y1}"})
        print(f"{case}{frame_index:>2}: 中心=({cx:7.1f},{cy:7.1f})  "
              f"框={bw}×{bh}px 面积={area:7.0f}px²  搜索窗={window}")

        if args.show:
            vis = frame.copy()
            cv2.rectangle(vis, (x0 + bx, y0 + by), (x0 + bx + bw, y0 + by + bh),
                          (0, 255, 255), 2)
            cv2.drawMarker(vis, (int(cx), int(cy)), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            crop = vis[max(y0 - 20, 0):y1 + 20, max(x0 - 20, 0):x1 + 20]
            big = cv2.resize(crop, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST)
            path = Path("work") / f"ref_{case}{frame_index:02d}.png"
            cv2.imwrite(str(path), big)
            print(f"    -> {path}")

    out = Path("results") / "task2_reference_manual.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case", "frame", "manual_x_px",
                                                    "manual_y_px", "area_px2", "search_window"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "manual_x_px": f"{row['manual_x_px']:.1f}",
                             "manual_y_px": f"{row['manual_y_px']:.1f}",
                             "area_px2": f"{row['area_px2']:.0f}"})
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
