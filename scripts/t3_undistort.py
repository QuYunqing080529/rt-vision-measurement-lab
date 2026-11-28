"""手机标定去畸变对照图。"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "work" / "calib_phone"
NPZ = ROOT / "results" / "t3_calibration.npz"
REPROJECTION = ROOT / "results" / "t3_reprojection.csv"
OUTPUT = ROOT / "results" / "t3_undistort_compare.png"

PATTERN = (9, 6)
PANEL_W = 780


def read_selected():
    with (BASE / "selected.csv").open(encoding="utf-8", newline="") as file:
        return {int(row["frame"]) for row in csv.DictReader(file)}


def choose_frame():
    selected = read_selected()
    for path in sorted((BASE / "cand").glob("f*.png")):
        frame = int(path.stem[1:])
        if frame not in selected:
            return frame, path
    raise ValueError("cand/ 里没有未入选的候选帧")


def assess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
    border = np.concatenate([
        image[0:3].reshape(-1, 3), image[-3:].reshape(-1, 3),
        image[:, 0:3].reshape(-1, 3), image[:, -3:].reshape(-1, 3),
    ])
    black = int((border.max(axis=1) < 10).sum())
    margins = None
    if found and len(corners) == 54:
        points = corners.reshape(-1, 2)
        height, width = image.shape[:2]
        margins = (float(points[:, 0].min()),
                   float(width - 1 - points[:, 0].max()),
                   float(points[:, 1].min()),
                   float(height - 1 - points[:, 1].max()))
    return {"found": found, "black": black, "margins": margins}


def main() -> int:
    with np.load(NPZ, allow_pickle=False) as data:
        matrix = data["K"]
        distortion = data["dist"]
        width, height = (int(value) for value in data["image_size"])

    frame, path = choose_frame()
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"无法读取 {path}")
    print(f"选用未参与标定的候选帧：{frame}（{path.relative_to(ROOT)}）")

    new_matrix, roi = cv2.getOptimalNewCameraMatrix(
        matrix, distortion, (width, height), 1, (width, height))
    full = cv2.undistort(image, matrix, distortion, None, new_matrix)
    x, y, crop_w, crop_h = roi
    crop = full[y:y + crop_h, x:x + crop_w]
    print(f"newcameramtx：{np.array2string(new_matrix, precision=4, separator=', ')}")
    print(f"roi：x={x}, y={y}, w={crop_w}, h={crop_h}，"
          f"裁剪后 {crop.shape[1]}×{crop.shape[0]}")

    full_stats = assess(full)
    crop_stats = assess(crop)
    print(f"不裁剪：检出={full_stats['found']}，边界黑像素={full_stats['black']}，"
          f"四边距={full_stats['margins']}")
    print(f"裁剪：检出={crop_stats['found']}，边界黑像素={crop_stats['black']}，"
          f"四边距={crop_stats['margins']}")

    use_crop = bool(
        crop_stats["found"] and crop_stats["margins"] is not None
        and min(crop_stats["margins"]) >= 10
        and crop_stats["black"] < full_stats["black"])
    if use_crop:
        chosen = crop
        original = image[y:y + crop_h, x:x + crop_w]
        reason = (f"裁剪后棋盘完整（四边距 "
                  f"{', '.join(f'{value:.0f}' for value in crop_stats['margins'])} px），"
                  f"边界黑像素 {crop_stats['black']} 少于不裁剪的 "
                  f"{full_stats['black']}")
    else:
        chosen = full
        original = image
        reason = (f"裁剪不满足完整/去黑边条件（检出={crop_stats['found']}，"
                  f"边界黑像素={crop_stats['black']}）；不裁剪边界黑像素 "
                  f"{full_stats['black']}")
    print(f"选用：{'裁剪' if use_crop else '不裁剪'}；理由：{reason}")

    diff = cv2.absdiff(original, chosen)
    diff = np.clip(diff.astype(np.int16) * 3, 0, 255).astype(np.uint8)

    panel_h = round(chosen.shape[0] * PANEL_W / chosen.shape[1])
    panels = [cv2.resize(panel, (PANEL_W, panel_h), interpolation=cv2.INTER_AREA)
              for panel in (original, chosen, diff)]
    strip = np.hstack(panels)

    top = 46
    bottom = 74
    canvas = np.full((strip.shape[0] + top + bottom, strip.shape[1], 3),
                     255, np.uint8)
    canvas[top:top + strip.shape[0]] = strip

    title = "before / after undistort / abs diff x3"
    (text_w, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(canvas, title, ((canvas.shape[1] - text_w) // 2, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)

    with REPROJECTION.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    calibration = [float(row["reprojection_rmse_px"]) for row in rows
                   if row["in_calibration"] == "1"]
    holdout = [float(row["reprojection_rmse_px"]) for row in rows
               if row["in_calibration"] == "0"]
    calib_rms = float(np.sqrt(np.mean(np.square(calibration))))
    holdout_rms = float(np.sqrt(np.mean(np.square(holdout))))
    k1, k2 = distortion.ravel()[0], distortion.ravel()[1]
    footer = (f"fx={matrix[0, 0]:.2f} fy={matrix[1, 1]:.2f} "
              f"k1={k1:.6f} k2={k2:.6f} "
              f"calib RMS={calib_rms:.4f} holdout RMS={holdout_rms:.4f}")
    (text_w, _), _ = cv2.getTextSize(footer, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(canvas, footer, ((canvas.shape[1] - text_w) // 2,
                                 canvas.shape[0] - 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    if canvas.shape[1] > 2400:
        scale = 2400.0 / canvas.shape[1]
        canvas = cv2.resize(canvas, None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_AREA)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(OUTPUT), canvas):
        print(f"无法写入 {OUTPUT}", file=sys.stderr)
        return 1
    print(f"calib RMS={calib_rms:.4f} px，holdout RMS={holdout_rms:.4f} px")
    print(f"已保存：{OUTPUT}（{canvas.shape[1]}×{canvas.shape[0]}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
