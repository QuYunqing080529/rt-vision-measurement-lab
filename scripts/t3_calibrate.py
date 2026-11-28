"""手机视频帧标定与重投影检查。"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "work" / "calib_phone"
FRAME_DIR = BASE / "frames"
CAND_DIR = BASE / "cand"
SELECTED_CSV = BASE / "selected.csv"
OUTPUT_NPZ = ROOT / "results" / "t3_calibration.npz"
OUTPUT_CSV = ROOT / "results" / "t3_reprojection.csv"
CALIB_MD = ROOT / "work" / "phone_calib.md"

PATTERN = (9, 6)
# 屏幕 50 mm 校验条未实测，按屏幕 1:1 假设 25.0 mm；若实测 49.6 mm 则填 0.0248
SQUARE = 0.025
HOLDOUT_FRAMES = 3


def build_object_points():
    points = np.zeros((54, 3), np.float32)
    for row in range(1, 7):
        for column in range(1, 10):
            points[(row - 1) * 9 + (column - 1)] = (
                (column - 5) * SQUARE, (row - 3.5) * SQUARE, 0.0)
    return points


def read_selected():
    with SELECTED_CSV.open(encoding="utf-8", newline="") as file:
        return sorted(int(row["frame"]) for row in csv.DictReader(file))


def frame_path(frame):
    path = FRAME_DIR / f"f{frame:06d}.png"
    return path if path.exists() else CAND_DIR / f"f{frame:06d}.png"


def detect(frame):
    image = cv2.imread(str(frame_path(frame)))
    if image is None:
        raise ValueError(f"无法读取帧 {frame}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
    if not found or len(corners) != 54:
        raise ValueError(f"帧 {frame} 未检出 54 点")
    return image, corners.reshape(-1, 2).astype(np.float32)


def frame_rms(object_points, points, rvec, tvec, matrix, distortion):
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, matrix, distortion)
    residual = projected.reshape(-1, 2) - points
    return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))


def calibrate(object_points, image_points, size, flags):
    rms, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
        [object_points] * len(image_points), image_points, size, None, None,
        flags=flags)
    per_frame = [frame_rms(object_points, image_points[index], rvecs[index],
                           tvecs[index], matrix, distortion)
                 for index in range(len(image_points))]
    return {"rms": float(rms), "matrix": matrix, "distortion": distortion,
            "per_frame": per_frame}


def holdout_rmse(frame, points, model):
    ok, rvec, tvec = cv2.solvePnP(OBJECT_POINTS, points, model["matrix"],
                                  model["distortion"], flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError(f"留出帧 {frame} solvePnP 失败")
    return frame_rms(OBJECT_POINTS, points, rvec, tvec,
                     model["matrix"], model["distortion"])


def read_capture_row(label):
    path = ROOT / "work" / "phone_capture.md"
    if not path.exists():
        return "待补"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(f"| {label} |"):
            return line.strip("|").split("|")[1].strip()
    return "待补"


def main() -> int:
    global OBJECT_POINTS
    OBJECT_POINTS = build_object_points()
    frames = read_selected()
    images = []
    image_points = []
    for frame in frames:
        image, points = detect(frame)
        images.append(image)
        image_points.append(points)
    height, width = images[0].shape[:2]

    calibration_frames = frames[:-HOLDOUT_FRAMES]
    holdout_frames = frames[-HOLDOUT_FRAMES:]
    calibration_points = image_points[:-HOLDOUT_FRAMES]
    size = (width, height)

    models = [
        calibrate(OBJECT_POINTS, calibration_points, size, 0),
        calibrate(OBJECT_POINTS, calibration_points, size, cv2.CALIB_FIX_K3),
    ]
    holdout = []
    for frame, points in zip(holdout_frames, image_points[-HOLDOUT_FRAMES:]):
        holdout.append([holdout_rmse(frame, points, model) for model in models])
    means = [float(np.mean([row[index] for row in holdout])) for index in range(2)]
    chosen_index = 0 if means[0] < means[1] else 1
    chosen = models[chosen_index]
    labels = ("A（flags=0）", "B（CALIB_FIX_K3）")

    print("逐帧重投影 RMS（px）：")
    print("  frame  in_calibration      A          B")
    for position, frame in enumerate(frames):
        if position < len(calibration_frames):
            print(f"  {frame:>5}               1  "
                  f"{models[0]['per_frame'][position]:9.4f}  "
                  f"{models[1]['per_frame'][position]:9.4f}")
    for index, frame in enumerate(holdout_frames):
        print(f"  {frame:>5}               0  "
              f"{holdout[index][0]:9.4f}  {holdout[index][1]:9.4f}")
    for index in range(2):
        print(f"模型 {labels[index]}：整体 RMS {models[index]['rms']:.4f} px，"
              f"留出 RMS " + "，".join(f"{row[index]:.4f}"
                                      for row in holdout) +
              f"，平均 {means[index]:.4f} px")
        print(f"  K：{np.array2string(models[index]['matrix'], precision=6, separator=', ')}")
        print(f"  dist：{np.array2string(models[index]['distortion'].ravel(), precision=8, separator=', ')}")
    print(f"选定模型：{labels[chosen_index]}")
    print(f"square_size_m：{SQUARE:g} m（{SQUARE * 1000:.1f} mm）")

    OUTPUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUTPUT_NPZ, K=chosen["matrix"], dist=chosen["distortion"],
             image_size=np.array([width, height], dtype=np.int32),
             square_size_m=np.float64(SQUARE))

    rows = []
    for position, frame in enumerate(frames):
        if position < len(calibration_frames):
            value = chosen["per_frame"][position]
        else:
            index = position - len(calibration_frames)
            value = holdout_rmse(frame, image_points[position], chosen)
        rows.append([frame, 1 if position < len(calibration_frames) else 0,
                     f"{value:.4f}"])
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "in_calibration", "reprojection_rmse_px"])
        writer.writerows(rows)

    mean_dist = chosen["distortion"].ravel()
    lines = [
        "# 手机标定记录",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 设备型号 | 待补（视频元数据未提供） |",
        f"| 分辨率 | {width}×{height} |",
        f"| 是否变焦 | {read_capture_row('是否变焦')} |",
        f"| 屏幕 50 mm 实测值 | 未实测，按屏幕 1:1 假设 25.0 mm |",
        f"| 换算后的格长 | {SQUARE:.4f} m（{SQUARE * 1000:.1f} mm） |",
        f"| 棋盘显示在屏幕上 | 是（由 t3_make_board.py 生成并显示在屏幕上） |",
        f"| 标定帧数 / 留出帧数 | {len(calibration_frames)} / {len(holdout_frames)} |",
        f"| 整体 RMS（A/B） | {models[0]['rms']:.4f} / {models[1]['rms']:.4f} px |",
        f"| 留出 RMS（A/B，平均） | {means[0]:.4f} / {means[1]:.4f} px |",
        f"| 最终 K | fx={chosen['matrix'][0, 0]:.4f}, fy={chosen['matrix'][1, 1]:.4f}, "
        f"cx={chosen['matrix'][0, 2]:.4f}, cy={chosen['matrix'][1, 2]:.4f} |",
        f"| 最终 dist | {', '.join(f'{value:.8f}' for value in mean_dist)} |",
        f"| 选定模型 | {labels[chosen_index]}（留出平均 RMS "
        f"{means[chosen_index]:.4f} vs {means[1 - chosen_index]:.4f} px） |",
        f"| 限制 | 棋盘未到画面极端角落，畸变仅中场验证 |",
    ]
    CALIB_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已保存：{OUTPUT_NPZ}")
    print(f"已写入：{OUTPUT_CSV}")
    print(f"已写入：{CALIB_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
