"""任务一 180/420 两帧的位姿测量、结果表与截图。"""

import csv
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lab.inputs import board_frames, load_calibration
from t1_replay import (CUBE_CELLS, PATTERN, build_object_points, draw_axes,
                       draw_cube)

FRAMES = (180, 420)
REPLAY_START = 168
OUTPUT_CSV = ROOT / "results" / "t1_measurements.csv"


def pose(frame_index, object_points, matrix, distortion):
    _, time_s, image = next(board_frames(frame_index, frame_index + 1))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
    if not found or len(corners) != 54:
        raise ValueError(f"帧 {frame_index} 未检出 54 点")
    points = corners[::-1].reshape(-1, 2).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        object_points, points, matrix, distortion, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError(f"帧 {frame_index} solvePnP 失败")
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, matrix, distortion)
    rmse = float(np.sqrt(np.mean(np.sum(
        (projected.reshape(-1, 2) - points) ** 2, axis=1))))
    return time_s, image, points, rvec, tvec, rmse, projected


def compose_zoom(image, annotated, projected_base, projected_top):
    """左侧原图 + 右侧立方体区域 120×120 裁切 4× 放大（画布高 360）。"""
    height, width = image.shape[:2]
    cube = np.vstack([projected_base, projected_top])
    center_x, center_y = np.round(cube.mean(axis=0)).astype(int)
    left = min(max(center_x - 60, 0), width - 120)
    top = min(max(center_y - 60, 0), height - 120)
    crop = annotated[top:top + 120, left:left + 120]
    zoom = cv2.resize(crop, (480, 480), interpolation=cv2.INTER_NEAREST)
    zoom = zoom[60:420]  # 4× 放大后取中间 360 行
    canvas = np.zeros((height, width + 480, 3), np.uint8)
    canvas[:, :width] = image
    canvas[:, width:] = zoom
    return canvas


def main() -> int:
    calibration = load_calibration(ROOT / "results" / "t1_calibration.npz")
    matrix, distortion = calibration.matrix, calibration.distortion
    square_size = calibration.square_size_m
    object_points = build_object_points(square_size)
    base_indices = [(row - 1) * 9 + (column - 1)
                    for row, column in ((2, 4), (2, 6), (4, 6), (4, 4))]
    base_points = object_points[base_indices].copy()

    rows = []
    alt_row = None
    for frame_index in FRAMES:
        time_s, image, points, rvec, tvec, rmse, projected = pose(
            frame_index, object_points, matrix, distortion)
        t = tvec.ravel()
        depth = float(t[2])
        straight = float(np.linalg.norm(t))
        lateral = float(np.hypot(t[0], t[1]))
        difference = straight - depth
        ratio = difference / (lateral ** 2 / (2.0 * depth))

        print(f"源帧 {frame_index}（t={time_s:.3f} s）：")
        print(f"  t=({t[0]:.6f}, {t[1]:.6f}, {t[2]:.6f}) m")
        print(f"  Z={depth:.6f} m，‖t‖={straight:.6f} m，差值={difference:.6f} m，"
              f"横向偏移={lateral:.6f} m，RMSE={rmse:.4f} px")
        print(f"  差值/(横向偏移^2/(2Z)) = {ratio:.6f}")

        rotation, _ = cv2.Rodrigues(rvec)
        dot = float(np.dot(rotation[:, 2], t))
        sign = 1.0 if dot < 0 else -1.0
        top_points = base_points + np.array(
            [0.0, 0.0, sign * CUBE_CELLS * square_size])
        projected_base, _ = cv2.projectPoints(
            base_points, rvec, tvec, matrix, distortion)
        projected_top, _ = cv2.projectPoints(
            top_points, rvec, tvec, matrix, distortion)
        projected_base = projected_base.reshape(-1, 2)
        projected_top = projected_top.reshape(-1, 2)

        annotated = image.copy()
        draw_cube(annotated, projected_base, projected_top)
        for position, text in enumerate((
            f"replay={frame_index - REPLAY_START} source={frame_index}",
            f"t={time_s:.3f}s",
            f"dist={straight:.3f} m",
            f"rmse={rmse:.3f} px",
        )):
            cv2.putText(annotated, text, (8, 22 + 20 * position),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        draw_axes(annotated, rvec, tvec, matrix, distortion, square_size, sign)

        frame_path = ROOT / "results" / f"t1_frame_{frame_index}.png"
        if frame_path.exists():
            print(f"  未覆盖：{frame_path}")
        else:
            cv2.imwrite(str(frame_path), annotated)
            print(f"  已导出：{frame_path}")

        zoom_path = ROOT / "results" / f"t1_zoom_{frame_index}.png"
        if zoom_path.exists():
            print(f"  未覆盖：{zoom_path}")
        else:
            cv2.imwrite(
                str(zoom_path),
                compose_zoom(image, annotated, projected_base, projected_top))
            print(f"  已导出：{zoom_path}")

        rows.append([
            frame_index, f"{time_s:g}", f"{square_size * 1000:g}",
            f"{depth:.6f}", f"{straight:.6f}", f"{difference:.6f}", f"{rmse:.6f}",
        ])

        if frame_index == 420:
            square_alt = square_size * 2.0
            object_points_alt = build_object_points(square_alt)
            base_points_alt = object_points_alt[base_indices].copy()
            ok, rvec_alt, tvec_alt = cv2.solvePnP(
                object_points_alt, points, matrix, distortion,
                flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                raise ValueError("40mm 版本 solvePnP 失败")
            t_alt = tvec_alt.ravel()
            depth_alt = float(t_alt[2])
            straight_alt = float(np.linalg.norm(t_alt))
            difference_alt = straight_alt - depth_alt
            projected_alt, _ = cv2.projectPoints(
                object_points_alt, rvec_alt, tvec_alt, matrix, distortion)
            rmse_alt = float(np.sqrt(np.mean(np.sum(
                (projected_alt.reshape(-1, 2) - points) ** 2, axis=1))))
            max_pixel_diff = float(np.max(np.abs(
                projected_alt.reshape(-1, 2) - projected.reshape(-1, 2))))

            print("40mm 对照（复用同一 54 点像素坐标，不重新检测）：")
            print("  项    | 20mm      | 40mm      | 比值")
            print(f"  Z     | {depth:9.6f} | {depth_alt:9.6f} | "
                  f"{depth_alt / depth:.6f}")
            print(f"  ‖t‖   | {straight:9.6f} | {straight_alt:9.6f} | "
                  f"{straight_alt / straight:.6f}")
            print(f"  Δ     | {difference:9.6f} | {difference_alt:9.6f} | "
                  f"{difference_alt / difference:.6f}")
            print(f"  RMSE  | {rmse:9.6f} | {rmse_alt:9.6f} |")
            print(f"  54 点最大像素差：{max_pixel_diff:.9f} px")

            rotation_alt, _ = cv2.Rodrigues(rvec_alt)
            dot_alt = float(np.dot(rotation_alt[:, 2], t_alt))
            sign_alt = 1.0 if dot_alt < 0 else -1.0
            top_alt = base_points_alt + np.array(
                [0.0, 0.0, sign_alt * CUBE_CELLS * square_alt])
            projected_base_alt, _ = cv2.projectPoints(
                base_points_alt, rvec_alt, tvec_alt, matrix, distortion)
            projected_top_alt, _ = cv2.projectPoints(
                top_alt, rvec_alt, tvec_alt, matrix, distortion)
            projected_base_alt = projected_base_alt.reshape(-1, 2)
            projected_top_alt = projected_top_alt.reshape(-1, 2)

            annotated_alt = image.copy()
            draw_cube(annotated_alt, projected_base_alt, projected_top_alt)
            for position, text in enumerate((
                f"replay={frame_index - REPLAY_START} source={frame_index}",
                f"t={time_s:.3f}s",
                f"dist={straight_alt:.3f} m",
                f"rmse={rmse_alt:.3f} px",
            )):
                cv2.putText(annotated_alt, text, (8, 22 + 20 * position),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
                            cv2.LINE_AA)
            draw_axes(annotated_alt, rvec_alt, tvec_alt, matrix, distortion,
                      square_alt, sign_alt)
            alt_path = ROOT / "results" / "t1_zoom_420_40mm.png"
            cv2.imwrite(
                str(alt_path),
                compose_zoom(annotated_alt, annotated_alt,
                             projected_base_alt, projected_top_alt))
            print(f"  已导出：{alt_path}")

            reference_path = ROOT / "results" / "t1_zoom_420.png"
            new_image = cv2.imread(str(alt_path))
            reference_image = cv2.imread(str(reference_path))
            panel_diff = int(np.abs(
                new_image[:, 640:].astype(np.int32)
                - reference_image[:, 640:].astype(np.int32)).max())
            text_diff = int(np.any(
                new_image[:80, :640] != reference_image[:80, :640], axis=2).sum())
            print(f"  自检：新图 md5 {hashlib.md5(alt_path.read_bytes()).hexdigest()}")
            print(f"        20mm 图 md5 "
                  f"{hashlib.md5(reference_path.read_bytes()).hexdigest()}")
            print(f"        右面板（x>=640）逐像素最大差：{panel_diff}")
            print(f"        左面板文字区（x<640, y<80）差异像素数：{text_diff}")

            alt_row = [
                420, f"{time_s:g}", f"{square_alt * 1000:g}",
                f"{depth_alt:.6f}", f"{straight_alt:.6f}",
                f"{difference_alt:.6f}", f"{rmse_alt:.6f}",
            ]

    header = [
        "source_frame", "time_s", "square_size_mm", "optical_depth_m",
        "straight_distance_m", "distance_minus_depth_m", "reprojection_rmse_px",
    ]
    if not OUTPUT_CSV.exists():
        with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
        print(f"已写入：{OUTPUT_CSV}")
    with OUTPUT_CSV.open(encoding="utf-8", newline="") as file:
        existing = list(csv.reader(file))
    if any(row[:3] == ["420", f"{time_s:g}", "40"] for row in existing[1:]):
        print(f"已存在 40mm 行，未追加：{OUTPUT_CSV}")
    else:
        with OUTPUT_CSV.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(alt_row)
        print(f"已追加：{OUTPUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
