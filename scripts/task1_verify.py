"""任务一（3/3）：验收帧核对 —— 两种距离、重投影、尺度对照与放大截图。

用法：
    python3 scripts/task1_verify.py
    python3 scripts/task1_verify.py --calib work/task1_calibration_fixk3.npz --zoom 4

做四件事：
1. 在 7.5 s(180) 与 17.5 s(420) 两帧解 PnP，列出光轴深度、直线距离、差值、RMSE；
2. 核对立方体底面是否落在第 2、4 行 × 第 4、6 列这四个内角点上（逐点像素偏差）；
3. 判断立方体长在棋盘可见侧（顶面投影面积应大于底面）；
4. 17.5 s 帧再做一次“只改格长为 40 mm”的对照，并导出 4 倍放大截图。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lab.inputs import board_frames, load_calibration  # noqa: E402

import labkit as lk  # noqa: E402


def grab(index: int):
    for source_index, time_s, frame in board_frames(index, index + 1):
        return source_index, time_s, frame
    raise SystemExit(f"取不到第 {index} 帧")


def analyse(frame, K, dist, square: float, label: str, frame_no=(0, 0.0)) -> dict:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    points = lk.detect(gray)
    if points is None:
        raise SystemExit(f"{label}: 角点检测失败")
    objp = lk.object_points(square)
    pose = lk.solve_pose(points, objp, K, dist)
    if pose is None:
        raise SystemExit(f"{label}: PnP 失败")

    sign = lk.cube_sign(pose.rvec, pose.tvec)
    base, top = lk.cube_points(square, sign)
    base_px = lk.project(base, pose, K, dist)
    top_px = lk.project(top, pose, K, dist)

    # 底面四点应与第 2、4 行 × 第 4、6 列四个检测角点重合
    targets = [lk.board_index(r, c) for r in lk.CUBE_ROWS for c in lk.CUBE_COLS]
    deviation = [float(np.linalg.norm(base_px[i] - pose.points[t]))
                 for i, t in enumerate([targets[0], targets[1], targets[3], targets[2]])]

    base_area = abs(cv2.contourArea(base_px.astype(np.float32)))
    top_area = abs(cv2.contourArea(top_px.astype(np.float32)))
    dot = lk.visible_side_sign(pose.rvec, pose.tvec)

    return {
        "label": label,
        "source_frame": int(frame_no[0]),
        "time_s": float(frame_no[1]),
        "square_mm": square * 1000.0,
        "depth_m": pose.depth_m,
        "distance_m": pose.distance_m,
        "diff_mm": (pose.distance_m - pose.depth_m) * 1000.0,
        "lateral_mm": pose.lateral_m * 1000.0,
        "rmse_px": pose.rmse_px,
        "cube_sign": sign,
        "visible_dot": dot,
        "base_corner_max_dev_px": max(deviation),
        "base_area_px2": base_area,
        "top_area_px2": top_area,
        "top_is_nearer": top_area > base_area,
        "points": pose.points,
        "pose": pose,
        "objp": objp,
        "base_px": base_px,
        "top_px": top_px,
    }


def write_measurements(rows: list[dict]) -> Path:
    """按模板列写 results/task1_measurements.csv。"""
    import csv

    path = lk.ROOT / "results" / "task1_measurements.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_frame", "time_s", "square_size_mm", "optical_depth_m",
                         "straight_distance_m", "distance_minus_depth_m",
                         "reprojection_rmse_px"])
        for info in rows:
            writer.writerow([
                info["source_frame"],
                f"{info['time_s']:.3f}",
                f"{info['square_mm']:.1f}",
                f"{info['depth_m']:.4f}",
                f"{info['distance_m']:.4f}",
                f"{info['diff_mm'] / 1000.0:.4f}",
                f"{info['rmse_px']:.4f}",
            ])
    return path


def annotate(frame, info: dict, K, dist, square: float, zoom: int) -> np.ndarray:
    vis = frame.copy()
    pose = info["pose"]
    lk.draw_cube(vis, pose, K, dist, square, info["cube_sign"])
    lk.draw_axes(vis, pose, K, dist, square, info["cube_sign"])
    lk.draw_overlay(vis, [
        f"{info['label']}",
        f"optical depth {info['depth_m']:.4f} m",
        f"straight distance {info['distance_m']:.4f} m",
        f"difference {info['diff_mm']:.1f} mm   RMSE {info['rmse_px']:.3f} px",
    ])
    if zoom <= 1:
        return vis
    base_px = info["base_px"]
    center = base_px.mean(axis=0)
    half = 60
    x0 = int(np.clip(center[0] - half, 0, frame.shape[1] - 2 * half))
    y0 = int(np.clip(center[1] - half, 0, frame.shape[0] - 2 * half))
    crop = vis[y0:y0 + 2 * half, x0:x0 + 2 * half]
    big = cv2.resize(crop, (vis.shape[0], vis.shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.hstack([vis, np.full((vis.shape[0], 8, 3), 255, np.uint8), big])


def main() -> None:
    parser = argparse.ArgumentParser(description="任务一：验收帧核对")
    parser.add_argument("--calib", type=str, default="results/task1_calibration.npz")
    parser.add_argument("--zoom", type=int, default=4)
    args = parser.parse_args()

    calib = load_calibration(lk.ROOT / args.calib)
    K, dist = calib.matrix, calib.distortion
    square = calib.square_size_m
    outdir = lk.ROOT / "results"
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, square_used, tag in (
        (180, square, "7.5 s / 20 mm"),
        (420, square, "17.5 s / 20 mm"),
        (420, 2 * square, "17.5 s / 40 mm 尺度对照"),
    ):
        source_index, time_s, frame = grab(index)
        info = analyse(frame, K, dist, square_used, tag, (source_index, time_s))
        rows.append(info)
        print(f"\n=== {tag}（原片 {source_index} 帧，t={time_s:.3f}s）===")
        print(f"  光轴深度 Z        = {info['depth_m']:.4f} m")
        print(f"  直线距离 |t|      = {info['distance_m']:.4f} m")
        print(f"  两者差值          = {info['diff_mm']:.1f} mm")
        print(f"  横向偏移 sqrt(x²+y²) = {info['lateral_mm']:.1f} mm")
        print(f"  重投影 RMSE       = {info['rmse_px']:.4f} px")
        print(f"  底面四角偏差 max  = {info['base_corner_max_dev_px']:.3f} px")
        print(f"  立方体朝向 sign   = {info['cube_sign']:+.0f}"
              f"（Rz·t = {info['visible_dot']:+.3f}）")
        print(f"  底面/顶面投影面积 = {info['base_area_px2']:.1f} / "
              f"{info['top_area_px2']:.1f} px² -> 顶面更近: {info['top_is_nearer']}")
        vis = annotate(frame, info, K, dist, square_used, args.zoom)
        path = outdir / f"task1_verify_{index}{'_40mm' if square_used != square else ''}.png"
        cv2.imwrite(str(path), vis)
        print(f"  截图 -> {path.relative_to(lk.ROOT)}")

    csv_path = write_measurements(rows)
    print(f"\n结果表 -> {csv_path.relative_to(lk.ROOT)}")

    print("\n=== 尺度对照（同一帧 420，只把格长 20 mm 改成 40 mm）===")
    a, b = rows[1], rows[2]
    print(f"  深度 {a['depth_m']:.4f} -> {b['depth_m']:.4f} m（比值 {b['depth_m'] / a['depth_m']:.4f}）")
    print(f"  距离 {a['distance_m']:.4f} -> {b['distance_m']:.4f} m"
          f"（比值 {b['distance_m'] / a['distance_m']:.4f}）")
    print(f"  RMSE {a['rmse_px']:.4f} -> {b['rmse_px']:.4f} px"
          f"（差 {abs(b['rmse_px'] - a['rmse_px']):.5f} px）")
    print("  说明：像素角点、内参、畸变完全没变，只是把实物格长按 2 倍填进去，"
          "回投仍然重合，说明重投影检查不了米制尺度。")


if __name__ == "__main__":
    main()
