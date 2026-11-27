"""任务一（2/3）：按自求相机参数做原片 168–431 帧的立方体回放与测距。

用法：
    python3 scripts/task1_replay.py
    python3 scripts/task1_replay.py --start 168 --stop 432 --calib work/task1_calibration_fixk3.npz
    python3 scripts/task1_replay.py --start 200 --stop 260 --out work/segment.mp4

起止帧号都按原片计（含 start，不含 stop）；输出视频里的帧号从 0 开始重新计数。
读取素材统一走仓库提供的 `lab.inputs`，便于验收换片段复跑。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lab.inputs import board_frames, load_calibration  # noqa: E402

import labkit as lk  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="任务一：立方体回放与测距")
    parser.add_argument("--start", type=int, default=lk.PLAY_START)
    parser.add_argument("--stop", type=int, default=lk.PLAY_STOP)
    parser.add_argument("--calib", type=str, default="results/task1_calibration.npz")
    parser.add_argument("--out", type=str, default="results/task1_replay.mp4")
    parser.add_argument("--csv", type=str, default="results/task1_replay_frames.csv")
    parser.add_argument("--square", type=float, default=None,
                        help="格长（米）；默认取标定文件里的 square_size_m")
    parser.add_argument("--rmse-limit", type=float, default=lk.RMSE_LIMIT_PX)
    parser.add_argument("--snap", type=str, default="",
                        help="额外导出这些原片帧的 PNG，逗号分隔")
    parser.add_argument("--snap-dir", type=str, default="results")
    args = parser.parse_args()

    calib_path = lk.ROOT / args.calib
    calib = load_calibration(calib_path)
    square = args.square if args.square is not None else calib.square_size_m
    K, dist = calib.matrix, calib.distortion
    objp = lk.object_points(square)

    print(f"标定文件：{calib_path.relative_to(lk.ROOT)}")
    print(f"格长 {square * 1000:.1f} mm，图像 {calib.image_size[0]}×{calib.image_size[1]}")
    print(f"回放区间 原片 {args.start}-{args.stop - 1}（play 帧号从 0 开始）")

    snaps = {int(x) for x in args.snap.split(",") if x.strip()}
    snap_dir = lk.ROOT / args.snap_dir

    out_path = lk.ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = lk.ROOT / args.csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    rows: list[list] = []
    invalid: list[int] = []
    play_index = -1
    for source_index, time_s, frame in board_frames(args.start, args.stop):
        play_index += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        points = lk.detect(gray)
        pose = None if points is None else lk.solve_pose(points, objp, K, dist)
        if pose is not None and pose.rmse_px > args.rmse_limit:
            pose = None

        if pose is None:
            lk.draw_invalid(frame, play_index, source_index)
            invalid.append(play_index)
            rows.append([play_index, source_index, f"{time_s:.3f}", 0, "", "", "", ""])
        else:
            sign = lk.cube_sign(pose.rvec, pose.tvec)
            lk.draw_cube(frame, pose, K, dist, square, sign)
            lk.draw_axes(frame, pose, K, dist, square, sign)
            lk.draw_overlay(frame, [
                f"src {source_index}  play {play_index}  t={time_s:5.2f}s",
                f"straight distance {pose.distance_m:.3f} m",
                f"optical depth {pose.depth_m:.3f} m   RMSE {pose.rmse_px:.3f} px",
            ])
            rows.append([play_index, source_index, f"{time_s:.3f}", 1,
                         f"{pose.rmse_px:.4f}", f"{pose.depth_m:.4f}",
                         f"{pose.distance_m:.4f}", f"{pose.lateral_m:.4f}"])

        if snap_dir and source_index in snaps:
            snap_dir.mkdir(parents=True, exist_ok=True)
            path = snap_dir / f"task1_frame_{source_index}.png"
            cv2.imwrite(str(path), frame)
            print(f"  截图：{path.relative_to(lk.ROOT)}")

        if writer is None:
            height, width = frame.shape[:2]
            writer = _open_writer(out_path, width, height)
        writer.write(frame)

    if writer is not None:
        writer.release()

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        csv_writer = csv.writer(handle)
        csv_writer.writerow(["play_frame", "source_frame", "time_s", "valid",
                             "reprojection_rmse_px", "optical_depth_m",
                             "straight_distance_m", "lateral_offset_m"])
        csv_writer.writerows(rows)

    total = len(rows)
    print(f"\n共处理 {total} 帧，有效 {total - len(invalid)} 帧，无效 {len(invalid)} 帧")
    if invalid:
        print("无效帧（play 帧号）：", _ranges(invalid))
    valid = [r for r in rows if r[3] == 1]
    if valid:
        values = [float(r[6]) for r in valid]
        depths = [float(r[5]) for r in valid]
        rmses = [float(r[4]) for r in valid]
        print(f"直线距离 {min(values):.3f}-{max(values):.3f} m，"
              f"光轴深度 {min(depths):.3f}-{max(depths):.3f} m")
        print(f"重投影 RMSE 均值 {np.mean(rmses):.4f} px，最大 {max(rmses):.4f} px")
    print(f"视频：{out_path.relative_to(lk.ROOT)}")
    print(f"逐帧表：{csv_path.relative_to(lk.ROOT)}")


def _open_writer(path: Path, width: int, height: int) -> cv2.VideoWriter:
    """优先 H.264（浏览器可直接播放），不可用时退回 mp4v。"""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec),
                                 lk.FPS, (width, height))
        if writer.isOpened():
            print(f"视频编码：{codec}")
            return writer
        writer.release()
    raise SystemExit("无法创建视频写入器")


def _ranges(values: list[int]) -> str:
    if not values:
        return "-"
    out, start, prev = [], values[0], values[0]
    for v in values[1:]:
        if v == prev + 1:
            prev = v
            continue
        out.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = v
    out.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(out)


if __name__ == "__main__":
    main()
