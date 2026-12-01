"""任务一回放：在棋盘格片段上叠加立方体线框并输出视频。

回放区间由 --start/--stop 决定；固定验收帧的检查由 --check-frames 单独指定
（按**绝对原片帧号**，与回放区间无关，越界自动跳过），两者互不影响。
"""

import argparse
import csv
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lab.inputs import board_frames, load_calibration

PATTERN = (9, 6)
CUBE_CELLS = 2
RMSE_LIMIT = 1.0
ROW_COLS = ((2, 4), (2, 6), (4, 6), (4, 4))  # 左上、右上、右下、左下
BOARD_VIDEO = ROOT / "assets" / "chessboard_104435_preview.mp4"


def build_object_points(square_size):
    points = np.zeros((54, 3), np.float64)
    for row in range(1, 7):
        for column in range(1, 10):
            points[(row - 1) * 9 + (column - 1)] = (
                (column - 5) * square_size, (row - 3.5) * square_size, 0.0,
            )
    return points


def draw_line(image, start, end, color):
    cv2.line(image, tuple(np.round(start).astype(int)), tuple(np.round(end).astype(int)),
             color, 2, cv2.LINE_AA)


def draw_cube(image, base, top):
    """半透明填充底面与顶面，再画两个轮廓和 4 条立柱。"""
    for points, color, alpha in (
        (base, (0, 120, 200), 0.35),
        (top, (0, 220, 255), 0.18),
    ):
        overlay = image.copy()
        cv2.fillConvexPoly(
            overlay, np.round(points).astype(np.int32).reshape(-1, 1, 2), color)
        cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0, image)
    for points in (base, top):
        cv2.polylines(image, [np.round(points).astype(np.int32).reshape(-1, 1, 2)],
                      True, (0, 255, 255), 2, cv2.LINE_AA)
    for position in range(4):
        draw_line(image, base[position], top[position], (255, 255, 0))


def draw_axes(image, rvec, tvec, matrix, distortion, square, sign):
    """从棋盘原点画 X、Y 与朝向相机法向的箭头。"""
    points = np.array([
        [0.0, 0.0, 0.0],
        [2.0 * square, 0.0, 0.0],
        [0.0, 2.0 * square, 0.0],
        [0.0, 0.0, sign * 2.0 * square],
    ], dtype=np.float32)
    projected, _ = cv2.projectPoints(points, rvec, tvec, matrix, distortion)
    projected = projected.reshape(-1, 2)
    origin = tuple(np.round(projected[0]).astype(int))
    for end, color in ((projected[1], (0, 0, 255)),
                       (projected[2], (0, 255, 0)),
                       (projected[3], (255, 0, 0))):
        cv2.arrowedLine(image, origin, tuple(np.round(end).astype(int)),
                        color, 1, cv2.LINE_AA, tipLength=0.25)


def video_frame_count():
    capture = cv2.VideoCapture(str(BOARD_VIDEO))
    try:
        return int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()


def check_frames(source_frames, output_dir, object_points, base_points,
                 matrix, distortion, square_size):
    """验收帧检查：输入是**绝对原片帧号**，与回放区间无关。"""
    total = video_frame_count()
    kept = []
    for source_index in source_frames:
        if 0 <= source_index < total:
            kept.append(source_index)
        else:
            print(f"跳过验收帧 {source_index}：超出原片范围 0–{total - 1}")
    if not kept:
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for source_index in kept:
        _, time_s, image = next(board_frames(source_index, source_index + 1))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
        points = rvec = tvec = rmse = None
        if found and len(corners) == 54:
            points = corners[::-1].reshape(-1, 2).astype(np.float64)
            ok, candidate_rvec, candidate_tvec = cv2.solvePnP(
                object_points, points, matrix, distortion,
                flags=cv2.SOLVEPNP_IPPE,
            )
            if ok:
                rvec, tvec = candidate_rvec, candidate_tvec
                projected, _ = cv2.projectPoints(
                    object_points, rvec, tvec, matrix, distortion)
                rmse = float(np.sqrt(np.mean(np.sum(
                    (projected.reshape(-1, 2) - points) ** 2, axis=1))))

        height, width = image.shape[:2]
        if points is None or tvec is None or rmse is None or rmse > RMSE_LIMIT:
            cv2.rectangle(image, (0, 0), (width - 1, height - 1), (0, 0, 255), 4)
            label = f"NO POSE source={source_index}"
            size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.putText(image, label,
                        ((width - size[0]) // 2, (height + size[1]) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            path = output_dir / f"t1_check_src{source_index:04d}.png"
            cv2.imwrite(str(path), image)
            print(f"验收帧 原片 {source_index}：无效帧，已导出 {path}")
            continue

        rotation, _ = cv2.Rodrigues(rvec)
        dot = float(np.dot(rotation[:, 2], tvec.ravel()))
        sign = 1.0 if dot < 0 else -1.0
        top_points = base_points + np.array(
            [0.0, 0.0, sign * CUBE_CELLS * square_size])
        projected_base, _ = cv2.projectPoints(
            base_points, rvec, tvec, matrix, distortion)
        projected_top, _ = cv2.projectPoints(
            top_points, rvec, tvec, matrix, distortion)
        projected_base = projected_base.reshape(-1, 2)
        projected_top = projected_top.reshape(-1, 2)
        base_area = cv2.contourArea(projected_base.astype(np.float32))
        top_area = cv2.contourArea(projected_top.astype(np.float32))
        distance = float(np.linalg.norm(tvec))

        draw_cube(image, projected_base, projected_top)
        for position, text in enumerate((
            f"source={source_index}",
            f"t={time_s:.3f}s",
            f"dist={distance:.3f} m",
            f"rmse={rmse:.3f} px",
        )):
            cv2.putText(image, text, (8, 22 + 20 * position),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        path = output_dir / f"t1_check_src{source_index:04d}.png"
        cv2.imwrite(str(path), image)
        print(f"验收帧 原片 {source_index}：底面积 {base_area:.2f} px²，"
              f"顶面积 {top_area:.2f} px²，比值 {top_area / base_area:.6f}，"
              f"dist {distance:.3f} m，RMSE {rmse:.3f} px，已导出 {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=168, help="起始原片帧号（含）")
    parser.add_argument("--stop", type=int, default=432, help="结束原片帧号（不含）")
    parser.add_argument("--calib", default="results/t1_calibration.npz")
    parser.add_argument("--out", default="results/t1_replay.mp4")
    parser.add_argument("--check-frames", default="",
                        help="固定验收帧的原片帧号，逗号分隔；留空则不做检查")
    parser.add_argument("--check-dir", default="results",
                        help="验收帧 PNG 输出目录")
    parser.add_argument("--csv", default="",
                        help="逐帧表路径；默认正式区间写 results/，其余区间写视频同目录")
    args = parser.parse_args()

    calibration = load_calibration(args.calib)
    matrix, distortion = calibration.matrix, calibration.distortion
    square_size = calibration.square_size_m
    object_points = build_object_points(square_size)
    base_indices = [(row - 1) * 9 + (column - 1) for row, column in ROW_COLS]
    base_points = object_points[base_indices].copy()

    stream = board_frames(args.start, args.stop)
    try:
        first_item = next(stream)
    except StopIteration:
        print("指定范围内没有帧", file=sys.stderr)
        return 1
    buffered = [first_item]
    fps = 24.0
    try:
        second_item = next(stream)
        buffered.append(second_item)
        delta = second_item[1] - first_item[1]
        if delta > 0:
            fps = round(1.0 / delta)
    except StopIteration:
        pass

    output = Path(args.out)
    default_output = (args.start == 168 and args.stop == 432)
    if not default_output and output == Path("results/t1_replay.mp4"):
        # 换段复跑时默认写到 work/，避免覆盖正式视频
        output = Path("work") / f"t1_replay_{args.start}_{args.stop}.mp4"
        print(f"非正式区间且未指定 --out，改写到 {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    height, width = first_item[2].shape[:2]
    writer = None
    fourcc_used = ""
    for code in ("avc1", "mp4v"):
        candidate = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*code), fps, (width, height))
        if candidate.isOpened():
            writer, fourcc_used = candidate, code
            break
        candidate.release()
    if writer is None:
        print("无法创建视频写入器", file=sys.stderr)
        return 1

    invalid = []
    deviations = []
    distances = []
    signs = set()
    first_dot = first_sign = None
    first_ratio = last_ratio = None
    first_tag = last_tag = ""
    valid_count = 0
    processed = 0
    frame_rows = []

    for replay_index, source_index, time_s, image in (
        (position, item[0], item[1], item[2])
        for position, item in enumerate(itertools.chain(buffered, stream))
    ):
        processed += 1
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
        points = rvec = tvec = rmse = None
        if found and len(corners) == 54:
            points = corners[::-1].reshape(-1, 2).astype(np.float64)
            ok, candidate_rvec, candidate_tvec = cv2.solvePnP(
                object_points, points, matrix, distortion,
                flags=cv2.SOLVEPNP_IPPE,
            )
            if ok:
                rvec, tvec = candidate_rvec, candidate_tvec
                projected, _ = cv2.projectPoints(
                    object_points, rvec, tvec, matrix, distortion)
                residual = projected.reshape(-1, 2) - points
                rmse = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))

        if points is None or tvec is None or rmse is None or rmse > RMSE_LIMIT:
            invalid.append(replay_index)
            frame_rows.append([replay_index, source_index, f"{time_s:.3f}", 0,
                               "", "", ""])
            cv2.rectangle(image, (0, 0), (width - 1, height - 1), (0, 0, 255), 4)
            label = f"NO POSE frame={replay_index}"
            size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.putText(image, label,
                        ((width - size[0]) // 2, (height + size[1]) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            writer.write(image)
            continue

        valid_count += 1
        rotation, _ = cv2.Rodrigues(rvec)
        z_axis = rotation[:, 2]
        dot = float(np.dot(z_axis, tvec.ravel()))
        sign = 1.0 if dot < 0 else -1.0
        signs.add(sign)
        if first_dot is None:
            first_dot, first_sign = dot, sign
            print(f"首帧 sign={int(sign):+d}，dot(R[:,2], t)={dot:.6f}")

        top_points = base_points + np.array([0.0, 0.0, sign * CUBE_CELLS * square_size])
        projected_base, _ = cv2.projectPoints(
            base_points, rvec, tvec, matrix, distortion)
        projected_top, _ = cv2.projectPoints(
            top_points, rvec, tvec, matrix, distortion)
        projected_base = projected_base.reshape(-1, 2)
        projected_top = projected_top.reshape(-1, 2)

        draw_cube(image, projected_base, projected_top)

        distance = float(np.linalg.norm(tvec))
        depth = float(tvec.ravel()[2])
        distances.append(distance)
        frame_rows.append([replay_index, source_index, f"{time_s:.3f}", 1,
                           f"{rmse:.6f}", f"{depth:.6f}", f"{distance:.6f}"])
        for position in range(4):
            deviations.append(float(np.linalg.norm(
                projected_base[position] - points[base_indices[position]])))
        base_area = cv2.contourArea(projected_base.astype(np.float32))
        top_area = cv2.contourArea(projected_top.astype(np.float32))
        ratio = top_area / base_area
        tag = f"回放 {replay_index} / 原片 {source_index}"
        if first_ratio is None:
            first_ratio, first_tag = ratio, tag
        last_ratio, last_tag = ratio, tag

        lines = (
            f"replay={replay_index} source={source_index}",
            f"t={time_s:.3f}s",
            f"dist={distance:.3f} m",
            f"rmse={rmse:.3f} px",
        )
        for position, text in enumerate(lines):
            cv2.putText(image, text, (8, 22 + 20 * position),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        draw_axes(image, rvec, tvec, matrix, distortion, square_size, sign)
        writer.write(image)

    writer.release()

    if args.csv:
        frames_output = Path(args.csv)
    elif args.start == 168 and args.stop == 432:
        frames_output = ROOT / "results" / "t1_replay_frames.csv"
    else:
        frames_output = output.with_name(f"{output.stem}_frames.csv")
    with frames_output.open("w", newline="", encoding="utf-8") as file:
        table = csv.writer(file)
        table.writerow([
            "play_frame", "source_frame", "time_s", "valid",
            "reprojection_rmse_px", "optical_depth_m", "straight_distance_m",
        ])
        table.writerows(frame_rows)
    print(f"逐帧表：{frames_output}（{len(frame_rows) + 1} 行含表头）")

    print(f"视频：{output.resolve()}（fourcc={fourcc_used}，fps={fps}）")
    print(f"处理帧数：{processed}")
    print(f"有效帧数：{valid_count}")
    print(f"无效帧（回放帧号）：{invalid if invalid else '无'}")
    if deviations:
        print(f"底面四角像素偏差：max={max(deviations):.4f} px，"
              f"median={float(np.median(deviations)):.4f} px（共 {len(deviations)} 个点值）")
    else:
        print("底面四角像素偏差：无有效帧")
    if first_ratio is not None:
        print(f"顶/底投影面积比：首帧（{first_tag}）={first_ratio:.4f}；"
              f"末帧（{last_tag}）={last_ratio:.4f}")
        print(f"直线距离：min={min(distances):.3f} m，max={max(distances):.3f} m")
        print(f"sign 取值：{sorted(int(value) for value in signs)}；"
              f"首帧 sign={int(first_sign):+d}，dot={first_dot:.6f}")
    else:
        print("无有效帧，面积比与距离不可用")

    if args.check_frames.strip():
        wanted = [int(item) for item in args.check_frames.split(",") if item.strip()]
        check_frames(wanted, ROOT / args.check_dir, object_points, base_points,
                     matrix, distortion, square_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
