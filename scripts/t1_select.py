"""统计任务一棋盘格前 7 秒的姿态与面积，并按最远点采样挑选标定帧。"""

import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lab.inputs import WORK, board_frames

PATTERN = (9, 6)
K0 = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 180.0], [0.0, 0.0, 1.0]])
DIST0 = np.zeros(5)
IMAGE_CENTER = (320.0, 180.0)
WINDOW_COUNT = 6
WINDOW_SIZE = 28
TARGET = 12
MIN_GAP = 5

OBJECT_POINTS = np.zeros((54, 3), np.float32)
OBJECT_POINTS[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)


def measure(gray):
    """返回 (凸包面积, 中心, 倾角)；未检出返回 None。"""
    found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
    if not found or len(corners) != 54:
        return None
    points = corners.reshape(-1, 2)
    hull = cv2.convexHull(points.astype(np.float32))
    area = cv2.contourArea(hull)
    center = points.mean(axis=0)
    ok, rvec, _ = cv2.solvePnP(
        OBJECT_POINTS, corners, K0, DIST0, flags=cv2.SOLVEPNP_IPPE,
    )
    if not ok:
        return area, center, None
    rotation, _ = cv2.Rodrigues(rvec)
    cosine = min(1.0, abs(float(rotation[2, 2])))
    tilt = np.degrees(np.arccos(cosine))
    return area, center, float(tilt)


def quadrant(cx, cy):
    if cx < IMAGE_CENTER[0]:
        return "左上" if cy < IMAGE_CENTER[1] else "左下"
    return "右上" if cy < IMAGE_CENTER[1] else "右下"


def main() -> int:
    frames = []
    for index, time_s, image in board_frames(0, 168):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        try:
            result = measure(gray)
        except cv2.error as error:
            print(f"帧 {index} 处理失败：{error}", file=sys.stderr)
            result = None
        if result is None:
            frames.append({"frame": index, "time_s": time_s, "detected": 0,
                           "hull_area": None, "center": None, "tilt": None})
            continue
        area, center, tilt = result
        frames.append({"frame": index, "time_s": time_s, "detected": 1,
                       "hull_area": area, "center": center, "tilt": tilt})

    detected = [f for f in frames if f["detected"] and f["tilt"] is not None]
    by_frame = {f["frame"]: f for f in detected}
    index_of = {f["frame"]: i for i, f in enumerate(detected)}

    # 特征标准化：log 面积、倾角、中心 x、中心 y，用 168 帧整体均值/标准差。
    raw = np.array([[np.log(f["hull_area"]), f["tilt"], f["center"][0], f["center"][1]]
                    for f in detected], dtype=np.float64)
    features = (raw - raw.mean(axis=0)) / raw.std(axis=0)

    chosen = {}
    fps_count = 0

    def gap_ok(frame):
        return all(abs(frame - other) >= MIN_GAP for other in chosen)

    def distance_to_chosen(frame):
        distances = np.linalg.norm(features - features[index_of[frame]], axis=1)
        return min(distances[index_of[other]] for other in chosen)

    # 步骤 1：6 个时间窗，每窗取面积最大且与已入选帧间隔 ≥5 的帧。
    for window in range(WINDOW_COUNT):
        start = window * WINDOW_SIZE
        stop = (window + 1) * WINDOW_SIZE
        inside = [f for f in detected
                  if start <= f["frame"] < stop and f["frame"] not in chosen
                  and gap_ok(f["frame"])]
        if not inside:
            print(f"时间窗 {window + 1}（{start}–{stop - 1} 帧）跳过：无满足间隔的候选")
            continue
        best = max(inside, key=lambda f: (f["hull_area"], -f["frame"]))
        chosen[best["frame"]] = {"d_min": 0.0, "stage": "window", "rank": 0}

    # 步骤 2：最远点采样补足到 12 帧。
    if not chosen:
        first = max(detected, key=lambda f: (f["hull_area"], -f["frame"]))
        fps_count = 1
        chosen[first["frame"]] = {"d_min": 0.0, "stage": "fps", "rank": fps_count}
        print("时间窗阶段无入选帧，先取全片面积最大帧作为首个最远点")

    while len(chosen) < TARGET:
        pool = [f for f in detected if f["frame"] not in chosen and gap_ok(f["frame"])]
        if not pool:
            print(f"没有满足帧号间隔 ≥{MIN_GAP} 的候选，实际 {len(chosen)}/{TARGET} 帧")
            break
        best_frame, best_distance = None, -1.0
        for candidate in pool:
            distance = distance_to_chosen(candidate["frame"])
            if distance > best_distance or (
                distance == best_distance and best_frame is not None
                and candidate["frame"] < best_frame
            ):
                best_frame, best_distance = candidate["frame"], distance
        fps_count += 1
        chosen[best_frame] = {"d_min": best_distance, "stage": "fps", "rank": fps_count}

    output = WORK / "t1_selection.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    image_area = 640 * 360
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "frame", "time_s", "detected", "hull_area_px2", "area_frac",
            "center_x", "center_y", "tilt_deg", "selected", "reason",
            "d_min", "added_stage",
        ])
        for frame in frames:
            index = frame["frame"]
            area, center, tilt = frame["hull_area"], frame["center"], frame["tilt"]
            reason = ""
            d_min = stage = ""
            if index in chosen:
                info = chosen[index]
                if info["stage"] == "window":
                    reason = f"第 {index // WINDOW_SIZE + 1} 个窗的窗内代表"
                else:
                    reason = f"第 {info['rank']} 个最远点，d_min={info['d_min']:.4f}"
                d_min = f"{info['d_min']:.4f}"
                stage = info["stage"]
            writer.writerow([
                index, f"{frame['time_s']:.3f}", frame["detected"],
                "" if area is None else f"{area:.1f}",
                "" if area is None else f"{area / image_area:.4f}",
                "" if center is None else f"{center[0]:.1f}",
                "" if center is None else f"{center[1]:.1f}",
                "" if tilt is None else f"{tilt:.1f}",
                1 if index in chosen else 0,
                reason, d_min, stage,
            ])

    selected = sorted(chosen)
    print(f"共处理 {len(frames)} 帧，检出 {len(detected)} 帧，未检出 {len(frames) - len(detected)} 帧")
    print(f"入选 {len(selected)} 帧（升序）：{', '.join(str(f) for f in selected) or '无'}")
    for frame in selected:
        info = by_frame[frame]
        detail = chosen[frame]
        print(f"  帧 {frame}：面积 {info['hull_area']:.1f} px²，倾角 {info['tilt']:.1f}°，"
              f"d_min={detail['d_min']:.4f}，{detail['stage']}")

    gaps = [(b - a, a, b) for a, b in zip(selected, selected[1:])]
    if gaps:
        small = min(gaps)
        print(f"最小帧号间隔：{small[0]}（帧 {small[1]} 与帧 {small[2]}）")
    else:
        print("最小帧号间隔：无（不足 2 帧）")

    window_counts = Counter(f // WINDOW_SIZE for f in selected)
    print("时间窗帧数：" + "，".join(
        f"第 {w + 1} 窗 {window_counts.get(w, 0)} 帧" for w in range(WINDOW_COUNT)))

    selected_info = [by_frame[f] for f in selected]
    for label, group in (("入选帧", selected_info), ("全部检出帧", detected)):
        counts = {"左上": 0, "右上": 0, "左下": 0, "右下": 0}
        for info in group:
            counts[quadrant(*info["center"])] += 1
        print(f"棋盘中心分布（{label}）：左上 {counts['左上']}，右上 {counts['右上']}，"
              f"左下 {counts['左下']}，右下 {counts['右下']}")

    areas = [f["hull_area"] for f in selected_info]
    tilts = [f["tilt"] for f in selected_info]
    all_areas = [f["hull_area"] for f in detected]
    all_tilts = [f["tilt"] for f in detected]
    if areas:
        print(f"面积范围（入选帧）：{min(areas):.1f} – {max(areas):.1f} px²")
        print(f"倾角范围（入选帧）：{min(tilts):.1f}° – {max(tilts):.1f}°")
    print(f"面积范围（全部检出帧）：{min(all_areas):.1f} – {max(all_areas):.1f} px²")
    print(f"倾角范围（全部检出帧）：{min(all_tilts):.1f}° – {max(all_tilts):.1f}°")
    print(f"实际帧数：{len(selected)}/{TARGET}")
    print(f"文件内含帧号 180：{'是' if 180 in by_frame else '否'}；"
          f"420：{'是' if 420 in by_frame else '否'}")
    print(f"已保存：{output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
