"""抽帧、核查并选出手机视频的标定帧。"""

import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "work" / "calib_phone" / "VID_20261128_123243.mp4"
BASE = VIDEO.parent
CAND_DIR = BASE / "cand"
FRAME_DIR = BASE / "frames"
CAND_CSV = BASE / "cand.csv"
SELECTED_CSV = BASE / "selected.csv"
CAPTURE_MD = ROOT / "work" / "phone_capture.md"

PATTERN = (9, 6)
STEP = 3
MIN_GAP = 9
MAX_PER_BIN = 3
TARGET = 18
CAP = 20


def build_object_points():
    points = np.zeros((54, 3), np.float64)
    for row in range(1, 7):
        for column in range(1, 10):
            points[(row - 1) * 9 + (column - 1)] = (column - 1, row - 1, 0.0)
    return points


def camera_guess(width, height):
    focal = 1.3 * width
    return np.array([[focal, 0.0, width / 2.0],
                     [0.0, focal, height / 2.0],
                     [0.0, 0.0, 1.0]])


def measure(frame, gray, object_points, matrix):
    found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
    if not found or len(corners) != 54:
        return None
    points = corners[::-1].reshape(-1, 2).astype(np.float64)
    hull = cv2.convexHull(points.astype(np.float32))
    area = float(cv2.contourArea(hull))
    center = points.mean(axis=0)
    x, y, width, height = cv2.boundingRect(points.astype(np.int32))
    x = max(x, 0)
    y = max(y, 0)
    roi = cv2.Laplacian(gray, cv2.CV_64F)[y:y + height, x:x + width]
    sharp = float(roi.var())
    ok, rvec, _ = cv2.solvePnP(object_points, points, matrix, np.zeros(5),
                               flags=cv2.SOLVEPNP_IPPE)
    tilt = None
    if ok:
        rotation, _ = cv2.Rodrigues(rvec)
        tilt = float(np.degrees(np.arccos(min(1.0, abs(float(rotation[2, 2]))))))
    return {
        "frame": frame, "area": area, "sharp": sharp,
        "center": (float(center[0]), float(center[1])), "tilt": tilt,
        "image": None,
    }


def quadrant(center, width, height):
    left = center[0] < width / 2.0
    top = center[1] < height / 2.0
    return "左上" if left and top else "右上" if top else "左下" if left else "右下"


def main() -> int:
    video = cv2.VideoCapture(str(VIDEO))
    if not video.isOpened():
        print(f"无法打开视频 {VIDEO}", file=sys.stderr)
        return 1
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(video.get(cv2.CAP_PROP_FPS))
    reported = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"分辨率：{width}×{height}，fps：{fps:.3f}，"
          f"帧数：{reported}，时长：{reported / fps:.3f} s")

    object_points = build_object_points()
    matrix = camera_guess(width, height)
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    candidates = []
    read = 0
    while True:
        ok, image = video.read()
        if not ok:
            break
        if read % STEP != 0:
            read += 1
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result = measure(read, gray, object_points, matrix)
        row = {"frame": read, "time_s": read / fps, "detected": 0,
               "area": None, "sharp": None, "center": None, "tilt": None}
        if result is not None:
            row.update({"detected": 1, "area": result["area"],
                        "sharp": result["sharp"], "center": result["center"],
                        "tilt": result["tilt"]})
            cv2.imwrite(str(CAND_DIR / f"f{read:06d}.png"), image)
        candidates.append(row)
        read += 1
    video.release()
    print(f"实读帧数：{read}，候选（每 {STEP} 帧）：{len(candidates)}")

    with CAND_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "time_s", "detected", "hull_area", "sharp",
                         "center_x", "center_y", "tilt_deg"])
        for row in candidates:
            center = row["center"]
            writer.writerow([
                row["frame"], f"{row['time_s']:.6f}", row["detected"],
                "" if row["area"] is None else f"{row['area']:.1f}",
                "" if row["sharp"] is None else f"{row['sharp']:.2f}",
                "" if center is None else f"{center[0]:.2f}",
                "" if center is None else f"{center[1]:.2f}",
                "" if row["tilt"] is None else f"{row['tilt']:.2f}",
            ])

    detected = [row for row in candidates if row["detected"] == 1]
    print(f"检出张数：{len(detected)}")
    if detected:
        areas = [row["area"] for row in detected]
        smallest = min(detected, key=lambda row: row["area"])
        largest = max(detected, key=lambda row: row["area"])
        print(f"面积最小：{smallest['area']:.1f} px²（帧 {smallest['frame']}），"
              f"最大：{largest['area']:.1f} px²（帧 {largest['frame']}）")

    if not detected:
        print("没有可用候选，跳过选帧")
        return 0

    # 选帧：四象限 × 面积三档 × 倾角三档
    area_values = np.array([row["area"] for row in detected])
    low, high = np.percentile(area_values, [100.0 / 3.0, 200.0 / 3.0])

    def area_tier(area):
        if area < low:
            return "小"
        if area < high:
            return "中"
        return "大"

    def tilt_tier(tilt):
        if tilt < 15:
            return "<15"
        if tilt <= 30:
            return "15-30"
        return ">30"

    for row in detected:
        row["bin"] = (f"{quadrant(row['center'], width, height)}/"
                      f"{area_tier(row['area'])}/{tilt_tier(row['tilt'])}")

    chosen = {}
    bin_count = Counter()

    def gap_ok(frame):
        return all(abs(frame - other) >= MIN_GAP for other in chosen)

    def try_add(row):
        if row["frame"] in chosen or bin_count[row["bin"]] >= MAX_PER_BIN:
            return False
        if not gap_ok(row["frame"]):
            return False
        chosen[row["frame"]] = row
        bin_count[row["bin"]] += 1
        return True

    bins = {}
    for row in detected:
        bins.setdefault(row["bin"], []).append(row)
    for key in bins:
        bins[key].sort(key=lambda row: row["sharp"], reverse=True)
    for key in sorted(bins, key=lambda item: bins[item][0]["sharp"], reverse=True):
        for row in bins[key]:
            if try_add(row):
                break

    remaining = sorted((row for row in detected if row["frame"] not in chosen),
                       key=lambda row: row["sharp"], reverse=True)
    for row in remaining:
        if len(chosen) >= TARGET:
            break
        try_add(row)

    if len(chosen) > CAP:
        removable = []
        for key in bins:
            members = [row for row in chosen.values() if row["bin"] == key]
            if len(members) == 2:
                removable.append(min(members, key=lambda row: row["sharp"]))
        removable.sort(key=lambda row: row["sharp"])
        for row in removable:
            if len(chosen) <= CAP:
                break
            chosen.pop(row["frame"])

    selected = [chosen[frame] for frame in sorted(chosen)]
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    for row in selected:
        source = CAND_DIR / f"f{row['frame']:06d}.png"
        shutil.copyfile(source, FRAME_DIR / source.name)

    with SELECTED_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "time_s", "hull_area", "sharp", "tilt_deg",
                         "center_x", "center_y", "bin"])
        for row in selected:
            writer.writerow([
                row["frame"], f"{row['time_s']:.6f}", f"{row['area']:.1f}",
                f"{row['sharp']:.2f}", f"{row['tilt']:.2f}",
                f"{row['center'][0]:.2f}", f"{row['center'][1]:.2f}", row["bin"],
            ])

    frames = [row["frame"] for row in selected]
    gaps = [b - a for a, b in zip(frames, frames[1:])]
    print(f"入选 {len(selected)} 帧：{', '.join(str(f) for f in frames)}")
    print(f"最小帧号间隔：{min(gaps) if gaps else '无'}")
    quads = Counter(quadrant(row["center"], width, height) for row in selected)
    print("四象限计数：" + "，".join(f"{key} {quads.get(key, 0)}"
                                  for key in ("左上", "右上", "左下", "右下")))
    tilts = Counter(tilt_tier(row["tilt"]) for row in selected)
    print("倾角三档计数：" + "，".join(f"{key} {tilts.get(key, 0)}"
                                  for key in ("<15", "15-30", ">30")))
    tiers = Counter(area_tier(row["area"]) for row in selected)
    print("面积三档计数：" + "，".join(f"{key} {tiers.get(key, 0)}"
                                  for key in ("小", "中", "大")))
    print(f"面积分档阈值：小 <{low:.1f} px²，中 <{high:.1f} px²，大 ≥{high:.1f} px²")

    def coverage(keyfunc, values, label):
        results = []
        print(f"{label}覆盖：")
        for value in values:
            candidate_count = sum(1 for row in detected if keyfunc(row) == value)
            selected_count = sum(1 for row in selected if keyfunc(row) == value)
            print(f"  {value}：候选 {candidate_count}，入选 {selected_count}，"
                  f"差 {candidate_count - selected_count}")
            if label == "四象限" and candidate_count == 0:
                print(f"视频内{value}区域无有效样本，建议补拍")
            results.append((value, candidate_count, selected_count))
        return results

    quad_cover = coverage(lambda row: quadrant(row["center"], width, height),
                          ("左上", "右上", "左下", "右下"), "四象限")
    tilt_cover = coverage(lambda row: tilt_tier(row["tilt"]),
                          ("<15", "15-30", ">30"), "倾角")
    area_cover = coverage(lambda row: area_tier(row["area"]),
                          ("小", "中", "大"), "面积")
    gap_items = []
    for value, candidate_count, selected_count in (
            quad_cover + tilt_cover + area_cover):
        if candidate_count == 0:
            gap_items.append(f"{value} 候选 0（建议补拍）")
        elif selected_count == 0:
            gap_items.append(f"{value} 候选 {candidate_count}、入选 0"
                             f"（差 {candidate_count}）")
    gap_text = "；".join(gap_items) if gap_items else "无缺口"
    print(f"覆盖缺口：{gap_text}")
    print(f"已写入：{CAND_CSV}")
    print(f"已写入：{SELECTED_CSV}")
    print(f"已保存入选帧：{FRAME_DIR}")

    # 变焦自查
    print("检出候选序列（每 10 个检出打印一次）：")
    for index in range(0, len(detected), 10):
        row = detected[index]
        print(f"  frame={row['frame']} area={row['area']:.1f} "
              f"tilt={row['tilt']:.2f} center=({row['center'][0]:.1f}, "
              f"{row['center'][1]:.1f})")
    jumps = []
    for previous, current in zip(detected, detected[1:]):
        change = abs(current["area"] - previous["area"]) / previous["area"]
        tilt_change = abs(current["tilt"] - previous["tilt"])
        shift = float(np.hypot(current["center"][0] - previous["center"][0],
                               current["center"][1] - previous["center"][1]))
        if change > 0.25 and tilt_change < 5.0 and shift < 30.0:
            jumps.append((previous["frame"], current["frame"], previous["area"],
                          current["area"], tilt_change, shift))
    print("面积跳变观察（判据：面积相对变化>25% 且倾角变化<5° 且中心位移<30 px）：")
    if jumps:
        for item in jumps:
            print(f"  疑似 {item[0]}→{item[1]}："
                  f"面积 {item[2]:.1f}→{item[3]:.1f}，"
                  f"倾角变化 {item[4]:.2f}°，中心位移 {item[5]:.1f} px")
    else:
        print("  未观察到满足判据的段")

    zoom_text = ("未观察到跳变" if not jumps else
                 "；".join(f"{a}→{b} 疑似" for a, b, *_ in jumps))
    lines = [
        "# 手机拍摄记录",
        "",
        "| 项 | 值 |",
        "|---|---|",
        "| 设备型号 | 待补 |",
        f"| 视频文件 | {VIDEO.relative_to(ROOT)} |",
        f"| 分辨率 | {width}×{height} |",
        f"| fps | {fps:.3f} |",
        f"| 时长 | {reported / fps:.3f} s（{reported} 帧） |",
        f"| 是否变焦 | {zoom_text}（判据：面积相对变化>25% 且倾角变化<5° 且中心位移<30 px） |",
        "| 50 mm 条实测值 | 待补 |",
        f"| 入选帧数 | {len(selected)} |",
        f"| 覆盖缺口 | {gap_text} |",
    ]
    CAPTURE_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已写入：{CAPTURE_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
