"""任务二：绘制黑屏恢复首帧的接回截图。"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lab.inputs import vehicle_case_files, vehicle_frames

import t2_segments as segments_module

RESULTS = ROOT / "results"


def read_row(case, frame):
    with (RESULTS / f"t2_per_frame_{case}.csv").open(
            encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if int(row["frame"]) == frame:
                return row
    raise ValueError(f"帧 {case}{frame} 不在逐帧表里")


def read_clean(case, frame):
    path = ROOT / "work" / "vehicle_inputs" / f"{case}_clean.mp4"
    video = cv2.VideoCapture(str(path))
    try:
        if not video.set(cv2.CAP_PROP_POS_FRAMES, frame):
            raise ValueError(f"无法定位 {case} 帧 {frame}")
        ok, image = video.read()
        if not ok:
            raise ValueError(f"无法读取 {case} 帧 {frame}")
    finally:
        video.release()
    return image


def main() -> int:
    targets = []
    for case in ("a", "b"):
        rows = segments_module.read_rows(case)
        frame = segments_module.recovery_frame(rows)
        if frame is None:
            print(f"{case}：黑屏之后没有可用观测，跳过截图")
            continue
        targets.append((case, frame))
    for case, frame in targets:
        row = read_row(case, frame)
        image = read_clean(case, frame)
        folder = vehicle_case_files(case)
        tracking = next(item for item in vehicle_frames(case, folder)
                        if item.index == frame)

        for index, detection in enumerate(tracking.candidates):
            x1, y1, x2, y2 = (round(value) for value in detection.xyxy)
            cv2.rectangle(image, (x1, y1), (x2, y2), (150, 150, 150), 1)
            cv2.putText(image, str(index), (x1, max(y1 - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1,
                        cv2.LINE_AA)

        chosen = int(row["chosen"])
        detection = tracking.candidates[chosen]
        x1, y1, x2, y2 = (round(value) for value in detection.xyxy)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(image, "re-attached", (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

        obs = (float(row["obs_x"]), float(row["obs_y"]))
        predicted = (float(row["kf_pred_x"]), float(row["kf_pred_y"]))
        kalman = (float(row["kf_x"]), float(row["kf_y"]))
        cv2.circle(image, (round(obs[0]), round(obs[1])), 10, (0, 165, 255), 2)
        kx, ky = round(kalman[0]), round(kalman[1])
        cv2.line(image, (kx - 11, ky), (kx + 11, ky), (255, 0, 0), 2)
        cv2.line(image, (kx, ky - 11), (kx, ky + 11), (255, 0, 0), 2)
        px, py = round(predicted[0]), round(predicted[1])
        diamond = [(px, py - 8), (px + 8, py), (px, py + 8), (px - 8, py)]
        for point, following in zip(diamond, diamond[1:] + diamond[:1]):
            cv2.line(image, point, following, (128, 128, 128), 2)

        distance = float(np.hypot(obs[0] - predicted[0], obs[1] - predicted[1]))
        cv2.line(image, (round(obs[0]), round(obs[1])),
                 (round(predicted[0]), round(predicted[1])), (255, 0, 255), 1)
        midpoint_x = round((obs[0] + predicted[0]) / 2.0)
        midpoint_y = round((obs[1] + predicted[1]) / 2.0)
        cv2.putText(image, f"d={distance:.1f}px",
                    (midpoint_x + 6, midpoint_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)

        lines = (
            f"case {case} frame {frame} (source {row['source_frame']}) | "
            f"green=re-attached | gray=pred | blue=kf | orange=obs",
            f"obs=({obs[0]:.3f}, {obs[1]:.3f})  "
            f"pred=({predicted[0]:.3f}, {predicted[1]:.3f})  "
            f"kf=({kalman[0]:.3f}, {kalman[1]:.3f})",
        )
        for position, text in enumerate(lines):
            cv2.putText(image, text, (10, 24 + 22 * position),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1,
                        cv2.LINE_AA)

        path = RESULTS / f"t2_recovery_{case}.png"
        if not cv2.imwrite(str(path), image):
            print(f"无法写入 {path}", file=sys.stderr)
            return 1
        print(f"已保存：{path}（d={distance:.1f} px）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
