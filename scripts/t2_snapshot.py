"""任务二：绘制黑屏恢复首帧的接回截图（恢复帧由缺测标记推导，可被自测复用）。"""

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


def read_row(case, frame, csv_path=None):
    path = Path(csv_path) if csv_path else RESULTS / f"t2_per_frame_{case}.csv"
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if int(row["frame"]) == frame:
                return row
    raise ValueError(f"帧 {case}{frame} 不在逐帧表里")


def read_clean(case, frame, folder=None):
    base = Path(folder) if folder else ROOT / "work" / "vehicle_inputs"
    video = cv2.VideoCapture(str(base / f"{case}_clean.mp4"))
    try:
        if not video.set(cv2.CAP_PROP_POS_FRAMES, frame):
            raise ValueError(f"无法定位 {case} 帧 {frame}")
        ok, image = video.read()
        if not ok:
            raise ValueError(f"无法读取 {case} 帧 {frame}")
    finally:
        video.release()
    return image


def render(case, frame, row, folder, out_path, frame_setup=None):
    """画出接回截图：候选细灰框、chosen 粗绿框、obs/pred/kf 三个点与 d 标注。"""
    image = read_clean(case, frame, folder)
    tracking = next(item for item in vehicle_frames(case, Path(folder))
                    if item.index == frame)

    for index, detection in enumerate(tracking.candidates):
        x1, y1, x2, y2 = (round(value) for value in detection.xyxy)
        cv2.rectangle(image, (x1, y1), (x2, y2), (150, 150, 150), 1)
        cv2.putText(image, str(index), (x1, max(y1 - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)

    chosen = int(row["chosen"])
    detection = tracking.candidates[chosen]
    x1, y1, x2, y2 = (round(value) for value in detection.xyxy)
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(image, "re-attached", (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

    def pick(csv_key, dict_key, index):
        """逐帧表行用 obs_x 这类列，跟踪器行用 obs 这类元组，两者都支持。"""
        if csv_key in row:
            return float(row[csv_key])
        return float(row[dict_key][index])

    obs = (pick("obs_x", "obs", 0), pick("obs_y", "obs", 1))
    predicted = (pick("kf_pred_x", "pred", 0), pick("kf_pred_y", "pred", 1))
    kalman = (pick("kf_x", "kf", 0), pick("kf_y", "kf", 1))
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
    cv2.putText(image, f"d={distance:.1f}px",
                (round((obs[0] + predicted[0]) / 2.0) + 6,
                 round((obs[1] + predicted[1]) / 2.0) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)

    extra = list(frame_setup or [])
    lines = [
        f"case {case} frame {frame} (source {row['source_frame']}) | "
        f"green=re-attached | gray=pred | blue=kf | orange=obs",
        f"obs=({obs[0]:.3f}, {obs[1]:.3f})  "
        f"pred=({predicted[0]:.3f}, {predicted[1]:.3f})  "
        f"kf=({kalman[0]:.3f}, {kalman[1]:.3f})",
        "d = |kf_pred - obs| (Kalman prediction -> observation);",
        "the association uses a separate extrapolation gate of 200 px",
    ] + extra
    for position, text in enumerate(lines):
        cv2.putText(image, text, (10, 24 + 22 * position),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

    path = Path(out_path)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"无法写入 {path}")
    print(f"已保存：{path}（d={distance:.1f} px）")
    return distance


def main() -> int:
    for case in ("a", "b"):
        rows = segments_module.read_rows(case)
        frame = segments_module.recovery_frame(rows)
        if frame is None:
            print(f"{case}：黑屏之后没有可用观测，跳过截图")
            continue
        row = read_row(case, frame)
        render(case, frame, row, ROOT / "work" / "vehicle_inputs",
               RESULTS / f"t2_recovery_{case}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
