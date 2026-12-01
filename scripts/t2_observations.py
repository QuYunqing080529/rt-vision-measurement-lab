"""任务二：生成**固定观测表**（关联与滤波器解耦）。

关联只用"上一次与上上一次观测做线性外推 + 固定门限 + 面积期望"，不使用卡尔曼状态，
因此两段滤波（不同 R）看到的是完全相同的观测序列。

输出 results/t2_observations_<case>.csv：
  frame, source_frame, time_s, blackout, candidates, chosen, gate_px, obs_x, obs_y
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lab.inputs import vehicle_case_files, vehicle_frames

import t2_track as track

GATE_PX = 200.0


def emit(case, out_path, folder=None):
    folder = Path(folder) if folder else vehicle_case_files(case)
    frames = vehicle_frames(case, folder)
    if not frames:
        raise ValueError(f"片段 {case} 没有帧")

    history = []          # (frame, area) 已接受目标的历史
    last = previous = None  # 最近两次观测 (frame, centre)
    rows = []
    for frame in frames:
        guess = None
        if last is not None and previous is not None:
            (f1, p1), (f2, p2) = previous, last
            span = f2 - f1
            if span > 0:
                vx = (p2[0] - p1[0]) / span
                vy = (p2[1] - p1[1]) / span
                guess = (p2[0] + vx * (frame.index - f2), p2[1] + vy * (frame.index - f2))
        elif last is not None:
            guess = last[1]

        choice = None
        chosen = None
        if not history and frame.candidates:
            target = track.TARGET_CENTER[case]
            chosen = min(range(len(frame.candidates)),
                         key=lambda k: float(np.hypot(
                             frame.candidates[k].center[0] - target[0],
                             frame.candidates[k].center[1] - target[1])))
            choice = frame.candidates[chosen].center
        elif guess is not None and not frame.blackout and frame.candidates:
            expected = track.expected_area(history, frame.index)
            best = None
            best_distance = float("inf")
            for index, detection in enumerate(frame.candidates):
                centre = detection.center
                distance = float(np.hypot(centre[0] - guess[0], centre[1] - guess[1]))
                if distance > GATE_PX:
                    continue
                x1, y1, x2, y2 = detection.xyxy
                area = max((x2 - x1) * (y2 - y1), 1e-6)
                if expected and not (0.50 <= area / expected <= 2.00):
                    continue
                if history and not (0.10 <= area / history[-1][1] <= 4.00):
                    continue
                if distance < best_distance:
                    best, chosen, best_distance = centre, index, distance
            choice = best

        if choice is not None:
            x1, y1, x2, y2 = frame.candidates[chosen].xyxy
            history.append((frame.index, max((x2 - x1) * (y2 - y1), 1e-6)))
            previous, last = last, (frame.index, choice)

        rows.append([frame.index, frame.source_index, f"{frame.time_s:.6f}",
                     int(frame.blackout), len(frame.candidates),
                     "" if chosen is None else chosen,
                     f"{GATE_PX:.3f}",
                     "" if choice is None else f"{choice[0]:.3f}",
                     "" if choice is None else f"{choice[1]:.3f}"])

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "source_frame", "time_s", "blackout", "candidates",
                         "chosen", "assoc_gate_px", "obs_x", "obs_y"])
        writer.writerows(rows)
    observed = sum(1 for row in rows if row[7] != "")
    blackouts = sum(row[3] for row in rows)
    print(f"{case}: {len(rows)} 帧，黑屏 {blackouts}，有观测 {observed} -> {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("a", "b", "both"), default="both")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    cases = ("a", "b") if args.case == "both" else (args.case,)
    for case in cases:
        emit(case, Path(args.out_dir) / f"t2_observations_{case}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
