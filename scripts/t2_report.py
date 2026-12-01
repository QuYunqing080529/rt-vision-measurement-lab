"""任务二：由**已生成的逐帧表**汇总三张提交表。

两组 R 的对照直接读两张逐帧表（它们来自同一张固定观测表），因此
"只改 R" 在数据层面成立：观测列逐帧相同。

输出：
  results/t2_reference_errors.csv     参考帧中心与三种方法误差
  results/t2_segments.csv             分段帧数
  results/t2_recovery_comparison.csv  恢复首帧两组 pred/obs/corrected 与选定标记
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import t2_segments as seg

RESULTS = ROOT / "results"
SETTINGS = (("1", "t2_per_frame_a.csv", 1.5), ("2", "t2_per_frame_a_r3_0.csv", 3.0))
CASES = ("a", "b")


def read_table(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["frame"] = int(row["frame"])
    return rows


def value(row, key):
    return None if row[key] == "" else float(row[key])


def distance(point, centre):
    if point is None:
        return None
    return float(np.hypot(point[0] - centre[0], point[1] - centre[1]))


def pair(row, prefix_x, prefix_y):
    x, y = value(row, prefix_x), value(row, prefix_y)
    if x is None or y is None:
        return None
    return (x, y)


def main() -> int:
    centres = seg.manual_centers()
    tables = {case: read_table(f"t2_per_frame_{case}.csv") for case in CASES}

    # 1) 参考帧误差
    out = []
    for case in CASES:
        rows = tables[case]
        ranges = seg.blackout_ranges(rows)
        by_frame = {row["frame"]: row for row in rows}
        for frame in sorted(f for (item_case, f) in centres if item_case == case):
            row = by_frame.get(frame)
            if row is None:
                continue
            centre = centres[(case, frame)]
            out.append([
                case, frame, seg.stage_of(frame, ranges),
                f"{centre[0]:.1f}", f"{centre[1]:.1f}",
                "" if pair(row, "direct_x", "direct_y") is None
                else f"{distance(pair(row, 'direct_x', 'direct_y'), centre):.3f}",
                f"{distance(pair(row, 'ema_x', 'ema_y'), centre):.3f}",
                f"{distance(pair(row, 'kf_x', 'kf_y'), centre):.3f}",
            ])
    path = RESULTS / "t2_reference_errors.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "frame", "stage", "manual_x_px", "manual_y_px",
                         "direct_error_px", "ema_error_px", "kalman_error_px"])
        writer.writerows(out)
    print(f"参考帧误差：{path}")
    for row in out:
        print("  " + ",".join(str(item) for item in row))

    # 2) 分段帧数
    seg_rows = []
    for case in CASES:
        ranges = seg.blackout_ranges(tables[case])
        recovery = seg.recovery_frame(tables[case])
        print(f"{case}: 黑屏 {ranges}，恢复首帧 {recovery}")
        for label, count, direct_n, ema_n, kf_n in seg.segment_table(case, tables[case]):
            seg_rows.append([case, label, count, direct_n, ema_n, kf_n])
    path = RESULTS / "t2_segments.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "segment", "frames", "direct", "ema", "kalman"])
        writer.writerows(seg_rows)
    print(f"分段帧数：{path}")

    # 3) 恢复帧参数对照（两组 R 读同一观测表的逐帧表）
    scores = {}
    details = {}
    for label, name, sigma_r in SETTINGS:
        rows = tables["a"] if name == "t2_per_frame_a.csv" else read_table(name)
        by_frame = {row["frame"]: row for row in rows}
        recovery = seg.recovery_frame(rows)
        row = by_frame[recovery]
        errors = []
        for (case, frame), centre in sorted(centres.items()):
            if case != "a":
                continue
            item = by_frame[frame]
            point = pair(item, "kf_x", "kf_y")
            errors.append(distance(point, centre))
        scores[label] = float(np.sqrt(np.mean(np.square(errors))))
        details[label] = (recovery, row, errors, sigma_r)
        print(f"设置 {label}（σ_r={sigma_r:g}）：恢复首帧 {recovery}，"
              f"pred=({value(row, 'kf_pred_x'):.3f}, {value(row, 'kf_pred_y'):.3f})，"
              f"obs=({value(row, 'obs_x'):.3f}, {value(row, 'obs_y'):.3f})，"
              f"kf=({value(row, 'kf_x'):.3f}, {value(row, 'kf_y'):.3f})，"
              f"Kalman RMS={scores[label]:.3f} px，逐帧 {[round(e, 3) for e in errors]}")

    selected = min(scores, key=scores.get)
    print(f"选定设置 {selected}（RMS 最小）")
    path = RESULTS / "t2_recovery_comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["setting", "case", "frame", "pred_x_px", "pred_y_px",
                         "obs_x_px", "obs_y_px", "corrected_x_px", "corrected_y_px",
                         "selected_for_b"])
        for label, name, sigma_r in SETTINGS:
            recovery, row, _errors, _ = details[label]
            writer.writerow([
                label, "a", recovery,
                f"{value(row, 'kf_pred_x'):.3f}", f"{value(row, 'kf_pred_y'):.3f}",
                row["obs_x"], row["obs_y"],
                f"{value(row, 'kf_x'):.3f}", f"{value(row, 'kf_y'):.3f}",
                1 if label == selected else 0,
            ])
    print(f"恢复帧参数对照：{path}")

    # 观测序列一致性自检
    left = [(row["frame"], row["obs_x"], row["obs_y"]) for row in tables["a"]]
    right = [(row["frame"], row["obs_x"], row["obs_y"])
             for row in read_table("t2_per_frame_a_r3_0.csv")]
    same = left == right
    print(f"两组 R 的观测序列逐帧一致：{'是' if same else '否'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
