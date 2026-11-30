"""任务二：生成三张提交表。

* t2_reference_errors.csv —— 有人工中心的帧，stage 由实际黑屏区间判定
* t2_segments.csv —— 分段帧数，区间由实际黑屏标记推出
* t2_recovery_comparison.csv —— 皮卡恢复首帧的两组 pred/obs/corrected

恢复首帧、黑屏区间、分段全部由缺测标记推导，延长缺测素材同样适用。
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import t2_segments as seg
import t2_track as track

RESULTS = ROOT / "results"
SETTINGS = (("1", 1.5), ("2", 3.0))


def distance(value, centre):
    if value is None:
        return None
    return float(np.hypot(value[0] - centre[0], value[1] - centre[1]))


def kalman_rms(rows, centres, case):
    errors = []
    byframe = {row["frame"]: row for row in rows}
    for (item_case, frame), centre in centres.items():
        if item_case != case:
            continue
        row = byframe.get(frame)
        if row is None:
            continue
        errors.append(distance(row["kf"], centre))
    if not errors:
        return float("nan"), []
    return float(np.sqrt(np.mean(np.square(errors)))), errors


def main() -> int:
    centres = seg.manual_centers()
    tables = {case: seg.read_rows(case) for case in ("a", "b")}

    # 1) 参考帧误差：帧集合仍是"有人工中心的帧"，但 stage 与缺测留空由数据决定
    rows_out = []
    for case in ("a", "b"):
        data = tables[case]
        ranges = seg.blackout_ranges(data)
        byframe = {row["frame"]: row for row in data}
        for frame in sorted(f for (item_case, f) in centres if item_case == case):
            row = byframe.get(frame)
            if row is None:
                continue
            centre = centres[(case, frame)]
            direct = (None if row["direct_x"] == ""
                      else (float(row["direct_x"]), float(row["direct_y"])))
            ema = (float(row["ema_x"]), float(row["ema_y"]))
            kf = (float(row["kf_x"]), float(row["kf_y"]))
            rows_out.append([
                case, frame, seg.stage_of(frame, ranges),
                f"{centre[0]:.1f}", f"{centre[1]:.1f}",
                "" if direct is None else f"{distance(direct, centre):.3f}",
                f"{distance(ema, centre):.3f}",
                f"{distance(kf, centre):.3f}",
            ])
    path = RESULTS / "t2_reference_errors.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "frame", "stage", "manual_x_px", "manual_y_px",
                         "direct_error_px", "ema_error_px", "kalman_error_px"])
        writer.writerows(rows_out)
    print(f"参考帧误差：{path}")
    for row in rows_out:
        print("  " + ",".join(str(item) for item in row))

    # 2) 分段帧数
    seg_rows = []
    for case in ("a", "b"):
        ranges = seg.blackout_ranges(tables[case])
        recovery = seg.recovery_frame(tables[case])
        print(f"{case}: 黑屏区间 {ranges}，恢复首帧 {recovery}")
        for label, count, direct_n, ema_n, kf_n in seg.segment_table(case, tables[case]):
            seg_rows.append([case, label, count, direct_n, ema_n, kf_n])
    path = RESULTS / "t2_segments.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "segment", "frames", "direct", "ema", "kalman"])
        writer.writerows(seg_rows)
    print(f"分段帧数：{path}")

    # 3) 恢复帧参数对照（只用皮卡段选参）
    comparison = []
    scores = {}
    for label, sigma_r in SETTINGS:
        rows = track.track_frames("a", track.ALPHA, track.SIGMA_A, sigma_r,
                                  track.P0_POS, track.P0_VEL, track.GATE_MIN)
        recovery = seg.recovery_frame(rows)
        byframe = {row["frame"]: row for row in rows}
        row = byframe[recovery]
        rms, errors = kalman_rms(rows, centres, "a")
        scores[label] = rms
        comparison.append((label, recovery, row, rms, errors))
        print(f"设置 {label}（σ_r={sigma_r:g}）：恢复首帧 {recovery}，"
              f"pred={row['pred']}，obs={row['obs']}，kf={row['kf']}，"
              f"卡尔曼 RMS={rms:.3f} px，逐帧误差 {[round(v, 3) for v in errors]}")

    selected = min(scores, key=scores.get)
    print(f"选定设置 {selected}（RMS 最小）")
    path = RESULTS / "t2_recovery_comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["setting", "case", "frame", "pred_x_px", "pred_y_px",
                         "obs_x_px", "obs_y_px", "corrected_x_px", "corrected_y_px",
                         "selected_for_b"])
        for label, recovery, row, _rms, _errors in comparison:
            pred, obs, kf = row["pred"], row["obs"], row["kf"]
            writer.writerow([
                label, "a", recovery,
                f"{pred[0]:.3f}", f"{pred[1]:.3f}",
                "" if obs is None else f"{obs[0]:.3f}",
                "" if obs is None else f"{obs[1]:.3f}",
                f"{kf[0]:.3f}", f"{kf[1]:.3f}",
                1 if label == selected else 0,
            ])
    print(f"恢复帧参数对照：{path}")
    if selected != "1":
        print(f"注意：选定设置是 {selected}，但逐帧表 t2_per_frame_a.csv 用的是默认 σ_r=1.5；"
              f"请用 --r-sigma {dict(SETTINGS)[selected]:g} 重跑 a 段逐帧表后再出图。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
