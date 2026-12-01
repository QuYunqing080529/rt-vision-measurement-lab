"""任务二：延长缺测自测（13 帧与 19 帧）。

做法：把 B 段原缺测 10–17 分别延长到 10–22 / 10–28（并删掉这些帧的候选），
用正式的跟踪与推导逻辑重跑，检查：
  * 恢复首帧是否按缺测标记推导正确（23 / 29）；
  * 关联接回的是否仍是中部红车，而不是左侧车辆；
并把逐帧表与恢复截图存进 results/ 供复核。
"""

import csv
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import t2_segments as seg
import t2_snapshot as snap
import t2_track as track

SOURCE = ROOT / "work" / "vehicle_inputs"
RESULTS = ROOT / "results"

# (缺测总帧数, 期望恢复帧, 该帧真值中心, 上次观测面积)
CASES = (
    (13, 23, (674.1, 174.3)),
    (19, 29, (673.4, 141.9)),
)
FIRST_BLACKOUT = 10
ORIGINAL_LAST_BLACKOUT = 17


def build_folder(total):
    """按"缺测延长到 total 帧"复制素材并改写帧表/候选。"""
    last_blackout = FIRST_BLACKOUT + total - 1
    folder = ROOT / "work" / f"vehicle_inputs_ext{total}"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for suffix in ("blackout.mp4", "clean.mp4"):
        shutil.copy(SOURCE / f"b_{suffix}", folder / f"b_{suffix}")

    frames = list(csv.DictReader((SOURCE / "b_frames.csv").open(encoding="utf-8")))
    fields = list(frames[0].keys())
    extended = set(range(ORIGINAL_LAST_BLACKOUT + 1, last_blackout + 1))
    for row in frames:
        if int(row["frame"]) in extended:
            row["blackout"] = "1"
    with (folder / "b_frames.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(frames)

    lines = (SOURCE / "b_candidates.csv").read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines[1:] if int(line.split(",")[0]) not in extended]
    (folder / "b_candidates.csv").write_text(
        "\n".join([lines[0]] + kept) + "\n", encoding="utf-8")
    return folder, last_blackout


def run_case(total):
    folder, last_blackout = build_folder(total)
    original_files = track.vehicle_case_files
    original_frames = track.vehicle_frames
    track.vehicle_case_files = lambda case: folder
    track.vehicle_frames = lambda case, _folder: original_frames(case, folder)
    try:
        rows = track.track_frames("b", track.ALPHA, track.SIGMA_A, track.SIGMA_R,
                                  track.P0_POS, track.P0_VEL, track.GATE_MIN)
    finally:
        track.vehicle_case_files = original_files
        track.vehicle_frames = original_frames

    ranges = seg.blackout_ranges(rows)
    recovery = seg.recovery_frame(rows)
    by_frame = {row["frame"]: row for row in rows}
    row = by_frame[recovery]
    return {
        "total": total,
        "folder": folder,
        "last_blackout": last_blackout,
        "ranges": ranges,
        "recovery": recovery,
        "row": row,
        "rows": rows,
    }


def report(result, expected_frame, truth):
    row = result["row"]
    obs = row["obs"]
    pred = row["pred"]
    folder = result["folder"]
    tracking = next(item for item in
                    __import__("lab.inputs", fromlist=["x"]).vehicle_frames("b", folder)
                    if item.index == result["recovery"])
    gate = row["gate"]
    # 反事实：忽略尺度门限时，门限内最近的候选是哪一个
    nearest = min(tracking.candidates,
                  key=lambda d: float(np.hypot(d.center[0] - pred[0],
                                               d.center[1] - pred[1])))
    nearest_d = float(np.hypot(nearest.center[0] - pred[0], nearest.center[1] - pred[1]))
    near_true = float(np.hypot(obs[0] - truth[0], obs[1] - truth[1]))
    print(f"\n[缺测 {result['total']} 帧] 黑屏 {result['ranges']}，"
          f"恢复首帧 {result['recovery']}（期望 {expected_frame}）")
    print(f"  pred=({pred[0]:.3f}, {pred[1]:.3f})  gate={gate:.3f}")
    print(f"  接回 obs=({obs[0]:.3f}, {obs[1]:.3f})，到该帧候选框中心 {near_true:.1f} px"
          "（仅用于核对接回的是同一辆车，不作精度依据）")
    print(f"  chosen 候选序号 {row['chosen']}，框中心 "
          f"({tracking.candidates[int(row['chosen'])].center[0]:.1f}, "
          f"{tracking.candidates[int(row['chosen'])].center[1]:.1f})")
    print(f"  若只按最近邻（忽略尺度）：会选 "
          f"({nearest.center[0]:.1f}, {nearest.center[1]:.1f})，距预测 {nearest_d:.1f} px")
    return {
        "recovery": result["recovery"],
        "expected": expected_frame,
        "obs": obs,
        "pred": pred,
        "gate": gate,
        "near_true": near_true,
        "nearest": (nearest.center[0], nearest.center[1], nearest_d),
    }


def main() -> int:
    summary = []
    for total, expected_frame, truth in CASES:
        result = run_case(total)
        info = report(result, expected_frame, truth)
        csv_path = RESULTS / f"t2_per_frame_b_ext{total}.csv"
        track.run("b", result["rows"], csv_path)
        png_path = RESULTS / f"t2_recovery_b_ext{total}.png"
        snap.render("b", result["recovery"], result["row"], result["folder"], png_path,
                    frame_setup=[f"extended blackout {FIRST_BLACKOUT}-{result['last_blackout']}"])
        summary.append((total, info, csv_path, png_path))

    lines = ["# 延长缺测自测（B 段）", ""]
    lines.append("| 缺测总帧数 | 黑屏区间 | 恢复首帧 | 接回中心 | 到该帧候选框中心 | "
                 "纯最近邻会选 | 结论 |")
    lines.append("|---|---|---|---|---|---|---|")
    for total, info, _csv, _png in summary:
        ok = "接回原车" if info["near_true"] < 8 else "接错"
        lines.append(
            f"| {total} | {FIRST_BLACKOUT}-{FIRST_BLACKOUT + total - 1} | "
            f"{info['recovery']} | ({info['obs'][0]:.1f}, {info['obs'][1]:.1f}) | "
            f"{info['near_true']:.1f} px | "
            f"({info['nearest'][0]:.1f}, {info['nearest'][1]:.1f}) "
            f"距预测 {info['nearest'][2]:.1f} px | {ok} |")
    lines += [
        "",
        "说明：表中\"到该帧候选框中心\"是接回的候选框中心与脚本预设参考坐标之差，"
        "只用于说明**接回的是同一辆车**；绝对精度应以独立人工标注为准。",

        "关联规则：距离门限 min(max(100, 3√trace(P)), 200)，其中 P 不含 R（改 R 不改变观测序列）；"
        "尺度门限两层——相对「线性深度外推的期望面积」取 0.50–2.00，"
        "相对「上次观测面积」取 0.10–4.00。",
    ]
    path = RESULTS / "t2_extended_selftest.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n已写入：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
