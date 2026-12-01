"""任务二：延长缺测自测（13 / 19 帧），走正式流程。

流程与正式结果完全一致：
  1. 复制素材并把缺测延长到目标帧数；
  2. 用 scripts/t2_observations.py 的独立关联器生成**固定观测表**；
  3. 用 t2_track 读该表做滤波（不再走在线关联）；
  4. 输出逐帧表、恢复截图与汇总 md。
"""

import csv
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import t2_observations as observations
import t2_segments as seg
import t2_snapshot as snap
import t2_track as track
from lab.inputs import vehicle_frames

SOURCE = ROOT / "work" / "vehicle_inputs"
RESULTS = ROOT / "results"

CASES = ((13, 23), (19, 29))
FIRST_BLACKOUT = 10
ORIGINAL_LAST_BLACKOUT = 17


def build_folder(total):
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
    return folder, last_blackout, extended


def diagnostics(folder, total, target):
    """恢复帧处：外推点、前三近候选的距离与面积/期望面积比。"""
    rows = list(csv.DictReader(
        (RESULTS / f"t2_observations_b_ext{total}.csv").open(encoding="utf-8")))
    frames = vehicle_frames("b", folder)
    by_index = {item.index: item for item in frames}
    observed = [row for row in rows if row["obs_x"] != "" and int(row["frame"]) < target]
    history = []
    for row in observed:
        detection = by_index[int(row["frame"])].candidates[int(row["chosen"])]
        x1, y1, x2, y2 = detection.xyxy
        history.append((int(row["frame"]), max((x2 - x1) * (y2 - y1), 1e-6)))
    (f1, _, _), (f2, x2, y2) = (int(observed[-2]["frame"]), 0, 0), (
        int(observed[-1]["frame"]), float(observed[-1]["obs_x"]), float(observed[-1]["obs_y"]))
    (g1, gx1, gy1) = (int(observed[-2]["frame"]), float(observed[-2]["obs_x"]),
                      float(observed[-2]["obs_y"]))
    span = f2 - g1
    guess = (x2 + (x2 - gx1) / span * (target - f2),
             y2 + (y2 - gy1) / span * (target - f2))
    expected = track.expected_area(history, target)
    scored = []
    for index, detection in enumerate(by_index[target].candidates):
        centre = detection.center
        distance = float(np.hypot(centre[0] - guess[0], centre[1] - guess[1]))
        x1, y1, x2, y2 = detection.xyxy
        area = max((x2 - x1) * (y2 - y1), 1e-6)
        scored.append((distance, index, centre, area / expected))
    scored.sort()
    return guess, expected, scored[:3]


def main() -> int:
    summary = []
    for total, expected_frame in CASES:
        folder, last_blackout, _extended = build_folder(total)
        table_path = RESULTS / f"t2_observations_b_ext{total}.csv"
        observations.emit("b", table_path, folder=folder)

        table = track.load_observations(table_path)
        rows = track.track_frames("b", track.ALPHA, track.SIGMA_A, track.SIGMA_R,
                                  track.P0_POS, track.P0_VEL, track.GATE_MIN,
                                  observations=table, folder=folder)
        recovery = seg.recovery_frame(rows)
        by_frame = {row["frame"]: row for row in rows}
        row = by_frame[recovery]

        csv_path = RESULTS / f"t2_per_frame_b_ext{total}.csv"
        track.run("b", rows, csv_path)
        png_path = RESULTS / f"t2_recovery_b_ext{total}.png"
        snap.render("b", recovery, row, folder, png_path,
                    frame_setup=[f"extended blackout {FIRST_BLACKOUT}-{last_blackout}"])

        guess, expected, scored = diagnostics(folder, total, expected_frame)
        chosen_index = int(row["chosen"])
        chosen_distance = next(item[0] for item in scored if item[1] == chosen_index)
        nearest = scored[0]
        print(f"\n缺测 {total} 帧：黑屏 {FIRST_BLACKOUT}-{last_blackout}，恢复首帧 {recovery}")
        print(f"  外推点 ({guess[0]:.1f}, {guess[1]:.1f})，期望面积 {expected:.0f} px²，"
          f"恢复帧 {expected_frame}")
        for distance, index, centre, ratio in scored:
            mark = " <- 选中" if index == chosen_index else ""
            print(f"    候选{index}: {distance:6.1f} px  ({centre[0]:.1f},{centre[1]:.1f})  "
                  f"面积/期望 {ratio:.3f}{mark}")
        summary.append({
            "total": total,
            "recovery": recovery,
            "expected_frame": expected_frame,
            "obs": row["obs"],
            "guess": guess,
            "scored": scored,
            "chosen": chosen_index,
            "chosen_distance": chosen_distance,
            "nearest_first": nearest[1] == chosen_index,
            "csv": csv_path.name,
            "png": png_path.name,
        })

    lines = ["# 延长缺测自测（B 段，走正式流程）", "",
             "流程：延长缺测素材 → `t2_observations.emit` 生成固定观测表 → "
             "`t2_track --observations` 滤波 → 输出逐帧表与恢复截图。", "",
             "| 缺测帧数 | 黑屏区间 | 恢复首帧 | 接回中心 | 距外推点 | 面积/期望 | "
             "最近候选是否红车 | 结论 |",
             "|---|---|---|---|---|---|---|---|"]
    for item in summary:
        obs = item["obs"]
        ratio = next(entry[3] for entry in item["scored"] if entry[1] == item["chosen"])
        verdict = "接回原车" if item["nearest_first"] else "尺度门限决定"
        lines.append(
            f"| {item['total']} | {FIRST_BLACKOUT}-{FIRST_BLACKOUT + item['total'] - 1} | "
            f"{item['recovery']} | ({obs[0]:.1f}, {obs[1]:.1f}) | "
            f"{item['chosen_distance']:.1f} px | {ratio:.3f} | "
            f"{'是' if item['nearest_first'] else '否（有更近的候选）'} | {verdict} |")
    lines += ["", "说明：表中「接回中心」是候选框中心，只用于核对接回的是同一辆车；"
                  "绝对精度以人工标注为准。"]
    path = RESULTS / "t2_extended_selftest.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n已写入：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
