"""任务二共用：从实际缺测标记推导黑屏区间、恢复帧与分段。

所有函数只读"逐帧表"或 TrackingFrame 列表，不依赖任何写死的帧号，
因此延长缺测的复跑素材也能正确处理。
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def blackout_ranges(rows):
    """rows 需含 frame / blackout（0/1 或 bool）。返回 [(首帧, 末帧), ...]"""
    ranges = []
    start = None
    end = None
    for row in rows:
        flag = row["blackout"]
        is_blackout = bool(flag) if not isinstance(flag, str) else flag not in ("0", "")
        frame = int(row["frame"])
        if is_blackout:
            if start is None:
                start = frame
            end = frame
        elif start is not None:
            ranges.append((start, end))
            start = end = None
    if start is not None:
        ranges.append((start, end))
    return ranges


def recovery_frame(rows):
    """最后一个黑屏区间之后、第一个有观测且状态为 correct 的帧；没有就返回 None。"""
    ranges = blackout_ranges(rows)
    boundary = ranges[-1][1] if ranges else -1
    for row in rows:
        frame = int(row["frame"])
        if frame <= boundary:
            continue
        observation = row.get("obs", row.get("obs_x"))
        if observation in ("", None):
            continue
        return frame
    return None


def stage_of(frame, ranges):
    """帧落在任一黑屏区间内记 blackout，否则记 recovery（用于参考帧表）。"""
    for start, end in ranges:
        if start <= frame <= end:
            return "blackout"
    return "recovery"


def read_rows(case, path=None):
    target = Path(path) if path else RESULTS / f"t2_per_frame_{case}.csv"
    with target.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["frame"] = int(row["frame"])
        row["time_s"] = float(row["time_s"])
        row["blackout"] = int(row["blackout"])
    return rows


def _has_output(row, csv_key, dict_key):
    if csv_key in row:
        return row[csv_key] != ""
    return row.get(dict_key) is not None


def segment_table(case, rows):
    """按实际缺测区间给出 before / blackout / after 三段的帧数与各方法输出数。
    同时兼容逐帧表行（direct_x 等字符串列）与跟踪器行（direct 等元组）。"""
    ranges = blackout_ranges(rows)
    if not ranges:
        return [("all", len(rows),
                 sum(1 for row in rows if _has_output(row, "direct_x", "direct")),
                 sum(1 for row in rows if _has_output(row, "ema_x", "ema")),
                 sum(1 for row in rows if _has_output(row, "kf_x", "kf")))]
    first = ranges[0][0]
    last = ranges[-1][1]
    blackout_frames = {frame for start, end in ranges for frame in range(start, end + 1)}
    groups = (
        (f"before (0-{first - 1})", [row for row in rows if row["frame"] < first]),
        (f"blackout ({first}-{last})", [row for row in rows if row["frame"] in blackout_frames]),
        (f"after ({last + 1}-{rows[-1]['frame']})", [row for row in rows if row["frame"] > last]),
    )
    table = []
    for label, group in groups:
        table.append((
            label, len(group),
            sum(1 for row in group if _has_output(row, "direct_x", "direct")),
            sum(1 for row in group if _has_output(row, "ema_x", "ema")),
            sum(1 for row in group if _has_output(row, "kf_x", "kf")),
        ))
    return table


def manual_centers():
    """读人工中心（results 优先，其次 work）。返回 {(case, frame): (x, y)}"""
    for path in (RESULTS / "t2_reference_manual.csv",
                 ROOT / "work" / "t2_reference_manual.csv"):
        if path.exists():
            centres = {}
            with path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    centres[(row["case"], int(row["frame"]))] = (
                        float(row["manual_x_px"]), float(row["manual_y_px"]))
            return centres
    return {}
