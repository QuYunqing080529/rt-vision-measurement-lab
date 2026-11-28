"""任务二：绘制跟踪曲线与输出分段帧数。"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PARAMS = ROOT / "work" / "t2_params.md"
MANUAL = RESULTS / "t2_reference_manual.csv"
if not MANUAL.exists():
    MANUAL = ROOT / "work" / "t2_reference_manual.csv"

CASES = ("a", "b")
BLACKOUT = {"a": (12, 19), "b": (10, 17)}


def read_params():
    values = {}
    for line in PARAMS.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) == 3 and cells[0] in ("alpha", "sigma_a", "sigma_r"):
            values[cells[0]] = float(cells[1])
    return values


def read_rows(case):
    with (RESULTS / f"t2_per_frame_{case}.csv").open(
            encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["frame"] = int(row["frame"])
        row["time_s"] = float(row["time_s"])
    return rows


def value(row, key):
    return None if row[key] == "" else float(row[key])


def read_manual():
    points = {}
    with MANUAL.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            points.setdefault(row["case"], []).append(
                (int(row["frame"]), float(row["manual_x_px"]),
                 float(row["manual_y_px"])))
    return points


def plot_case(case, rows, manual, params):
    times = [row["time_s"] for row in rows]
    steps = [b - a for a, b in zip(times, times[1:])]
    half = sorted(steps)[len(steps) // 2] / 2.0

    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for axis, key_direct, key_ema, key_kf, label in (
        (axes[0], "direct_x", "ema_x", "kf_x", "x (px)"),
        (axes[1], "direct_y", "ema_y", "kf_y", "y (px, down)"),
    ):
        direct = [(row["time_s"], value(row, key_direct))
                  for row in rows if value(row, key_direct) is not None]
        axis.scatter([item[0] for item in direct], [item[1] for item in direct],
                     s=16, color="tab:orange", label="direct", zorder=3)
        axis.plot(times, [value(row, key_ema) for row in rows],
                  "--", color="green", lw=1.5, label="EMA")
        axis.plot(times, [value(row, key_kf) for row in rows],
                  "-", color="tab:blue", lw=1.8, label="Kalman")
        predict = [row for row in rows if row["state"] == "predict"]
        axis.plot([row["time_s"] for row in predict],
                  [value(row, key_kf) for row in predict],
                  marker="v", linestyle="none", markerfacecolor="none",
                  markeredgecolor="tab:blue", markersize=8,
                  label="predict", zorder=4)
        manual_times = []
        manual_values = []
        for frame, manual_x, manual_y in manual.get(case, []):
            row = next(item for item in rows if item["frame"] == frame)
            manual_times.append(row["time_s"])
            manual_values.append(manual_x if key_direct.endswith("x") else manual_y)
        axis.plot(manual_times, manual_values, marker="*", linestyle="none",
                  color="black", markersize=10, label="manual", zorder=5)
        start, stop = BLACKOUT[case]
        start_time = next(row["time_s"] for row in rows if row["frame"] == start)
        stop_time = next(row["time_s"] for row in rows if row["frame"] == stop)
        axis.axvspan(start_time - half, stop_time + half, color="gray",
                     alpha=0.25, label="blackout")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)

    axes[0].set_title(
        f"case {case.upper()} tracking: alpha={params['alpha']:g}, "
        f"sigma_a={params['sigma_a']:g}, sigma_r={params['sigma_r']:g}")
    axes[1].set_xlabel("time (s)")
    axes[0].legend(ncol=5, fontsize=8, loc="best")
    figure.tight_layout()
    path = RESULTS / f"t2_track_{case}.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    print(f"已保存：{path}")


def segment_stats(case, rows):
    start, stop = BLACKOUT[case]
    groups = (
        (f"before ({rows[0]['frame']}–{start - 1})",
         [row for row in rows if row["frame"] < start]),
        (f"blackout ({start}–{stop})",
         [row for row in rows if start <= row["frame"] <= stop]),
        (f"after ({stop + 1}–{rows[-1]['frame']})",
         [row for row in rows if row["frame"] > stop]),
    )
    stats = []
    for label, group in groups:
        stats.append((
            label, len(group),
            sum(1 for row in group if row["direct_x"] != ""),
            sum(1 for row in group if row["ema_x"] != ""),
            sum(1 for row in group if row["kf_x"] != ""),
        ))
    return stats


def write_segments(all_stats):
    lines = [
        "# 任务二分段帧数",
        "",
        "| 片段 | 分段 | 帧数 | direct | EMA | Kalman |",
        "|---|---|---|---|---|---|",
    ]
    for case in CASES:
        for label, count, direct, ema, kalman in all_stats[case]:
            lines.append(f"| {case.upper()} | {label} | {count} | {direct} | "
                         f"{ema} | {kalman} |")
    path = ROOT / "work" / "t2_segments.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[2:]))
    print(f"已写入：{path}")


def main() -> int:
    params = read_params()
    manual = read_manual()
    all_stats = {}
    for case in CASES:
        rows = read_rows(case)
        plot_case(case, rows, manual, params)
        all_stats[case] = segment_stats(case, rows)
    write_segments(all_stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
