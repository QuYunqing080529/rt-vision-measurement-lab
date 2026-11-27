"""任务二（2/2）：两组测量噪声对照、选定设置、红车复验与提交材料。

用法：
    python3 scripts/task2_report.py

做的事：
1. 皮卡片段跑两组设置（只把测量噪声标准差加倍，即 R 变四倍）；
2. 按参考帧误差选一组，再用同一设置跑红车片段（参数不变）；
3. 写 results/task2_recovery_comparison.csv、task2_reference_errors.csv、
   task2_per_frame_a/b.csv，以及轨迹对照图与恢复首帧截图。
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import task2_track as tt  # noqa: E402
from lab.inputs import vehicle_case_files, vehicle_frames  # noqa: E402

RESULTS = Path("results")
WORK = Path("work")

BLACKOUT = {"a": (12, 19), "b": (10, 17)}
REFERENCE = {"a": (14, 18, 20), "b": (12, 16, 18)}
SETTINGS = [("1", 3.0), ("2", 6.0)]


def load_reference() -> dict:
    refs = {}
    with (RESULTS / "task2_reference_manual.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            refs[(row["case"], int(row["frame"]))] = (float(row["manual_x_px"]),
                                                      float(row["manual_y_px"]))
    return refs


def error(point, reference) -> float:
    if point is None:
        return float("nan")
    return float(np.hypot(point[0] - reference[0], point[1] - reference[1]))


def write_per_frame(result: dict, path: Path) -> None:
    tt.write_per_frame(result, path)


def plot_track(result: dict, path: Path) -> None:
    rows = result["rows"]
    t = [r.time_s for r in rows]
    case = result["case"]
    refs = load_reference()

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.4), sharex=True)
    for axis, (name, pick) in zip(axes, (("x", 0), ("y", 1))):
        axis.axvspan(rows[BLACKOUT[case][0] - 0].time_s,
                     rows[BLACKOUT[case][1] - 0].time_s, color="0.85", label="blackout")
        direct = [(r.time_s, r.direct[pick]) for r in rows if r.direct]
        ema = [(r.time_s, r.ema[pick]) for r in rows if r.ema]
        kal = [(r.time_s, r.kalman[pick]) for r in rows if r.kalman]
        axis.plot(*zip(*direct), "o", ms=4, color="tab:orange", label="direct")
        axis.plot(*zip(*ema), "--", lw=1.4, color="tab:green", label="EMA")
        axis.plot(*zip(*kal), "-", lw=1.6, color="tab:blue", label="Kalman")
        marks = [(r.time_s, r.kalman[pick], r.state) for r in rows
                 if r.state == "predict" and r.kalman]
        if marks:
            axis.plot([m[0] for m in marks], [m[1] for m in marks], "v", ms=5,
                      mfc="none", mec="tab:blue", label="pure predict")
        ts = [rows[f].time_s for (c, f) in refs if c == case]
        vs = [refs[(c, f)][pick] for (c, f) in refs if c == case]
        axis.plot(ts, vs, "k*", ms=11, label="manual reference")
        axis.set_ylabel(f"{name} (px)")
        axis.grid(alpha=0.3)
    axes[0].legend(loc="best", fontsize=8, ncol=2)
    axes[0].set_title(f"case {case}: direct vs EMA vs Kalman ({result['params'].describe()})",
                      fontsize=9)
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def recovery_snapshot(result: dict, params_label: str, path: Path) -> None:
    case = result["case"]
    frame_index = REFERENCE[case][2]
    rows = {r.frame: r for r in result["rows"]}
    row = rows[frame_index]
    folder = vehicle_case_files(case)
    cap = cv2.VideoCapture(str(folder / f"{case}_clean.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("取不到恢复首帧")

    for k, cand in enumerate(row_candidates(case, frame_index)):
        x1, y1, x2, y2 = cand
        colour = (140, 140, 140)
        if row.chosen_index == k:
            colour = (0, 220, 0)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), colour, 3)
            cv2.putText(frame, "re-attached", (int(x1) + 4, int(y1) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
        else:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), colour, 1)

    def marker(point, colour, shape):
        if point is None:
            return
        x, y = int(round(point[0])), int(round(point[1]))
        if shape == "cross":
            cv2.drawMarker(frame, (x, y), colour, cv2.MARKER_CROSS, 22, 2)
        elif shape == "circle":
            cv2.circle(frame, (x, y), 10, colour, 2)
        else:
            cv2.drawMarker(frame, (x, y), colour, cv2.MARKER_DIAMOND, 16, 2)

    marker(row.pred, (170, 170, 170), "diamond")
    marker(row.obs, (0, 140, 255), "circle")
    marker(row.kalman, (255, 80, 0), "cross")

    lines = [f"{case} frame {row.frame} (source {row.source_frame})  {params_label}",
             "orange circle = observation, grey diamond = prediction, blue cross = Kalman"]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (12, 26 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (12, 26 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), frame)


def row_candidates(case: str, frame_index: int):
    folder = vehicle_case_files(case)
    for info in vehicle_frames(case, folder):
        if info.index == frame_index:
            return [c.xyxy for c in info.candidates]
    return []


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    refs = load_reference()

    # ---- 1. 皮卡上两组设置 ----
    runs = {}
    for label, r_sigma in SETTINGS:
        params = tt.Params(r_sigma=r_sigma)
        runs[label] = tt.run_case("a", params)
        print(f"设置 {label}: {params.describe()}")
        for frame in REFERENCE["a"]:
            row = runs[label]["rows"][frame]
            reference = refs[("a", frame)]
            print(f"  f{frame}: 观测={fmt(row.obs)} 预测={fmt(row.pred)} 修正={fmt(row.kalman)}"
                  f"  误差 direct={error(row.direct, reference):5.1f}"
                  f" ema={error(row.ema, reference):5.1f}"
                  f" kf={error(row.kalman, reference):5.1f}")

    scores = {}
    for label, _ in SETTINGS:
        errs = [error(runs[label]["rows"][f].kalman, refs[("a", f)]) for f in REFERENCE["a"]]
        scores[label] = float(np.sqrt(np.mean(np.square(errs))))
        print(f"设置 {label} 三个参考帧的卡尔曼 RMS 误差 = {scores[label]:.2f} px")
    chosen = min(scores, key=scores.get)
    print(f"-> 选定设置 {chosen}（作为红车复验沿用）\n")

    with (RESULTS / "task2_recovery_comparison.csv").open("w", encoding="utf-8",
                                                          newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["setting", "case", "frame", "pred_x_px", "pred_y_px", "obs_x_px",
                         "obs_y_px", "corrected_x_px", "corrected_y_px", "selected_for_b"])
        for label, _ in SETTINGS:
            row = runs[label]["rows"][REFERENCE["a"][2]]
            writer.writerow([label, "a", row.frame,
                             *pair(row.pred), *pair(row.obs), *pair(row.kalman),
                             1 if label == chosen else 0])

    # ---- 2. 红车复验（参数不变） ----
    params = tt.Params(r_sigma=dict(SETTINGS)[chosen])
    run_b = tt.run_case("b", params)
    print(f"红车复验：{params.describe()}")
    for frame in REFERENCE["b"]:
        row = run_b["rows"][frame]
        reference = refs[("b", frame)]
        print(f"  f{frame}: 观测={fmt(row.obs)} 预测={fmt(row.pred)} 修正={fmt(row.kalman)}"
              f"  误差 direct={error(row.direct, reference):5.1f}"
              f" ema={error(row.ema, reference):5.1f}"
              f" kf={error(row.kalman, reference):5.1f}")

    # ---- 3. 参考帧误差表 ----
    rows_out = []
    for case, result in (("a", runs[chosen]), ("b", run_b)):
        for frame in REFERENCE[case]:
            row = result["rows"][frame]
            reference = refs[(case, frame)]
            stage = "blackout" if BLACKOUT[case][0] <= frame <= BLACKOUT[case][1] else "recovery"
            rows_out.append([case, frame, stage, f"{reference[0]:.1f}", f"{reference[1]:.1f}",
                             "" if row.direct is None else f"{error(row.direct, reference):.1f}",
                             f"{error(row.ema, reference):.1f}",
                             f"{error(row.kalman, reference):.1f}"])
    with (RESULTS / "task2_reference_errors.csv").open("w", encoding="utf-8",
                                                       newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "frame", "stage", "manual_x_px", "manual_y_px",
                         "direct_error_px", "ema_error_px", "kalman_error_px"])
        writer.writerows(rows_out)

    # ---- 4. 逐帧表、图与截图 ----
    write_per_frame(runs[chosen], RESULTS / "task2_per_frame_a.csv")
    write_per_frame(run_b, RESULTS / "task2_per_frame_b.csv")
    plot_track(runs[chosen], RESULTS / "task2_track_a.png")
    plot_track(run_b, RESULTS / "task2_track_b.png")
    recovery_snapshot(runs[chosen], f"setting {chosen} (R={params.r_sigma ** 2:g})",
                      RESULTS / "task2_recovery_a.png")
    recovery_snapshot(run_b, f"setting {chosen} reused (R={params.r_sigma ** 2:g})",
                      RESULTS / "task2_recovery_b.png")

    # ---- 5. 分段有效输出帧数 ----
    print("\n分段有效输出帧数：")
    for case, result in (("a", runs[chosen]), ("b", run_b)):
        frames = result["rows"]
        lo, hi = BLACKOUT[case]
        seg_blk = [r for r in frames if lo <= r.frame <= hi]
        seg_pre = [r for r in frames if r.frame < lo]
        seg_post = [r for r in frames if r.frame > hi]
        for name, seg in (("黑屏段", seg_blk), ("黑屏前", seg_pre), ("恢复后", seg_post)):
            def count(key):
                return sum(1 for r in seg if getattr(r, key) is not None)
            print(f"  {case} {name}({len(seg)} 帧): direct={count('direct')} "
                  f"ema={count('ema')} kalman={count('kalman')}")


def pair(point) -> tuple[str, str]:
    if point is None:
        return ("", "")
    return (f"{point[0]:.2f}", f"{point[1]:.2f}")


def fmt(point) -> str:
    return "        none      " if point is None else f"({point[0]:7.1f},{point[1]:6.1f})"


if __name__ == "__main__":
    main()
