"""任务二：直接输出、EMA 与线性卡尔曼三种逐帧估计。"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lab.inputs import vehicle_case_files, vehicle_frames

ALPHA = 0.60
SIGMA_A = 1422.0
SIGMA_R = 1.5
P0_POS = 20.0
P0_VEL = 1000.0
GATE_MIN = 100.0

TARGET_CENTER = {"a": (1003.1, 521.0), "b": (683.8, 473.5)}
KEY_FRAME = {"a": 20, "b": 18}
BLACKOUT_FIRST = {"a": 12, "b": 10}
SEGMENTS = {"a": ((0, 11), (20, 35)), "b": ((0, 9), (18, 36))}
MANUAL_CSV = ROOT / "work" / "t2_reference_manual.csv"


def self_check():
    predicted = 1.50 + (-0.20) * 0.10
    corrected = predicted + 0.40 * (1.51 - predicted)
    print(f"自检：预测值 {predicted:.3f}，修正值 {corrected:.3f}")


def transition(dt):
    return np.array([
        [1.0, dt, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, dt],
        [0.0, 0.0, 0.0, 1.0],
    ])


def process_noise(dt, sigma_a):
    block = sigma_a ** 2 * np.array([
        [dt ** 4 / 4.0, dt ** 3 / 2.0],
        [dt ** 3 / 2.0, dt ** 2],
    ])
    return np.block([
        [block, np.zeros((2, 2))],
        [np.zeros((2, 2)), block],
    ])


def associate(candidates, predicted, gate):
    best = None
    best_index = None
    best_distance = float("inf")
    for index, detection in enumerate(candidates):
        center_x, center_y = detection.center
        distance = float(np.hypot(center_x - predicted[0], center_y - predicted[1]))
        if distance <= gate and distance < best_distance:
            best, best_index, best_distance = (center_x, center_y), index, distance
    return best, best_index


def track_frames(case, alpha, sigma_a, sigma_r, p0_pos, p0_vel, gate_min):
    folder = vehicle_case_files(case)
    frames = vehicle_frames(case, folder)
    if not frames:
        raise ValueError(f"片段 {case} 没有帧")
    first = frames[0]
    if not first.candidates:
        raise ValueError(f"片段 {case} 首帧没有候选")

    target = TARGET_CENTER[case]
    initial = min(first.candidates,
                  key=lambda d: np.hypot(d.center[0] - target[0],
                                         d.center[1] - target[1])).center
    state = np.array([initial[0], 0.0, initial[1], 0.0])
    covariance = np.diag([p0_pos ** 2, p0_vel ** 2, p0_pos ** 2, p0_vel ** 2])
    measurement_matrix = np.array([[1.0, 0.0, 0.0, 0.0],
                                   [0.0, 0.0, 1.0, 0.0]])
    measurement_noise = np.eye(2) * sigma_r ** 2
    ema = np.array(initial, dtype=float)

    rows = []
    previous_time = None
    for index, frame in enumerate(frames):
        dt = 0.0 if previous_time is None else frame.time_s - previous_time
        previous_time = frame.time_s

        state = transition(dt) @ state
        covariance = (transition(dt) @ covariance @ transition(dt).T
                      + process_noise(dt, sigma_a))
        innovation_covariance = (measurement_matrix @ covariance
                                 @ measurement_matrix.T + measurement_noise)
        gate = max(gate_min, 3.0 * np.sqrt(float(np.trace(innovation_covariance))))
        predicted = (float(state[0]), float(state[2]))

        observation = None
        chosen = None
        if not frame.blackout and frame.candidates:
            observation, chosen = associate(frame.candidates, predicted, gate)
        if observation is not None:
            innovation = np.array([observation[0] - state[0],
                                   observation[1] - state[2]])
            gain = covariance @ measurement_matrix.T @ np.linalg.inv(innovation_covariance)
            state = state + gain @ innovation
            covariance = (np.eye(4) - gain @ measurement_matrix) @ covariance
            ema = alpha * np.array(observation) + (1.0 - alpha) * ema
            label = "init" if index == 0 else "correct"
        else:
            label = "init" if index == 0 else "predict"

        rows.append({
            "frame": frame.index,
            "source_frame": frame.source_index,
            "time_s": frame.time_s,
            "blackout": int(frame.blackout),
            "candidates": len(frame.candidates),
            "chosen": chosen,
            "gate": gate,
            "obs": observation,
            "direct": observation,
            "ema": (float(ema[0]), float(ema[1])),
            "pred": predicted,
            "kf": (float(state[0]), float(state[2])),
            "state": label,
        })
    return rows


def measure_noise(case):
    """二次拟合残差估 sigma_r，二次项系数×2 估 sigma_a。"""
    rows = track_frames(case, ALPHA, SIGMA_A, SIGMA_R, P0_POS, P0_VEL, GATE_MIN)
    series = {row["frame"]: (row["time_s"], row["obs"][0], row["obs"][1])
              for row in rows if row["obs"] is not None}
    residuals_x = []
    residuals_y = []
    quadratic_x = []
    quadratic_y = []
    for low, high in SEGMENTS[case]:
        frames = [frame for frame in sorted(series) if low <= frame <= high]
        times = np.array([series[frame][0] for frame in frames])
        xs = np.array([series[frame][1] for frame in frames])
        ys = np.array([series[frame][2] for frame in frames])
        coefficient_x = np.polyfit(times, xs, 2)
        coefficient_y = np.polyfit(times, ys, 2)
        residuals_x.extend(xs - np.polyval(coefficient_x, times))
        residuals_y.extend(ys - np.polyval(coefficient_y, times))
        quadratic_x.append(abs(2.0 * coefficient_x[0]))
        quadratic_y.append(abs(2.0 * coefficient_y[0]))
    sigma_ax = max(quadratic_x)
    sigma_ay = max(quadratic_y)
    sigma_a = max(sigma_ax, sigma_ay)
    first = series[0]
    second = series[1]
    displacement = float(np.hypot(second[1] - first[1], second[2] - first[2]))
    dt = second[0] - first[0]
    return {
        "sigma_rx": float(np.sqrt(np.mean(np.square(residuals_x)))),
        "sigma_ry": float(np.sqrt(np.mean(np.square(residuals_y)))),
        "sigma_ax": float(sigma_ax),
        "sigma_ay": float(sigma_ay),
        "sigma_a": float(sigma_a),
        "displacement": displacement,
        "dt": dt,
        "speed": displacement / dt,
    }


def manual_centers():
    centers = {}
    with MANUAL_CSV.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            centers[(row["case"], int(row["frame"]))] = (
                float(row["manual_x_px"]), float(row["manual_y_px"]))
    return centers


def point(value):
    return "" if value is None else f"{value[0]:.3f}, {value[1]:.3f}"


def run(case, rows, out_path=None):
    output = (Path(out_path) if out_path
              else ROOT / "results" / f"t2_per_frame_{case}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "frame", "source_frame", "time_s", "blackout", "candidates",
            "chosen", "gate_px", "obs_x", "obs_y", "direct_x", "direct_y",
            "ema_x", "ema_y", "kf_pred_x", "kf_pred_y", "kf_x", "kf_y", "state",
        ])
        for row in rows:
            writer.writerow([
                row["frame"], row["source_frame"], f"{row['time_s']:.6f}",
                row["blackout"], row["candidates"],
                "" if row["chosen"] is None else row["chosen"],
                f"{row['gate']:.3f}",
                "" if row["obs"] is None else f"{row['obs'][0]:.3f}",
                "" if row["obs"] is None else f"{row['obs'][1]:.3f}",
                "" if row["direct"] is None else f"{row['direct'][0]:.3f}",
                "" if row["direct"] is None else f"{row['direct'][1]:.3f}",
                f"{row['ema'][0]:.3f}", f"{row['ema'][1]:.3f}",
                f"{row['pred'][0]:.3f}", f"{row['pred'][1]:.3f}",
                f"{row['kf'][0]:.3f}", f"{row['kf'][1]:.3f}",
                row["state"],
            ])

    blackout_count = sum(row["blackout"] for row in rows)
    observation_count = sum(1 for row in rows if row["obs"] is not None)
    predictions = [row["frame"] for row in rows if row["state"] == "predict"]
    print(f"案例 {case}：总帧数 {len(rows)}，黑屏帧数 {blackout_count}，"
          f"有观测帧数 {observation_count}")
    print(f"  直接输出 {observation_count} 帧，EMA {len(rows)} 帧，"
          f"KF {len(rows)} 帧")
    print(f"  纯预测帧：{predictions if predictions else '无'}")
    print(f"  CSV 行数：{len(rows)} 数据行，{len(rows) + 1} 行含表头")

    centers = manual_centers()
    key = KEY_FRAME[case]
    row = next(item for item in rows if item["frame"] == key)
    manual = np.array(centers[(case, key)])
    print(f"  关键帧 {key}：kf_pred=({point(row['pred'])}), "
          f"obs=({point(row['obs'])}), kf=({point(row['kf'])})")
    for label, value in (("kf_pred", row["pred"]), ("obs", row["obs"]),
                         ("kf", row["kf"])):
        distance = float(np.linalg.norm(np.array(value) - manual))
        print(f"    |{label}-manual| = {distance:.3f} px")

    blackout_first = BLACKOUT_FIRST[case]
    blackout_row = next(item for item in rows if item["frame"] == blackout_first)
    print(f"  黑屏首帧 {blackout_first}：kf_pred="
          f"({point(blackout_row['pred'])})")
    print(f"  已写入：{output}")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("a", "b"), required=True)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--sigma-a", type=float, default=SIGMA_A)
    parser.add_argument("--r-sigma", type=float, default=SIGMA_R)
    parser.add_argument("--p0-pos", type=float, default=P0_POS)
    parser.add_argument("--p0-vel", type=float, default=P0_VEL)
    parser.add_argument("--gate-min", type=float, default=GATE_MIN)
    parser.add_argument("--out", default=None,
                        help="逐帧表路径，默认 results/t2_per_frame_<case>.csv")
    args = parser.parse_args()

    self_check()
    measured = {case: measure_noise(case) for case in ("a", "b")}
    for case in ("a", "b"):
        stats = measured[case]
        print(f"噪声估计 {case}：σ_r(x)={stats['sigma_rx']:.3f} px，"
              f"σ_r(y)={stats['sigma_ry']:.3f} px；"
              f"σ_a 2a_x={stats['sigma_ax']:.2f}，2a_y={stats['sigma_ay']:.2f}，"
              f"取较大者 {stats['sigma_a']:.2f} px/s²；"
              f"首帧→次帧 {stats['displacement']:.3f} px / {stats['dt']:.6f} s "
              f"= {stats['speed']:.1f} px/s")
    chosen_sigma_a = max(measured["a"]["sigma_a"], measured["b"]["sigma_a"])
    print(f"σ_a 参数取值：两段较大者 {chosen_sigma_a:.2f} px/s²"
          f"（SIGMA_A={SIGMA_A:g}）")

    rows = track_frames(args.case, args.alpha, args.sigma_a, args.r_sigma,
                        args.p0_pos, args.p0_vel, args.gate_min)
    run(args.case, rows, args.out)

    a_stats, b_stats = measured["a"], measured["b"]
    params = ROOT / "work" / "t2_params.md"
    lines = [
        "# 任务二参数",
        "",
        "| 参数 | 取值 | 依据 |",
        "|---|---|---|",
        f"| alpha | {args.alpha:g} | EMA 平滑权重，1 为不平滑、越小滞后越大 |",
        f"| sigma_a | {args.sigma_a:g} | 二次拟合二次项系数×2：A (x {a_stats['sigma_ax']:.2f}, "
        f"y {a_stats['sigma_ay']:.2f})、B (x {b_stats['sigma_ax']:.2f}, "
        f"y {b_stats['sigma_ay']:.2f}) px/s²，x/y 取较大者、两段再取较大 "
        f"{chosen_sigma_a:.2f}，取 {args.sigma_a:g} |",
        f"| sigma_r | {args.r_sigma:g} | 二次拟合残差 RMS：A ({a_stats['sigma_rx']:.3f}, "
        f"{a_stats['sigma_ry']:.3f})、B ({b_stats['sigma_rx']:.3f}, "
        f"{b_stats['sigma_ry']:.3f}) px，取上界约 1.5 |",
        f"| p0_pos | {args.p0_pos:g} | 初始位置不确定度（px） |",
        f"| p0_vel | {args.p0_vel:g} | 首帧→次帧位移/dt：A {a_stats['displacement']:.3f} px / "
        f"{a_stats['dt']:.6f} s = {a_stats['speed']:.1f} px/s，"
        f"B {b_stats['displacement']:.3f} px / {b_stats['dt']:.6f} s = "
        f"{b_stats['speed']:.1f} px/s，取 1000（≥200） |",
        f"| gate_min | {args.gate_min:g} | 关联门限下限（px），黑屏后预测偏差可达数十像素 |",
    ]
    params.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"参数已写入：{params}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
