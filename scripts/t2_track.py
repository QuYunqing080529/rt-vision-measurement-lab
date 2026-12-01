"""任务二：直接输出、EMA 与线性卡尔曼三种逐帧估计。"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lab.inputs import vehicle_case_files, vehicle_frames

import t2_segments as segments_module

ALPHA = 0.60
# 只用皮卡段(A)的二次项估计：max(796.15, 1253.85) = 1253.85 -> 1254
SIGMA_A = 1254.0
SIGMA_R = 1.5
P0_POS = 20.0
P0_VEL = 1000.0
GATE_MIN = 100.0
# 尺度一致性门限：候选框面积与上一次观测面积之比必须落在该区间，
# 用于在长缺测、预测漂移时拒绝远处的小目标（距离门限对此无能为力）。
# 面积窗口分成两层：
#   1) 相对"按线性深度模型外推的期望面积"：面积 ∝ 1/Z²，Z 随时间线性增长，
#      因此 1/√面积 与帧号成线性，用最近若干次观测拟合后外推；
#   2) 相对"最后一次观测面积"的粗边界，防止外推发散。
# 实测：红车缺测 13 帧时面积降到上次的 0.38、19 帧时 0.28；
#       远处小车约 0.13、前景大车约 4 倍，两层都能挡住。
SIZE_RATIO = (0.50, 2.00)
SIZE_RATIO_COARSE = (0.10, 4.00)
# 门限上限：避免长期缺测后门限无限放大，把无关目标也纳入。
GATE_MAX = 200.0

TARGET_CENTER = {"a": (1003.1, 521.0), "b": (683.8, 473.5)}


def measurement_segments(rows):
    """由实际有观测的帧推出连续区间，供噪声拟合使用（不写死帧号）。"""
    segments = []
    start = previous = None
    for row in rows:
        if row["obs"] is None:
            if start is not None:
                segments.append((start, previous))
                start = None
            continue
        if start is None:
            start = row["frame"]
        elif row["frame"] - previous > 1:
            segments.append((start, previous))
            start = row["frame"]
        previous = row["frame"]
    if start is not None:
        segments.append((start, previous))
    return segments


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


def expected_area(history, frame):
    """按"1/√面积 与帧号线性"外推该帧的期望面积；历史不足或趋势不成立时返回 None。"""
    points = history[-8:]
    if len(points) < 3:
        return None
    frames = np.array([point[0] for point in points], dtype=float)
    roots = 1.0 / np.sqrt([point[1] for point in points])
    design = np.vstack([frames, np.ones_like(frames)]).T
    (slope, intercept), *_ = np.linalg.lstsq(design, roots, rcond=None)
    if slope <= 0:
        return None
    value = slope * frame + intercept
    if value <= 1e-6:
        return None
    return float(1.0 / (value * value))


def associate(candidates, predicted, gate, last_area=None, expected=None):
    """先筛距离，再筛尺度一致性；都不满足则本帧判缺测（宁缺勿错）。"""
    best = None
    best_index = None
    best_distance = float("inf")
    rejected_by_size = 0
    for index, detection in enumerate(candidates):
        center_x, center_y = detection.center
        distance = float(np.hypot(center_x - predicted[0], center_y - predicted[1]))
        if distance > gate:
            continue
        x1, y1, x2, y2 = detection.xyxy
        area = max((x2 - x1) * (y2 - y1), 1e-6)
        if expected:
            if not (SIZE_RATIO[0] <= area / expected <= SIZE_RATIO[1]):
                rejected_by_size += 1
                continue
        if last_area:
            if not (SIZE_RATIO_COARSE[0] <= area / last_area <= SIZE_RATIO_COARSE[1]):
                rejected_by_size += 1
                continue
        if distance < best_distance:
            best, best_index, best_distance = (center_x, center_y), index, distance
    return best, best_index, rejected_by_size


def track_frames(case, alpha, sigma_a, sigma_r, p0_pos, p0_vel, gate_min,
                 observations=None, folder=None):
    folder = Path(folder) if folder else vehicle_case_files(case)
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

    last_area = None
    area_history = []
    rows = []
    previous_time = None
    for index, frame in enumerate(frames):
        dt = 0.0 if previous_time is None else frame.time_s - previous_time
        previous_time = frame.time_s

        state = transition(dt) @ state
        covariance = (transition(dt) @ covariance @ transition(dt).T
                      + process_noise(dt, sigma_a))
        position_covariance = measurement_matrix @ covariance @ measurement_matrix.T
        innovation_covariance = position_covariance + measurement_noise
        # 关联门限只用状态不确定度，不含 R：这样改 R 不会改变观测序列。
        gate = min(max(gate_min, 3.0 * np.sqrt(float(np.trace(position_covariance)))),
                   GATE_MAX)
        predicted = (float(state[0]), float(state[2]))

        observation = None
        chosen = None
        rejected = 0
        if observations is not None:
            # 固定观测表模式：关联与滤波器解耦，两组 R 看到完全相同的观测
            observation, chosen = observations.get(frame.index, (None, None))
        elif not frame.blackout and frame.candidates:
            observation, chosen, rejected = associate(
                frame.candidates, predicted, gate, last_area,
                expected_area(area_history, frame.index))
        if observation is not None:
            innovation = np.array([observation[0] - state[0],
                                   observation[1] - state[2]])
            gain = covariance @ measurement_matrix.T @ np.linalg.inv(innovation_covariance)
            state = state + gain @ innovation
            covariance = (np.eye(4) - gain @ measurement_matrix) @ covariance
            ema = alpha * np.array(observation) + (1.0 - alpha) * ema
            if chosen is not None and 0 <= chosen < len(frame.candidates):
                x1, y1, x2, y2 = frame.candidates[chosen].xyxy
                last_area = max((x2 - x1) * (y2 - y1), 1e-6)
                area_history.append((frame.index, last_area))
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
            "rejected_by_size": rejected,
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
    for low, high in measurement_segments(rows):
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
    return segments_module.manual_centers()


def load_observations(path):
    """读固定观测表：frame -> (中心, 候选序号)。"""
    table = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            frame = int(row["frame"])
            if row["obs_x"] == "":
                table[frame] = (None, None)
            else:
                chosen = int(row["chosen"]) if row["chosen"] != "" else None
                table[frame] = ((float(row["obs_x"]), float(row["obs_y"])), chosen)
    return table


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
            "chosen", "kf_diag_gate_px", "obs_x", "obs_y", "direct_x", "direct_y",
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
    ranges = segments_module.blackout_ranges(rows)
    key = segments_module.recovery_frame(rows)
    if key is None:
        print("  恢复帧：未找到（黑屏之后没有可用观测）")
    else:
        row = next(item for item in rows if item["frame"] == key)
        print(f"  恢复首帧 {key}：kf_pred=({point(row['pred'])}), "
              f"obs=({point(row['obs'])}), kf=({point(row['kf'])})")
        manual = centers.get((case, key))
        if manual is None:
            print("    （该帧没有人工中心，跳过误差计算）")
        else:
            manual = np.array(manual)
            for label, value in (("kf_pred", row["pred"]), ("obs", row["obs"]),
                                 ("kf", row["kf"])):
                if value is None:
                    print(f"    |{label}-manual| = 缺测（留空）")
                    continue
                print(f"    |{label}-manual| = "
                      f"{float(np.linalg.norm(np.array(value) - manual)):.3f} px")
    if ranges:
        blackout_first = ranges[0][0]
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
    parser.add_argument("--observations", default="",
                        help="固定观测表（scripts/t2_observations.py 生成）；给了就完全跳过关联")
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
    chosen_sigma_a = measured["a"]["sigma_a"]
    print(f"σ_a 参数取值：只用皮卡段 A 的二次项 {chosen_sigma_a:.2f} px/s²"
          f"（SIGMA_A={SIGMA_A:g}）；红车段 {measured['b']['sigma_a']:.2f} 仅参考，不参与选参")

    table = load_observations(args.observations) if args.observations else None
    if table is not None:
        print(f"固定观测表：{args.observations}（{sum(1 for v in table.values() if v[0])} 帧有观测）")
    rows = track_frames(args.case, args.alpha, args.sigma_a, args.r_sigma,
                        args.p0_pos, args.p0_vel, args.gate_min, observations=table)
    run(args.case, rows, args.out)

    a_stats, b_stats = measured["a"], measured["b"]
    params = ROOT / "work" / "t2_params.md"
    lines = [
        "# 任务二参数",
        "",
        "| 参数 | 取值 | 依据 |",
        "|---|---|---|",
        f"| alpha | {args.alpha:g} | 先验设定，未调优；30 fps 下约 2 帧时间常数 |",
        f"| sigma_a | {args.sigma_a:g} | 只用皮卡段 A 定参：二次项×2 取 x "
        f"{a_stats['sigma_ax']:.2f} / y {a_stats['sigma_ay']:.2f} 的较大值 "
        f"{chosen_sigma_a:.2f}；红车段 {b_stats['sigma_a']:.2f} 仅参考，不参与选参 |",
        f"| sigma_r | {args.r_sigma:g} | 二次拟合残差 RMS：A ({a_stats['sigma_rx']:.3f}, "
        f"{a_stats['sigma_ry']:.3f})、B ({b_stats['sigma_rx']:.3f}, "
        f"{b_stats['sigma_ry']:.3f}) px，取上界约 1.5 |",
        f"| p0_pos | {args.p0_pos:g} | 初始位置不确定度（px） |",
        f"| p0_vel | {args.p0_vel:g} | 首帧→次帧位移/dt：A {a_stats['displacement']:.3f} px / "
        f"{a_stats['dt']:.6f} s = {a_stats['speed']:.1f} px/s，"
        f"B {b_stats['displacement']:.3f} px / {b_stats['dt']:.6f} s = "
        f"{b_stats['speed']:.1f} px/s，取 1000（≥200） |",
        f"| gate_min | {args.gate_min:g} | **卡尔曼诊断门限的下限**（px），仅记录在逐帧表 "
        f"`kf_diag_gate_px` 列；不参与正式关联（正式关联固定 200 px）。"
        f"该诊断值随 R 变化（A 段恢复帧 108.890 / 118.659 px） |",
        "",
        "## 运动模型与噪声（便于独立复核）",
        "",
        "状态 `x = [x, vx, y, vy]^T`，匀速模型，dt 为本帧与上一帧时间差（30 fps 时 dt≈0.0333 s）：",
        "",
        "```",
        "F(dt) = [[1, dt, 0,  0 ],      H = [[1,0,0,0],",
        "         [0, 1,  0,  0 ],           [0,0,1,0]]",
        "         [0, 0,  1, dt],",
        "         [0, 0,  0,  1 ]]",
        "",
        f"Q(dt) = sigma_a^2 * [[dt^4/4, dt^3/2,      0,      0],   sigma_a = {args.sigma_a:g} px/s^2",
        "                     [dt^3/2, dt^2,        0,      0],",
        "                     [0,      0,      dt^4/4, dt^3/2],",
        "                     [0,      0,      dt^3/2, dt^2  ]]",
        "```",
        "",
        "两组 R 对照（只改 R，其余完全一致；观测来自同一张固定观测表）：",
        "",
        "```",
        f"设置 1：R = sigma_r^2 * I = {args.r_sigma ** 2:g} * I   (sigma_r = {args.r_sigma:g})",
        "设置 2：R = 9.0 * I                     (sigma_r = 3)",
        f"P0   = diag({args.p0_pos ** 2:g}, {args.p0_vel ** 2:g}, "
        f"{args.p0_pos ** 2:g}, {args.p0_vel ** 2:g})",
        "```",
        "",
        "## 关联口径（正式结果使用固定观测表）",
        "",
        "- 观测由 `scripts/t2_observations.py` 生成：只用最近两次观测做线性外推，距离门限固定 200 px，",
        "  再过两层面积门限（候选面积 / 期望面积 ∈ [0.50, 2.00]，候选面积 / 上次观测面积 ∈ [0.10, 4.00]），",
        "  通过后取最近邻。",
        "- 该口径不使用卡尔曼状态，因此两组 R 看到完全相同的观测序列。",
        "- 卡尔曼路径内另有 3√trace(H P Hᵀ) 门限（上限 200 px），仅作诊断，不参与正式观测的关联。",
    ]
    params.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"参数已写入：{params}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
