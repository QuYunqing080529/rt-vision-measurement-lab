"""任务二（1/2）：黑屏前后的车辆轨迹估计（直接输出 / 指数平滑 / 线性卡尔曼）。

用法：
    python3 scripts/task2_track.py --case a
    python3 scripts/task2_track.py --case a --r-sigma 6
    python3 scripts/task2_track.py --case b --out work/b_second.csv

三种方法共用同一条“目标观测序列”：
  1) 每帧先用上一帧的估计 + 匀速模型预测位置（卡尔曼预测值同时用于关联）；
  2) 用输入的时间戳、缺测标记和候选框做目标关联：只接受落在门限内的最近候选；
  3) 有关联结果才更新观测，缺测帧只预测。
估计只使用当前及以前的帧，不使用未来帧，也不使用清晰视频。

状态向量 x = [cx, vx, cy, vy]（像素、像素/秒），观测 z = [cx, cy]（像素）。
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab.inputs import vehicle_case_files, vehicle_frames  # noqa: E402

# 初始目标：第 0 帧按片段的图示位置圈定（A 右侧深色皮卡，B 画面中部红车）
INIT_POINT = {"a": (1003.0, 521.0), "b": (683.8, 473.5)}


@dataclass
class Params:
    alpha: float = 0.35        # 指数平滑权重
    sigma_a: float = 800.0     # 加速度噪声标准差 px/s²，用于构造 Q（由片段观测拟合得到）
    r_sigma: float = 3.0       # 测量噪声标准差 px，R = r_sigma² · I
    p0_pos: float = 8.0        # P₀ 位置标准差 px
    p0_vel: float = 600.0      # P₀ 速度标准差 px/s
    gate_min: float = 30.0     # 关联门限下限 px
    gate_k: float = 3.0        # 门限 = gate_k · 新息标准差

    def describe(self) -> str:
        return (f"alpha={self.alpha}  sigma_a={self.sigma_a:g} (Q)  "
                f"R={self.r_sigma ** 2:g} (sigma_r={self.r_sigma:g})  "
                f"P0=diag({self.p0_pos ** 2:g},{self.p0_vel ** 2:g})  "
                f"gate=max({self.gate_min:g}, {self.gate_k:g}σ)")


@dataclass
class Row:
    frame: int
    source_frame: int
    time_s: float
    blackout: bool
    obs: tuple[float, float] | None
    direct: tuple[float, float] | None
    ema: tuple[float, float] | None
    pred: tuple[float, float] | None
    kalman: tuple[float, float] | None
    state: str
    gate_px: float = 0.0
    candidates: int = 0
    chosen_index: int = -1


def _transition(dt: float) -> np.ndarray:
    return np.array([[1.0, dt, 0.0, 0.0],
                     [0.0, 1.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0, dt],
                     [0.0, 0.0, 0.0, 1.0]])


def _process(dt: float, sigma_a: float) -> np.ndarray:
    """连续白噪声加速度模型：Q = σ_a² · [[dt⁴/4, dt³/2], [dt³/2, dt²]]（每轴）。"""
    q = sigma_a ** 2
    block = np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0],
                      [dt ** 3 / 2.0, dt ** 2]])
    return q * np.block([[block, np.zeros((2, 2))], [np.zeros((2, 2)), block]])


def run_case(case: str, params: Params, init_xy: tuple[float, float] | None = None) -> dict:
    folder = vehicle_case_files(case)
    frames = vehicle_frames(case, folder)
    init_xy = init_xy or INIT_POINT[case]

    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    R = np.eye(2) * params.r_sigma ** 2
    P0 = np.diag([params.p0_pos ** 2, params.p0_vel ** 2,
                  params.p0_pos ** 2, params.p0_vel ** 2])

    kf = None                      # x, P
    ema = None
    prev_time = None
    rows: list[Row] = []
    initialised = False

    for info in frames:
        dt = 0.0 if prev_time is None else max(info.time_s - prev_time, 0.0)
        prev_time = info.time_s

        # ---- 预测 ----
        if kf is None:
            pred_xy = None
            gate = 0.0
            innovation_sigma = None
        else:
            F = _transition(dt)
            x = F @ kf[0]
            P = F @ kf[1] @ F.T + _process(dt, params.sigma_a)
            kf = (x, P)
            pred_xy = (float(x[0]), float(x[2]))
            S = H @ P @ H.T + R
            innovation_sigma = float(np.sqrt(np.trace(S)))
            gate = max(params.gate_min, params.gate_k * innovation_sigma)

        # ---- 目标关联 ----
        obs = None
        chosen = -1
        if not info.blackout and info.candidates:
            centres = [c.center for c in info.candidates]
            if not initialised and pred_xy is None:
                chosen = int(np.argmin([np.hypot(cx - init_xy[0], cy - init_xy[1])
                                        for cx, cy in centres]))
            elif pred_xy is not None:
                distances = [float(np.hypot(cx - pred_xy[0], cy - pred_xy[1]))
                             for cx, cy in centres]
                best = int(np.argmin(distances))
                if distances[best] <= gate:
                    chosen = best
            if chosen >= 0:
                obs = centres[chosen]

        # ---- 更新 ----
        if kf is None:
            if obs is not None:
                kf = (np.array([obs[0], 0.0, obs[1], 0.0]), P0.copy())
                ema = np.array(obs, dtype=float)
                initialised = True
        elif obs is not None:
            z = np.array(obs, dtype=float)
            S = H @ kf[1] @ H.T + R
            K = kf[1] @ H.T @ np.linalg.inv(S)
            x = kf[0] + K @ (z - H @ kf[0])
            P = (np.eye(4) - K @ H) @ kf[1]
            kf = (x, P)
            ema = params.alpha * z + (1.0 - params.alpha) * ema

        state = "correct" if obs is not None else ("predict" if kf is not None else "init")
        rows.append(Row(
            frame=info.index,
            source_frame=info.source_index,
            time_s=info.time_s,
            blackout=info.blackout,
            obs=obs,
            direct=obs,
            ema=None if ema is None else (float(ema[0]), float(ema[1])),
            pred=pred_xy,
            kalman=None if kf is None else (float(kf[0][0]), float(kf[0][2])),
            state=state,
            gate_px=gate,
            candidates=len(info.candidates),
            chosen_index=chosen,
        ))

    return {"case": case, "params": params, "rows": rows, "frames": frames}


def write_per_frame(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "source_frame", "time_s", "blackout", "candidates",
                         "chosen_candidate", "gate_px", "obs_x_px", "obs_y_px",
                         "direct_x_px", "direct_y_px", "ema_x_px", "ema_y_px",
                         "kalman_pred_x_px", "kalman_pred_y_px",
                         "kalman_x_px", "kalman_y_px", "kalman_state"])
        for row in result["rows"]:
            writer.writerow([
                row.frame, row.source_frame, f"{row.time_s:.4f}", int(row.blackout),
                row.candidates, row.chosen_index, f"{row.gate_px:.1f}",
                *_pair(row.obs), *_pair(row.direct), *_pair(row.ema),
                *_pair(row.pred), *_pair(row.kalman), row.state,
            ])


def _pair(value):
    if value is None:
        return ("", "")
    return (f"{value[0]:.2f}", f"{value[1]:.2f}")


def summarise(result: dict) -> dict:
    rows = result["rows"]
    blackout = [r for r in rows if r.blackout]
    after = [r for r in rows if not r.blackout]
    def count(values):
        return sum(1 for v in values if v is not None)
    return {
        "case": result["case"],
        "frames": len(rows),
        "blackout_frames": len(blackout),
        "observed_frames": count(r.obs for r in rows),
        "direct_outputs": count(r.direct for r in rows),
        "ema_outputs": count(r.ema for r in rows),
        "kalman_outputs": count(r.kalman for r in rows),
        "pure_predict_frames": [r.frame for r in rows if r.state == "predict"],
        "missed_in_clear_frames": [r.frame for r in after if r.obs is None],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="任务二：车辆轨迹估计")
    parser.add_argument("--case", choices=("a", "b"), required=True)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--sigma-a", type=float, default=800.0)
    parser.add_argument("--r-sigma", type=float, default=3.0)
    parser.add_argument("--p0-pos", type=float, default=8.0)
    parser.add_argument("--p0-vel", type=float, default=600.0)
    parser.add_argument("--gate-min", type=float, default=30.0)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    params = Params(alpha=args.alpha, sigma_a=args.sigma_a, r_sigma=args.r_sigma,
                    p0_pos=args.p0_pos, p0_vel=args.p0_vel, gate_min=args.gate_min)
    result = run_case(args.case, params)
    print(f"片段 {args.case}：{params.describe()}")

    rows = result["rows"]
    print(f"{'f':>3} {'t':>7} {'blk':>3} {'n':>2} {'obs':>15} {'direct':>15} "
          f"{'ema':>15} {'pred':>15} {'kalman':>15} state")
    for row in rows:
        def fmt(value):
            return "         --    " if value is None else f"({value[0]:7.1f},{value[1]:6.1f})"
        print(f"{row.frame:3d} {row.time_s:7.4f} {int(row.blackout):3d} {row.candidates:2d} "
              f"{fmt(row.obs)} {fmt(row.direct)} {fmt(row.ema)} {fmt(row.pred)} "
              f"{fmt(row.kalman)} {row.state}")

    print()
    for key, value in summarise(result).items():
        print(f"  {key}: {value}")

    out = args.out or f"work/task2_per_frame_{args.case}.csv"
    if not args.no_write:
        write_per_frame(result, Path(out))
        print(f"\n-> {out}")


if __name__ == "__main__":
    main()
