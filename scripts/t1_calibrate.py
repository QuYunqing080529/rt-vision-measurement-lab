"""用选出的 12 帧标定任务一相机，并用留出帧检验两种畸变模型。"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lab.inputs import WORK, board_frames

PATTERN = (9, 6)
SQUARE_SIZE_M = 0.02
HOLDOUT = (180, 420)
OUTPUT = ROOT / "results" / "t1_calibration.npz"

OBJECT_POINTS = np.zeros((54, 3), np.float32)
for row in range(1, 7):
    for column in range(1, 10):
        OBJECT_POINTS[(row - 1) * 9 + (column - 1)] = (
            (column - 5) * SQUARE_SIZE_M, (row - 3.5) * SQUARE_SIZE_M, 0.0,
        )


def read_frame(index):
    _, _, image = next(board_frames(index, index + 1))
    return image


def detect(image, index):
    """SB 检测后整体翻转，使点 0 是文字正向左上角。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
    if not found or len(corners) != 54:
        raise ValueError(f"帧 {index} 未检出 54 个内角点")
    return corners[::-1].astype(np.float32)


def rms_of(projected, observed):
    residual = projected.reshape(-1, 2) - observed.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))


def frame_rms(object_points, observed, rvec, tvec, matrix, distortion):
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, matrix, distortion)
    return rms_of(projected, observed)


def calibrate(object_points, image_points, image_size, flags, label):
    rms, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
        [object_points] * len(image_points), image_points, image_size, None, None,
        flags=flags,
    )
    per_frame = [
        frame_rms(object_points, image_points[i], rvecs[i], tvecs[i], matrix, distortion)
        for i in range(len(image_points))
    ]
    print(f"模型 {label}")
    print(f"  整体 RMS：{rms:.4f} px")
    print(f"  K：{np.array2string(matrix, precision=6, separator=', ')}")
    print(f"  dist：{np.array2string(distortion.ravel(), precision=8, separator=', ')}")
    return {
        "label": label, "rms": float(rms), "per_frame": per_frame,
        "matrix": matrix, "distortion": distortion,
        "rvecs": rvecs, "tvecs": tvecs,
    }


def holdout_rmse(index, model):
    image = read_frame(index)
    points = detect(image, index)
    ok, rvec, tvec = cv2.solvePnP(
        OBJECT_POINTS, points, model["matrix"], model["distortion"],
        flags=cv2.SOLVEPNP_IPPE,
    )
    if not ok:
        raise ValueError(f"留出帧 {index} solvePnP 失败")
    return frame_rms(OBJECT_POINTS, points, rvec, tvec,
                     model["matrix"], model["distortion"])


CORNER_PIXELS = ((0, 0), (639, 0), (0, 359), (639, 359))
CHOICE_RECORD = WORK / "t1_calibration_choice.md"


def finalize(models, holdout, image_size):
    """对比 A/B 误差与四角畸变，按模型 B 保存标定并写决策记录。

    四角径向畸变因子 f = 1 + k1*r2 + k2*r2^2 + k3*r2^3，
    其中 x=(u-cx)/fx，y=(v-cy)/fy，r2=x^2+y^2。
    """
    model_a, model_b = models
    factors = []
    for model in models:
        matrix = model["matrix"]
        k1, k2, _, _, k3 = model["distortion"].ravel()[:5]
        row = []
        for u, v in CORNER_PIXELS:
            x = (u - matrix[0, 2]) / matrix[0, 0]
            y = (v - matrix[1, 2]) / matrix[1, 1]
            r2 = x * x + y * y
            row.append(1.0 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3)
        factors.append(row)
    factors_a, factors_b = factors
    means = [float(np.mean([holdout[index][i] for index in HOLDOUT])) for i in range(2)]

    print(f"留出帧平均 RMSE：A {means[0]:.4f} px，B {means[1]:.4f} px")
    print("四角径向畸变因子 f：")
    print("  角点            模型 A      模型 B")
    for (u, v), factor_a, factor_b in zip(CORNER_PIXELS, factors_a, factors_b):
        print(f"  ({u:>3}, {v:>3})  {factor_a:10.4f}  {factor_b:10.4f}")

    chosen = model_b
    print(f"最终选择：{chosen['label']}（整体 RMS A {model_a['rms']:.4f} / "
          f"B {model_b['rms']:.4f} px；留出帧平均 RMSE A {means[0]:.4f} / "
          f"B {means[1]:.4f} px；四角 f 范围 A {min(factors_a):.4f}–{max(factors_a):.4f} / "
          f"B {min(factors_b):.4f}–{max(factors_b):.4f}）")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT,
        K=chosen["matrix"],
        dist=chosen["distortion"],
        image_size=np.array(image_size, dtype=np.int32),
        square_size_m=np.float64(SQUARE_SIZE_M),
    )

    lines = [
        "# 任务一标定模型选择",
        "",
        "## 误差",
        "",
        "| 指标 | 模型 A（flags=0） | 模型 B（CALIB_FIX_K3） |",
        "|---|---|---|",
        f"| 整体重投影 RMS (px) | {model_a['rms']:.4f} | {model_b['rms']:.4f} |",
    ]
    for index in HOLDOUT:
        lines.append(f"| 留出帧 {index} RMSE (px) | {holdout[index][0]:.4f} | "
                     f"{holdout[index][1]:.4f} |")
    lines += [
        f"| 留出帧平均 RMSE (px) | {means[0]:.4f} | {means[1]:.4f} |",
        "",
        "## 四角径向畸变因子",
        "",
        "x=(u-cx)/fx，y=(v-cy)/fy，r2=x^2+y^2，f=1+k1*r2+k2*r2^2+k3*r2^3。",
        "",
        "| 角点 | 模型 A 的 f | 模型 B 的 f |",
        "|---|---|---|",
    ]
    for (u, v), factor_a, factor_b in zip(CORNER_PIXELS, factors_a, factors_b):
        lines.append(f"| ({u}, {v}) | {factor_a:.4f} | {factor_b:.4f} |")
    lines += [
        "",
        "## 结论",
        "",
        f"模型 A 的整体 RMS {model_a['rms']:.4f} px 和留出帧平均 RMSE {means[0]:.4f} px "
        f"分别比模型 B 低 {model_b['rms'] - model_a['rms']:.4f} px 和 "
        f"{means[1] - means[0]:.4f} px，但模型 A 的 k3={model_a['distortion'].ravel()[4]:.8f} "
        f"使四角畸变因子为 {min(factors_a):.4f}–{max(factors_a):.4f}。"
        f"模型 B 固定 k3=0，四角畸变因子为 {min(factors_b):.4f}–{max(factors_b):.4f}，"
        f"故 {OUTPUT.relative_to(ROOT)} 采用模型 B 的 K、dist。",
    ]
    CHOICE_RECORD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已保存：{OUTPUT}")
    print(f"已写入：{CHOICE_RECORD}")


def main() -> int:
    with (WORK / "t1_selection.csv").open(encoding="utf-8", newline="") as file:
        selected = sorted(int(row["frame"]) for row in csv.DictReader(file)
                          if row["selected"] == "1")
    if len(selected) != 12:
        print(f"入选帧应为 12 帧，实际 {len(selected)} 帧", file=sys.stderr)
        return 1

    images, image_points = [], []
    for index in selected:
        image = read_frame(index)
        images.append(image)
        image_points.append(detect(image, index))
    image_size = (images[0].shape[1], images[0].shape[0])

    models = [
        calibrate(OBJECT_POINTS, image_points, image_size, 0, "A：5 参数（flags=0）"),
        calibrate(OBJECT_POINTS, image_points, image_size, cv2.CALIB_FIX_K3,
                  "B：固定 k3（CALIB_FIX_K3）"),
    ]

    print("逐帧重投影 RMS（px）：")
    print("  帧        A          B")
    for position, index in enumerate(selected):
        print(f"  {index:>4}  {models[0]['per_frame'][position]:9.4f}  "
              f"{models[1]['per_frame'][position]:9.4f}")

    holdout = {}
    for index in HOLDOUT:
        holdout[index] = [holdout_rmse(index, model) for model in models]
        print(f"留出帧 {index} RMSE：A {holdout[index][0]:.4f} px，"
              f"B {holdout[index][1]:.4f} px")

    finalize(models, holdout, image_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
