"""把提交物打成 4 个单文件 zip 包，并写入中文 README。"""

import csv
import io
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WORK = ROOT / "work"


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_work(name):
    path = WORK / name
    return path.read_text(encoding="utf-8") if path.exists() else ""


def perframe_readme():
    rows_a = read_csv("t2_per_frame_a.csv")
    rows_b = read_csv("t2_per_frame_b.csv")
    rows_r3 = read_csv("t2_per_frame_a_r3_0.csv")
    obs_a = sum(1 for row in rows_a if row["obs_x"])
    obs_b = sum(1 for row in rows_b if row["obs_x"])
    pred_a = sum(1 for row in rows_a if row["state"] == "predict")
    pred_b = sum(1 for row in rows_b if row["state"] == "predict")
    return "\n".join([
        "# 任务二 逐帧结果（bundle）",
        "",
        "## 文件清单",
        "- t2_per_frame_a.csv",
        "- t2_per_frame_b_ext13.csv",
        "- t2_per_frame_b_ext19.csv",
        "- t2_per_frame_b.csv",
        "- t2_per_frame_a_r3_0.csv",
        "- README.md",
        "",
        "## 对应问卷题号",
        "任务二 第 1 题（轨迹对照图与逐帧结果表；编号按 task2/README 提交清单顺序）。",
        "",
        "## 关键数字",
        f"- A：{len(rows_a)} 帧，有观测 {obs_a} 帧，纯预测 {pred_a} 帧。",
        f"- B：{len(rows_b)} 帧，有观测 {obs_b} 帧，纯预测 {pred_b} 帧。",
        f"- A 段 σ_r=3.0 对照表：{len(rows_r3)} 帧。",
        "- 列：frame,source_frame,time_s,blackout,candidates,chosen,gate_px,"
        "obs_x,obs_y,direct_x,direct_y,ema_x,ema_y,kf_pred_x,kf_pred_y,kf_x,kf_y,state。",
    ]) + "\n"


def reference_readme():
    errors = read_csv("t2_reference_errors.csv")
    segments = read_csv("t2_segments.csv")
    manual = read_csv("t2_reference_manual.csv")
    lines = [
        "# 任务二 参考帧与分段（bundle）",
        "",
        "## 文件清单",
        "- t2_reference_errors.csv",
        "- t2_segments.csv",
        "- t2_reference_manual.csv",
        "- README.md",
        "",
        "## 对应问卷题号",
        "任务二 第 3 题（六个参考帧人工中心与误差、分段帧数；编号按 task2/README 提交清单顺序）。",
        "",
        "## 关键数字",
        f"- 参考帧误差行数：{len(errors)}；人工中心行数：{len(manual)}。",
    ]
    for row in errors:
        lines.append(
            f"- {row['case']} 帧 {row['frame']}（{row['stage']}）："
            f"direct={row['direct_error_px'] or '空'}，"
            f"EMA={row['ema_error_px']}，Kalman={row['kalman_error_px']} px。")
    lines.append("- 分段帧数：")
    for row in segments:
        lines.append(
            f"  - {row['case']} {row['segment']}：{row['frames']} 帧，"
            f"direct {row['direct']}、EMA {row['ema']}、Kalman {row['kalman']}。")
    return "\n".join(lines) + "\n"


def params_readme():
    recovery = read_csv("t2_recovery_comparison.csv")
    params = read_work("t2_params.md")
    lines = [
        "# 任务二 参数与恢复对照（bundle）",
        "",
        "## 文件清单",
        "- t2_recovery_comparison.csv",
        "- t2_params.md",
        "- README.md",
        "",
        "## 对应问卷题号",
        "任务二 第 2、4 题（恢复首帧预测/修正、参数对照与红车复验；"
        "编号按 task2/README 提交清单顺序）。",
        "",
        "## 关键数字",
    ]
    for row in recovery:
        lines.append(
            f"- setting {row['setting']}（a20）：pred=({row['pred_x_px']}, "
            f"{row['pred_y_px']})，obs=({row['obs_x_px']}, {row['obs_y_px']})，"
            f"corrected=({row['corrected_x_px']}, {row['corrected_y_px']})，"
            f"selected_for_b={row['selected_for_b']}。")
    if params:
        lines += ["", "## 参数表原文", ""]
        lines += [line for line in params.splitlines()
                  if line.startswith("|") or line.startswith("#")]
    return "\n".join(lines) + "\n"


def t3_readme():
    with np.load(RESULTS / "t3_calibration.npz", allow_pickle=False) as data:
        matrix = data["K"]
        distortion = data["dist"].ravel()
        width, height = (int(value) for value in data["image_size"])
        square = float(data["square_size_m"])
    rows = read_csv("t3_reprojection.csv")
    calibration = [float(row["reprojection_rmse_px"]) for row in rows
                   if row["in_calibration"] == "1"]
    holdout = [float(row["reprojection_rmse_px"]) for row in rows
               if row["in_calibration"] == "0"]
    calib_rms = float(np.sqrt(np.mean(np.square(calibration))))
    holdout_mean = float(np.mean(holdout))
    capture = read_work("phone_capture.md")
    fps_line = next((line for line in capture.splitlines()
                     if line.startswith("| fps |")), "| fps | 待补 |")
    fps = fps_line.strip("|").split("|")[1].strip()
    lines = [
        "# 选做：手机标定（bundle）",
        "",
        "## 文件清单",
        "- t3_calibration.npz",
        "- t3_reprojection.csv",
        "- t3_undistort_compare.png",
        "- README.md",
        "",
        "## 对应问卷题号",
        "选做题（用自己的设备标定）。",
        "",
        "## 关键数字",
        "- 设备：ALN-AL00（华为 Mate 60 Pro）。",
        f"- 分辨率：{width}×{height}；fps：{fps}；未变焦。",
        "- 棋盘显示在屏幕上，未打印；屏幕显示缩放未知，米制尺度未标定，"
        f"square_size_m={square:g} 为占位值。",
        f"- K：fx={matrix[0, 0]:.4f}, fy={matrix[1, 1]:.4f}, "
        f"cx={matrix[0, 2]:.4f}, cy={matrix[1, 2]:.4f}。",
        f"- dist：{', '.join(f'{value:.8f}' for value in distortion)}。",
        f"- 标定 RMS：{calib_rms:.4f} px；留出平均：{holdout_mean:.4f} px。",
        "- 限制：棋盘未到画面极端角落，畸变仅中场验证。",
    ]
    return "\n".join(lines) + "\n"


def build_zip(name, entries, readme):
    path = RESULTS / name
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for entry in entries:
            source = RESULTS / entry
            archive.write(source, arcname=entry)
        archive.writestr("README.md", readme)
    print(f"{name}: {path.stat().st_size} B")
    return path


def main() -> int:
    builds = [
        ("t2_perframe_bundle.zip",
         ["t2_per_frame_a.csv", "t2_per_frame_b.csv",
          "t2_per_frame_a_r3_0.csv",
          "t2_per_frame_b_ext13.csv", "t2_per_frame_b_ext19.csv",
          "t2_observations_a.csv", "t2_observations_b.csv"],
         perframe_readme()),
        ("t2_reference_bundle.zip",
         ["t2_reference_errors.csv", "t2_segments.csv",
          "t2_reference_manual.csv", "t2_reference_boxes.png"],
         reference_readme()),
        ("t2_params_bundle.zip",
         ["t2_recovery_comparison.csv", "t2_params.md",
          "t2_extended_selftest.md", "t2_recovery_b_ext13.png",
          "t2_recovery_b_ext19.png"], params_readme()),
        ("t3_bundle.zip",
         ["t3_calibration.npz", "t3_reprojection.csv",
          "t3_undistort_compare.png"], t3_readme()),
    ]
    for name, entries, readme in builds:
        path = build_zip(name, entries, readme)
        with zipfile.ZipFile(path) as archive:
            print(f"  {name} 内容：{archive.namelist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
