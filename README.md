# RT 视觉测量与状态估计

本节的两项任务共用这个仓库。任务一用实拍棋盘格视频自行标定，再叠加立方体并测距，任务二在车流片段中估计指定车辆的轨迹。

## 开始练习

1. 用你的 GitHub 账号打开仓库并 Fork，再在 WSL Ubuntu 中克隆自己的 Fork。
2. 进入仓库根目录，按下方说明检查素材。
3. 按[《开发管理》](https://gcnhkq914dqv.feishu.cn/wiki/Joxswv4PziPcdCkVL0McQKnhnAg)创建工作分支。

已有能运行 OpenCV、NumPy 和 Matplotlib 的 Python 环境可以继续使用。

```bash
python3 -c "import cv2, numpy, matplotlib"
python3 -m lab.check_inputs
```

缺少依赖时，可以用项目虚拟环境安装。WSL Ubuntu 若提示缺少 `ensurepip`，先安装 `python3-venv`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lab.check_inputs
```

检查通过时，可读取任务一的前 168 帧标定素材和 264 帧回放片段，并能解包、读取任务二两个片段及其各 8 帧连续黑屏。检查命令验证素材与读取入口。

## 任务与素材

- [飞书《视觉测量与状态估计》](https://gcnhkq914dqv.feishu.cn/wiki/Jyb1we3zQiWfZlk3G8ucBJgFnbg)可先阅读原理和实拍示范，从「三、培训任务」开始动手。
- [任务一及测量记录模板](task1/)
- [任务二及验收记录模板](task2/)
- [素材清单](assets/)和[素材读取模块](lab/inputs.py)

运行产物可放在本地的 `work/`。在你自己的 README 中说明使用的输入、复跑命令和结果。需提交的文件可放到 `results/` 或给出评审人可直接访问的链接。两项任务可共用一个工作分支。工作分支和结果在飞书文章所链接的本节作业验收问卷提交。

## 任务一：棋盘格视频中的立方体投影与测距

### 环境

- Python：`python3` 3.12.3（系统解释器 `/usr/bin/python3`，未使用 `.venv`）。
- OpenCV：4.6.0。
- NumPy：1.26.4。
- Matplotlib：3.6.3（低于 `requirements.txt` 的 `>=3.8`，本任务用到的绘图 API 兼容）。
- 使用系统 `python3` 而非 `.venv`：`.venv` 里没有 cv2，依赖安装未成功；对复跑的影响是只需系统 `python3` 加 OpenCV/Numpy 即可。

### 输入

- 视频：`assets/chessboard_104435_preview.mp4`，640×360、24 fps、459 帧。
- 棋盘：格长 20 mm，内角点 9×6（9 列 6 行）。
- 标定段：原片 0–167 帧；回放段：原片 168–431 帧（264 帧），回放内帧号从 0 开始。

### 选帧记录

选帧在 0–167 帧上进行：切成 6 个 28 帧的时间窗，每窗取面积最大、且与已选帧帧号间隔均 ≥5 的一帧；不足 12 帧的部分用最远点采样补足（特征为 log(凸包面积)、倾角、中心 x、中心 y，z-score 标准化后取四维欧氏距离），补到 12 帧，任意两帧帧号间隔 ≥5。

| 帧号 | 时间(s) | 倾角(°) | 凸包面积(px²) | d_min | 入选方式 |
|---|---|---|---|---|---|
| 0 | 0.000 | 13.400 | 38353.4 | 0.000 | 第 1 窗窗内代表 |
| 19 | 0.792 | 11.700 | 25003.4 | 1.520 | 第 4 个最远点 |
| 28 | 1.167 | 10.700 | 14749.4 | 0.000 | 第 2 窗窗内代表 |
| 39 | 1.625 | 11.100 | 8530.4 | 1.501 | 第 5 个最远点 |
| 56 | 2.333 | 14.500 | 4698.9 | 0.000 | 第 3 窗窗内代表 |
| 90 | 3.750 | 33.200 | 3281.4 | 2.035 | 第 2 个最远点 |
| 98 | 4.083 | 29.400 | 3423.9 | 1.500 | 第 6 个最远点 |
| 111 | 4.625 | 18.600 | 3869.8 | 0.000 | 第 4 窗窗内代表 |
| 132 | 5.500 | 5.700 | 3848.4 | 0.000 | 第 5 窗窗内代表 |
| 140 | 5.833 | 16.600 | 3621.7 | 0.000 | 第 6 窗窗内代表 |
| 150 | 6.250 | 28.500 | 3188.0 | 1.816 | 第 3 个最远点 |
| 162 | 6.750 | 38.300 | 2608.8 | 3.293 | 第 1 个最远点 |

180（7.5 s）与 420（17.5 s）位于回放段、不参与标定，作为留出帧检验参数。

### 复跑命令

```bash
python3 scripts/t1_corners.py 0
python3 scripts/t1_select.py
python3 scripts/t1_calibrate.py
python3 scripts/t1_replay.py
python3 scripts/t1_measure.py
```

### 产物（`results/`）

| 文件 | 用途 |
|---|---|
| `t1_calibration.npz` | 标定参数（`K`、`dist`、`image_size`、`square_size_m`，固定 k3 模型） |
| `t1_replay.mp4` | 原片 168–431 帧的回放视频（立方体线框 + 距离/RMSE 文本） |
| `t1_frame_180.png` | 原片 180 帧叠加立方体与文字的截图 |
| `t1_frame_420.png` | 原片 420 帧叠加立方体与文字的截图 |
| `t1_zoom_180.png` | 180 帧：左原图 + 右立方体区域 120×120 裁切 4× 放大 |
| `t1_zoom_420.png` | 420 帧：左原图 + 右立方体区域 120×120 裁切 4× 放大 |
| `t1_zoom_420_40mm.png` | 420 帧按 40 mm 格长重解位姿后的同格式放大图 |
| `t1_measurements.csv` | 测量结果表（180/420 两帧 20 mm 与 420 帧 40 mm 对照） |
| `t1_selection.csv` | 12 个标定帧的选帧记录与理由（含 180/420 两行留出帧，in_calibration=0） |
| `t1_replay_frames.csv` | 回放 264 帧的逐帧有效性、RMSE 与直线距离 |
| `t1_check_play000.png` | 回放帧 0 的检查截图（有线框） |
| `t1_check_play130.png` | 回放帧 130 的检查截图（有线框） |
| `t1_check_play253.png` | 回放帧 253 的检查截图（无效帧：红框 + `NO POSE frame=253`） |

### 结果

| source_frame | time_s | square_size_mm | optical_depth_m | straight_distance_m | distance_minus_depth_m | reprojection_rmse_px |
|---|---|---|---|---|---|---|
| 180 | 7.5 | 20 | 1.224253 | 1.225843 | 0.001590 | 0.227921 |
| 420 | 17.5 | 20 | 1.196311 | 1.231451 | 0.035140 | 0.221282 |
| 420 | 17.5 | 40 | 2.392622 | 2.462901 | 0.070279 | 0.221282 |

标定模型选择：5 参数模型（A）与固定 k3 模型（B）的整体 RMS 为 0.1426 / 0.1427 px，留出帧 RMSE 180 为 0.2280 / 0.2279 px、420 为 0.2205 / 0.2213 px，四角畸变因子 A 为 0.7006–0.8721、B 为 1.0272–1.0339；最终选 B（固定 k3），依据是 A 与 B 的 RMS/留出误差差 0.0001–0.0004 px，而 B 的 k3=0 使四角畸变因子保持在 1.0272–1.0339。

### 三问

**问：两个验收帧（180、420）的深度与直线距离差值为什么不同？**

答：180 帧横向偏移 0.062414 m、差值 0.001590 m；420 帧横向偏移 0.292080 m、差值 0.035140 m。两帧的 差值/(横向偏移²/(2Z)) 分别为 0.999351 与 0.985526。差值随横向偏移平方增长（Δ ≈ ρ²/(2Z)），不是距离本身的差；420 帧离轴约 14°，一阶近似高估约 1.5%，故比值 0.985526 而非 1；两帧 Z 只差约 2.3%，所以差值 22 倍的增长来自“偏得多”，不是“离得远”。

**问：把求解格长从 20 mm 改成 40 mm 后，各项结果怎样变化？**

答：Z、‖t‖、Δ 三量均为原来的 2.000000 倍（Z 1.196311→2.392622 m，‖t‖ 1.231451→2.462901 m，Δ 0.035140→0.070279 m）；RMSE 保持 0.221282 px 不变，54 点投影逐点最大绝对差为 0.0 px。格长翻倍使 t 与立方体（边长两格）同步放大 2 倍，投影严格重合，因此图像不变、米制读数翻倍。

**问：像素回投能检验什么？若要核验实际距离还需要哪项独立参考？**

答：像素回投检验三件事：角点的顺序与实物对应是否正确；位姿（R、t）是否正确；内参/畸变能否解释这张画面。格长翻倍时 RMSE 0.221282 px 与 54 点像素差 0.0 都不变，不能据此区分 20 mm 与 40 mm 的尺度；要核验实际距离需要不随棋盘缩放的独立长度参考（如卷尺实测），棋盘上的 50 mm 校验尺不能当独立基准，因为它随棋盘一起缩放。

## 任务二：黑屏前后的车辆轨迹估计

### 输入

- 素材：`assets/task2_vehicle_materials.zip`，解包到 `work/vehicle_inputs/`，每段含 `blackout.mp4`、`clean.mp4`、`frames.csv`、`candidates.csv` 四个文件。
- A 段：原片 270–305 帧，共 36 帧；黑屏 12–19 帧（8 帧），恢复首帧 20；目标为右侧深色皮卡，帧 0 候选 3，中心 (1003.1, 521.0)。
- B 段：原片 791–827 帧，共 37 帧；黑屏 10–17 帧（8 帧），恢复首帧 18；目标为画面中部红车，帧 0 候选 2，中心 (683.8, 473.5)。
- 关联只用黑屏版的帧表与候选框；`clean.mp4` 只用于人工中心与恢复截图。

### 复跑命令

```bash
python3 scripts/t2_inspect.py --case a --frame 0 --draw
python3 scripts/t2_reference.py
python3 scripts/t2_track.py --case a --r-sigma 1.5
python3 scripts/t2_track.py --case a --r-sigma 3.0 --out results/t2_per_frame_a_r3_0.csv
python3 scripts/t2_track.py --case b
python3 scripts/t2_plot.py
python3 scripts/t2_snapshot.py
```

### 参数表

| 参数 | 取值 | 依据 |
|---|---|---|
| alpha | 0.6 | 先验设定，未调优，约 2 帧时间常数 |
| sigma_a | 1422 px/s² | 二次拟合二次项×2：A 796.15/1253.85、B 54.50/1421.99，x/y 与两段取较大 |
| sigma_r | 1.5 px | 二次拟合残差 RMS 上界：A 1.383、B 0.635 |
| R | 2.25 px² | R = σ_r² I |
| P0 | diag(400, 1e6, 400, 1e6) | p0_pos=20 px、p0_vel=1000 px/s（首帧→次帧位移/dt：A 1011.4、B 797.8） |
| gate | max(100, 3σ) | 门限下限 100 px 与 3√trace(S) 取大 |

### 结果

`results/t2_reference_errors.csv`：

| case | frame | stage | manual_x_px | manual_y_px | direct_error_px | ema_error_px | kalman_error_px |
|---|---|---|---|---|---|---|---|
| a | 14 | blackout | 862.0 | 286.5 | | 42.491 | 15.982 |
| a | 18 | blackout | 840.5 | 251.5 | | 83.514 | 36.837 |
| a | 20 | recovery | 831.5 | 235.0 | 9.798 | 36.115 | 9.895 |
| b | 12 | blackout | 677.0 | 265.0 | | 44.777 | 8.752 |
| b | 16 | blackout | 675.0 | 225.0 | | 84.820 | 26.106 |
| b | 18 | recovery | 674.0 | 210.0 | 3.425 | 37.900 | 3.521 |

`results/t2_recovery_comparison.csv`：

| setting | case | frame | pred_x_px | pred_y_px | obs_x_px | obs_y_px | corrected_x_px | corrected_y_px | selected_for_b |
|---|---|---|---|---|---|---|---|---|---|
| 1 | a | 20 | 813.868 | 189.407 | 831.558 | 225.202 | 831.509 | 225.105 | 1 |
| 2 | a | 20 | 811.153 | 186.051 | 831.558 | 225.202 | 831.370 | 224.843 | 0 |

分段帧数（`work/t2_segments.md`）：

| 片段 | 分段 | 帧数 | direct | EMA | Kalman |
|---|---|---|---|---|---|
| A | before (0–11) | 12 | 12 | 12 | 12 |
| A | blackout (12–19) | 8 | 0 | 8 | 8 |
| A | after (20–35) | 16 | 16 | 16 | 16 |
| B | before (0–9) | 10 | 10 | 10 | 10 |
| B | blackout (10–17) | 8 | 0 | 8 | 8 |
| B | after (18–36) | 19 | 19 | 19 | 19 |

恢复首帧 d = |kf_pred − obs|：a20 为 39.9 px，b18 为 36.4 px。

### 三问

**问：两组测量噪声（σ_r=1.5 与 3.0）如何取舍？**

答：只改 σ_r，a14/a18/a20 的 Kalman 误差为 15.982/36.837/9.895 px（σ_r=1.5）与 17.700/40.146/10.158 px（σ_r=3.0），RMS 分别为 23.877 px 与 26.001 px，选 σ_r=1.5（R=2.25）。

**问：红车是否沿用皮卡选出的设置？**

答：用默认参数跑 B 段（`--case b`），参数表与 A 段 `diff` 结果为 IDENTICAL；b18 的 obs=(674.265, 206.585)、kf=(674.246, 206.488)，对人工中心 (674.0, 210.0) 的 Kalman 误差 3.521 px。

**问：黑屏段三种输出如何表现、参考帧误差多少？**

答：A/B 黑屏各 8 帧 direct 无输出（留空），EMA 保持、Kalman 纯预测；六个参考帧 Kalman 误差为 a14 15.982、a18 36.837、a20 9.895、b12 8.752、b16 26.106、b18 3.521 px，恢复首帧 direct 误差 9.798 / 3.425 px。

### 已知口径与解释

- 观测为关联到的候选框中心；直接输出即观测，黑屏帧或未通过门限的帧记缺测。
- EMA 在无观测帧保持上一值；Kalman 无观测帧只预测，`state=predict`，首帧 `state=init`。
- σ_a 取二次拟合二次项系数×2（A x 796.15、y 1253.85；B x 54.50、y 1421.99），x/y 与两段取较大 1421.99 → 1422；σ_r 取二次拟合残差 RMS 上界 1.383 → 1.5。
- P0=diag(400, 1e6, 400, 1e6)；Q 按恒速模型由 σ_a 与 dt 离散化；gate=max(100, 3√trace(S))。
- R 对照只改 σ_r（1.5 与 3.0），alpha、sigma_a、P0、gate 均不变。
- 人工中心来自 `t2_reference_manual.csv` 的搜索窗+分割方法（method 列记录阈值/HSV 与窗），不是硬编码坐标。

### 产物清单（`results/`）

| 文件 | 用途 |
|---|---|
| `t2_per_frame_a.csv` | A 段 18 列逐帧表（σ_r=1.5） |
| `t2_per_frame_a_r3_0.csv` | A 段 σ_r=3.0 对照逐帧表 |
| `t2_per_frame_b.csv` | B 段 18 列逐帧表（σ_r=1.5） |
| `t2_recovery_comparison.csv` | a20 两组 pred/obs/corrected 与 `selected_for_b` |
| `t2_reference_errors.csv` | 六个参考帧的 direct/EMA/Kalman 误差 |
| `t2_reference_manual.csv` | 六个参考帧的人工中心（复制自 `work/`） |
| `t2_track_a.png` | A 段 x/y 跟踪曲线与黑屏区间 |
| `t2_track_b.png` | B 段 x/y 跟踪曲线与黑屏区间 |
| `t2_recovery_a.png` | A 段恢复首帧截图（候选、接回框、观测/预测/滤波点） |
| `t2_recovery_b.png` | B 段恢复首帧截图（候选、接回框、观测/预测/滤波点） |
