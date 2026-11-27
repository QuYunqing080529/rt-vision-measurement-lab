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
