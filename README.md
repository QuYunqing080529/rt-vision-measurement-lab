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

---

## 学员复跑记录（屈筠青 / QuYunqing080529）

**运行环境**：WSL Ubuntu 24.04 自带 `python3` 3.12.3，`opencv-python` 4.6.0、`numpy` 1.26.4、`matplotlib` 3.6.3。
仓库建议的 `.venv` + `requirements.txt` 在本机安装时 PyPI 长时间无响应，因此直接用系统解释器；
`findChessboardCornersSB`、`solvePnP`、`VideoWriter('avc1')` 在该版本均可用，实测结果见下。
所有中间产物写入 `work/`（已被 `.gitignore` 忽略），提交用的文件放在 `results/`。

### 任务一：棋盘格视频中的立方体投影与测距

**输入**

- 原片 `assets/chessboard_104435_preview.mp4`：640×360、24 fps、459 帧
- 标定段：原片 0–167 帧（前 7 秒）；回放段：原片 168–431 帧，共 264 帧，回放内帧号从 0 重新计
- 内角点 9×6 = 54，实物格长 20 mm，棋盘坐标系原点在图案中心

**复跑命令**（在仓库根目录执行）

```bash
python3 scripts/task1_calibrate.py --fix-k3      # 选帧 + 标定
python3 scripts/task1_replay.py --snap 180,420   # 立方体回放 + 两张验收截图
python3 scripts/task1_verify.py                  # 两帧核对 + 40 mm 尺度对照 + 结果表

# 验收会换另一小段复跑，起止帧号可参数化（含 start，不含 stop）
python3 scripts/task1_replay.py --start 200 --stop 260 --out work/segment.mp4
```

**产物**

| 文件 | 内容 |
| --- | --- |
| `results/task1_calibration.npz` | 自求内参 `K`、畸变 `dist`、`image_size`、`square_size_m` |
| `results/task1_selection.csv` | 8 个标定帧的帧号、时间、倾角、凸包面积、逐帧重投影误差与入选理由 |
| `results/task1_replay.mp4` | 原片 168–431 帧回放，叠立方体 + 直线距离，H.264 |
| `results/task1_replay_frames.csv` | 回放逐帧：有效位、RMSE、光轴深度、直线距离、横向偏移 |
| `results/task1_frame_180.png`、`task1_frame_420.png` | 7.5 s 与 17.5 s 验收帧截图 |
| `results/task1_verify_*.png` | 同上两帧的 4× 放大版（含底面角点贴合与 40 mm 对照） |
| `results/task1_measurements.csv` | 按 `task1/measurements.csv` 模板填写的三行结果 |

**标定做法与结果**

- 从 0–167 帧里按 6 个时间窗各取“倾角最大且凸包面积够用”的一帧，再补 2 帧接近正对的视角，共 8 帧；
  倾角 11.5°–39.8°，凸包面积 2590–38353 px²。7.5 s(180) 与 17.5 s(420) 不在标定段内，天然作为留出帧。
- 内角点顺序：`findChessboardCornersSB` 把棋盘右下角当第 0 个点、行列向上与向左递增，与“印刷文字正向、
  从上到下、从左到右”正好差 180°。由于棋盘图案对 180° 旋转对称，检测器不能自辨，本程序统一按
  `required[i] = detected[53 - i]` 重排，并用两条独立证据验证：①底面四角与检测角点的像素偏差 0.17 px；
  ②棋盘 +Y 方向投回图像落在印刷文字一侧（下方）。
- 标定 RMS = 0.1516 px（8 帧 54 点合计）；留出帧 RMSE：180 帧 0.2226 px、420 帧 0.2162 px。
- 畸变模型选择：5 参数全放开时会得到 `k1=-0.027, k2=2.04, k3=-12.0`，量级没有物理依据且外推危险；
  固定 `k3` 后 `k1=0.058, k2=0.099, p1=-0.0016, p2=-0.0089`，而 264 帧回放的平均 RMSE 反而略低
  （0.1533 px vs 0.1546 px），因此正式结果采用 `--fix-k3`。

**验收帧结果**

| 源帧 | 时间 | 格长 | 光轴深度 Z | 直线距离 ‖t‖ | 差值 | 重投影 RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| 180 | 7.500 s | 20 mm | 1.1778 m | 1.1788 m | 1.0 mm | 0.2226 px |
| 420 | 17.500 s | 20 mm | 1.1505 m | 1.1838 m | 33.2 mm | 0.2162 px |
| 420 | 17.500 s | 40 mm | 2.3010 m | 2.3675 m | 66.5 mm | 0.2162 px |

**判断**

1. **两帧差值为什么不同**：Δ = ‖t‖ − Z ≈ (t_x²+t_y²)/(2Z)。180 帧的横向偏移 48.2 mm、420 帧为 278.5 mm，
   两帧深度接近（1.178 / 1.150 m），所以 48.2²/(2×1177.8)≈1.0 mm、278.5²/(2×1150.5)≈33.7 mm，
   与实测 1.0 / 33.2 mm 一致。差值大小主要取决于“目标偏离光轴多少”，而不是远近。
2. **格长改成 40 mm 后**：Z 与 ‖t‖ 都精确变成 2.0000 倍，差值也变成 2 倍，而重投影 RMSE 一位不变（0.2162 px）。
   说明位姿解算只把像素当量按格长折算，回投完全无法发现尺度错误。
3. **还需要哪项独立参考**：库尺/卷尺实测的实际距离（或已知尺寸的标尺）。本视频棋盘上印有 50 mm 校验尺，
   但它本身也随棋盘一起缩放，仍需一次外部长度基准才能把“像素 → 米”钉死。
4. **无效帧**：回放中 play 253（原片 421）角点检测失败，程序按约定隐藏线框并在画面上标出 `NO POSE`。
