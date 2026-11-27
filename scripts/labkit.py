"""任务一共用件：棋盘检测、实物点、位姿解算、立方体绘制与指标计算。

坐标与排序约定（必须与任务要求一致）
------------------------------------
* 棋盘 10×7 格 -> 内角点 9×6 = 54，格长 20 mm。
* 棋盘坐标系原点取图案中心，X 向右、Y 向下（印刷文字正向时），Z 轴出板面。
* 行列从 1 开始，从上到下数行、从左到右数列 -> 一维下标 = (行-1)*9 + (列-1)。

实测要点：`findChessboardCornersSB` 在本视频里把棋盘右下角当作第 0 个角点，
行列分别向上、向左递增，即与上面的约定正好差 180°。
因为棋盘图案本身对 180° 旋转对称，检测器无法自辨，只能按实测结果整块翻转：
    required[i] = detected[53 - i]
翻转是否在全片一致，用两条独立证据检验：
  1) 标定与逐帧 PnP 的重投影误差应在 0.2 px 量级，排序错乱会跳到几十 px；
  2) 把棋盘 +Y 方向的点投回图像，应落在印刷文字的纸条上（见 calibrate 脚本）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "assets" / "chessboard_104435_preview.mp4"

COLS = 9          # 内角点列数
ROWS = 6          # 内角点行数
CORNER_COUNT = COLS * ROWS
PATTERN = (COLS, ROWS)

FPS = 24.0
PLAY_START = 168  # 7.0 s
PLAY_STOP = 432   # 18.0 s（排他）
CAL_START = 0     # 标定段：原片前 7 秒
CAL_STOP = 168

CHECK_FRAMES = (180, 420)  # 7.5 s、17.5 s
CUBE_ROWS = (2, 4)
CUBE_COLS = (4, 6)

RMSE_LIMIT_PX = 1.0   # 位姿有效性阈值


def object_points(square: float) -> np.ndarray:
    """按“文字正向、行优先”的顺序生成 54 个实物点，单位与 square 一致。"""
    points = np.zeros((CORNER_COUNT, 3), dtype=np.float32)
    for row in range(ROWS):
        for col in range(COLS):
            index = row * COLS + col
            points[index, 0] = (col - (COLS - 1) / 2.0) * square
            points[index, 1] = (row - (ROWS - 1) / 2.0) * square
    return points


def detect(gray: np.ndarray) -> np.ndarray | None:
    """检测 54 个内角点，并按“文字正向”重排；失败返回 None。"""
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, PATTERN, flags)
    if not found or corners is None or len(corners) != CORNER_COUNT:
        return None
    return corners.reshape(-1, 2)[::-1].astype(np.float64)  # 180° 重排


@dataclass
class Pose:
    rvec: np.ndarray
    tvec: np.ndarray
    rmse_px: float
    points: np.ndarray  # 重排后的像素角点 (54, 2)

    @property
    def depth_m(self) -> float:
        return float(self.tvec[2])

    @property
    def distance_m(self) -> float:
        return float(np.linalg.norm(self.tvec))

    @property
    def lateral_m(self) -> float:
        return float(np.hypot(self.tvec[0], self.tvec[1]))


def solve_pose(points: np.ndarray, objp: np.ndarray, K: np.ndarray, dist: np.ndarray,
               method: int = cv2.SOLVEPNP_IPPE) -> Pose | None:
    ok, rvec, tvec = cv2.solvePnP(objp, points, K, dist, flags=method)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(objp, points, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    projected, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
    error = np.linalg.norm(projected.reshape(-1, 2) - points, axis=1)
    return Pose(rvec, tvec, float(np.sqrt(np.mean(error ** 2))), points)


def rot(rvec: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(rvec)[0]


def visible_side_sign(rvec: np.ndarray, tvec: np.ndarray) -> float:
    """棋盘 +Z 在相机系中的方向与“相机->棋盘”方向的点积。

    >0 表示 +Z 指向远离相机的一侧（+Z 是背面，可见侧为 -Z）。
    """
    return float(np.dot(rot(rvec)[:, 2], tvec / np.linalg.norm(tvec)))


def cube_sign(rvec: np.ndarray, tvec: np.ndarray) -> float:
    """立方体应长在棋盘可见侧：返回 +1（沿 +Z）或 -1（沿 -Z）。"""
    return -1.0 if visible_side_sign(rvec, tvec) > 0 else 1.0


def cube_points(square: float, sign: float):
    """底面 = 第 2、4 行与第 4、6 列四个内角点；顶面沿可见侧抬两格。"""
    quad = []
    for row in CUBE_ROWS:          # row / col 是 1 起的行列号
        for col in CUBE_COLS:
            quad.append([
                ((col - 1) - (COLS - 1) / 2.0) * square,
                ((row - 1) - (ROWS - 1) / 2.0) * square,
                0.0,
            ])
    # 顺序改成闭合四边形：左上、右上、右下、左下
    base = np.array([quad[0], quad[1], quad[3], quad[2]], dtype=np.float32)
    top = base.copy()
    top[:, 2] = sign * 2.0 * square
    return base, top


def board_index(row: int, col: int) -> int:
    return (row - 1) * COLS + (col - 1)


def hull_area(points: np.ndarray) -> float:
    """角点的凸包面积（54 点按行列顺序连成的是自交折线，直接 contourArea 会算成 0）。"""
    return float(cv2.contourArea(cv2.convexHull(points.astype(np.float32))))


def sharpness(gray: np.ndarray, points: np.ndarray) -> float:
    """角点外接框内的拉普拉斯方差，用作离焦/运动模糊的粗筛。"""
    x0, y0 = np.floor(points.min(axis=0)).astype(int)
    x1, y1 = np.ceil(points.max(axis=0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    patch = gray[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    return float(cv2.Laplacian(patch, cv2.CV_64F).var())


def project(points3d: np.ndarray, pose: Pose, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    uv, _ = cv2.projectPoints(np.asarray(points3d, dtype=np.float32),
                              pose.rvec, pose.tvec, K, dist)
    return uv.reshape(-1, 2)


def draw_cube(frame: np.ndarray, pose: Pose, K: np.ndarray, dist: np.ndarray,
              square: float, sign: float) -> None:
    """画立方体线框：底面四角、顶面四角、四条立柱。"""
    base, top = cube_points(square, sign)
    b = project(base, pose, K, dist)
    t = project(top, pose, K, dist)

    overlay = frame.copy()
    cv2.fillConvexPoly(overlay, b.astype(np.int32), (60, 200, 255))
    cv2.fillConvexPoly(overlay, t.astype(np.int32), (60, 120, 255))
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

    cv2.polylines(frame, [b.astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.polylines(frame, [t.astype(np.int32)], True, (0, 200, 255), 2, cv2.LINE_AA)
    for i in range(4):
        cv2.line(frame, tuple(b[i].astype(int)), tuple(t[i].astype(int)),
                 (0, 255, 255), 2, cv2.LINE_AA)


def draw_axes(frame: np.ndarray, pose: Pose, K: np.ndarray, dist: np.ndarray,
              square: float, sign: float, length: float = 2.0) -> None:
    """从棋盘中心画 X(红)、Y(绿)、可见侧法向(蓝) 三根轴。"""
    axis = np.float32([
        [0, 0, 0],
        [length * square, 0, 0],
        [0, length * square, 0],
        [0, 0, sign * length * square],
    ])
    uv = project(axis, pose, K, dist).astype(int)
    origin = tuple(uv[0])
    for endpoint, color in ((uv[1], (0, 0, 255)), (uv[2], (0, 255, 0)), (uv[3], (255, 0, 0))):
        cv2.arrowedLine(frame, origin, tuple(endpoint), color, 2, cv2.LINE_AA, tipLength=0.25)


def draw_overlay(frame: np.ndarray, lines: list[str], color=(255, 255, 255)) -> None:
    """左上角信息栏；OpenCV 画不了中文，因此这里只用英文与数字。"""
    for i, text in enumerate(lines):
        y = 22 + 20 * i
        cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    color, 1, cv2.LINE_AA)


def draw_invalid(frame: np.ndarray, frame_index: int, source_index: int) -> None:
    """位姿无效：不画线框，只在画面上明确标记该帧。"""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (4, 4), (w - 5, h - 5), (0, 0, 255), 2)
    text = f"NO POSE  play={frame_index}  src={source_index}"
    cv2.putText(frame, text, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 255), 2, cv2.LINE_AA)
