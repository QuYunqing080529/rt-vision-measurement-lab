"""检测任务一棋盘格的内角点，并输出标注图。"""

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lab.inputs import WORK, board_frames

PATTERN = (9, 6)
MARKED = (0, 8, 9, 45, 53)


def detect(gray):
    """返回 54×2 角点和所用检测函数名。"""
    found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
    if found and len(corners) == 54:
        return corners.reshape(-1, 2), "findChessboardCornersSB"
    found, corners = cv2.findChessboardCorners(gray, PATTERN)
    if not found or len(corners) != 54:
        return None, "findChessboardCornersSB → findChessboardCorners 均未检出"
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners.reshape(-1, 2), "findChessboardCorners + cornerSubPix"


def annotate(image, points):
    canvas = image.copy()
    for x, y in points:
        cv2.circle(canvas, (round(x), round(y)), 3, (0, 255, 0), -1)
    for index in MARKED:
        x, y = points[index]
        cv2.putText(canvas, str(index), (round(x) + 6, round(y) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", nargs="?", type=int, default=0, help="原片帧号，默认 0")
    args = parser.parse_args()

    started = time.perf_counter()
    _, _, image = next(board_frames(args.frame, args.frame + 1))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    detect_started = time.perf_counter()
    points, method = detect(gray)
    detect_ms = (time.perf_counter() - detect_started) * 1000
    if points is None:
        print(f"帧 {args.frame} 未检出完整 9×6 内角点（{method}）", file=sys.stderr)
        return 1

    print(f"帧 {args.frame}：检出 {len(points)} 个内角点")
    for index in MARKED:
        x, y = points[index]
        print(f"  点 {index}: ({x:.1f}, {y:.1f})")
    print(f"检测函数：{method}")
    print(f"检测耗时：{detect_ms:.1f} ms")

    output = WORK / f"corners_{args.frame}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), annotate(image, points)):
        print(f"无法写入 {output}", file=sys.stderr)
        return 1
    print(f"已保存：{output.resolve()}")
    print(f"总耗时：{(time.perf_counter() - started) * 1000:.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
