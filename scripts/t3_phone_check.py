"""检查手机拍摄的 9×6 棋盘图是否可检出。"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PATTERN = (9, 6)
SUFFIXES = (".jpg", ".jpeg", ".png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="work/calib_phone")
    args = parser.parse_args()

    folder = Path(args.dir)
    if not folder.is_dir():
        print(f"目录不存在：{folder}", file=sys.stderr)
        return 1
    files = sorted(path for path in folder.iterdir()
                   if path.suffix.lower() in SUFFIXES and path.is_file())
    if not files:
        print(f"目录中没有 jpg/jpeg/png：{folder}")
        return 0

    detected = 0
    sizes = []
    for path in files:
        image = cv2.imread(str(path))
        if image is None:
            print(f"{path.name}: 读取失败")
            continue
        height, width = image.shape[:2]
        sizes.append((path.name, width, height))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
        if found and len(corners) == 54:
            detected += 1
            hull = cv2.convexHull(corners.reshape(-1, 2).astype(np.float32))
            print(f"{path.name}: {width}×{height}，detected=1，"
                  f"points={len(corners)}，hull={cv2.contourArea(hull):.1f} px²")
        else:
            print(f"{path.name}: {width}×{height}，detected=0")

    total = len(sizes)
    print(f"总张数：{total}，检出：{detected}，"
          f"检出率：{detected / total * 100:.1f}%")
    counts = Counter(f"{width}×{height}" for _, width, height in sizes)
    print("分辨率种类：" + "，".join(f"{size}（{count} 张）"
                                for size, count in sorted(counts.items())))
    if len(counts) > 1:
        mode = counts.most_common(1)[0][0]
        odd = [name for name, width, height in sizes
               if f"{width}×{height}" != mode]
        print("尺寸与多数不一致：" + "，".join(odd))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
