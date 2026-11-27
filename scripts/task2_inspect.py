"""任务二（探查用）：把候选框、栅格与裁剪放大画在清晰帧上，便于人工核对。

用法：
    python3 scripts/task2_inspect.py --case a --frame 0 --boxes
    python3 scripts/task2_inspect.py --case a --frame 14 --grid 50
    python3 scripts/task2_inspect.py --case a --frame 14 --crop 850,150,1120,420 --grid 20 --zoom 2

注意：黑屏片段里没有图像信息，人工中心一律在 clean 视频上标。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab.inputs import vehicle_case_files, vehicle_frames  # noqa: E402


def load_clean(case: str, frame_index: int) -> np.ndarray:
    folder = vehicle_case_files(case)
    cap = cv2.VideoCapture(str(folder / f"{case}_clean.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"取不到 {case} 的 clean 第 {frame_index} 帧")
    return frame


def draw_grid(image: np.ndarray, step: int, offset: tuple[int, int] = (0, 0)) -> None:
    """栅格线按原图像素画，标签写原图坐标（offset 为裁剪原点）。"""
    h, w = image.shape[:2]
    ox, oy = offset
    for x in range(0, w, step):
        cv2.line(image, (x, 0), (x, h), (0, 255, 0), 1)
        cv2.putText(image, str(ox + x), (x + 2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    (0, 40, 255), 1, cv2.LINE_AA)
    for y in range(0, h, step):
        cv2.line(image, (0, y), (w, y), (0, 255, 0), 1)
        cv2.putText(image, str(oy + y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    (0, 40, 255), 1, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="任务二探查：候选框/栅格/裁剪")
    parser.add_argument("--case", choices=("a", "b"), required=True)
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--boxes", action="store_true", help="画出该帧的候选框")
    parser.add_argument("--grid", type=int, default=0, help="栅格步长（px）")
    parser.add_argument("--crop", type=str, default="", help="x0,y0,x1,y1")
    parser.add_argument("--zoom", type=float, default=1.0)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    folder = vehicle_case_files(args.case)
    frames = vehicle_frames(args.case, folder)
    by_index = {f.index: f for f in frames}
    if args.frame not in by_index:
        raise SystemExit(f"片段 {args.case} 没有帧 {args.frame}")
    info = by_index[args.frame]

    image = load_clean(args.case, args.frame)
    print(f"{args.case} 片段内第 {args.frame} 帧 = 原片 {info.source_index} 帧，"
          f"t={info.time_s:.4f}s，黑屏={info.blackout}，候选 {len(info.candidates)} 个")
    for k, cand in enumerate(info.candidates):
        x1, y1, x2, y2 = cand.xyxy
        cx, cy = cand.center
        print(f"  [{k}] centre=({cx:7.1f},{cy:7.1f}) box=({x1:7.1f},{y1:7.1f})-"
              f"({x2:7.1f},{y2:7.1f}) conf={cand.confidence:.2f}")
        if args.boxes:
            color = (0, 200, 255)
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.circle(image, (int(cx), int(cy)), 4, (0, 0, 255), -1)
            cv2.putText(image, f"{k}", (int(x1) + 2, int(y1) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    offset = (0, 0)
    if args.crop:
        x0, y0, x1, y1 = (int(float(v)) for v in args.crop.split(","))
        image = image[y0:y1, x0:x1]
        offset = (x0, y0)

    if args.grid:
        draw_grid(image, args.grid, offset)
    if args.zoom != 1.0:
        image = cv2.resize(image, None, fx=args.zoom, fy=args.zoom,
                           interpolation=cv2.INTER_NEAREST)

    out = args.out or f"work/inspect_{args.case}_{args.frame:02d}"
    path = Path(out if out.endswith(".png") else out + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
