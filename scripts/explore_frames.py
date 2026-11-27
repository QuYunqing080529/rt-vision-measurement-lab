"""临时探查脚本：按帧号导出 PNG，便于人工核对棋盘朝向与画面内容。"""

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "assets" / "chessboard_104435_preview.mp4"
OUT = ROOT / "work" / "frames"


def main(frames: list[int], video: Path = VIDEO, out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"无法打开 {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"video={video.name} fps={fps:.3f} frames={total} "
          f"size={int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    for index in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            print(f"frame {index}: decode failed")
            continue
        path = out / f"f{index:04d}.png"
        cv2.imwrite(str(path), frame)
        print(f"frame {index}: t={index / fps:.3f}s -> {path.name}")
    cap.release()


if __name__ == "__main__":
    args = sys.argv[1:]
    main([int(a) for a in args] if args else [0, 40, 80, 120, 167, 180, 240, 300, 360, 420])
