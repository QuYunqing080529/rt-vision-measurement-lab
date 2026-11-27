"""临时探查脚本：确认棋盘检测接口、角点排序与各帧检出情况。"""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "assets" / "chessboard_104435_preview.mp4"
OUT = ROOT / "work" / "probe"
PATTERN = (9, 6)
FLAGS_SB = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("opencv", cv2.__version__)
    has_sb = hasattr(cv2, "findChessboardCornersSB")
    print("findChessboardCornersSB:", has_sb)

    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("fps", fps, "total", total)

    hits, misses = [], []
    samples = {}
    for index in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = (False, None)
        mode = "sb"
        if has_sb:
            found, corners = cv2.findChessboardCornersSB(gray, PATTERN, FLAGS_SB)
        if not found:
            mode = "classic"
            found, corners = cv2.findChessboardCorners(gray, PATTERN, None)
            if found:
                corners = cv2.cornerSubPix(
                    gray, corners, (11, 11), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
                )
        if found:
            hits.append(index)
            if index in (0, 1, 20, 40, 80, 120, 167, 168, 180, 240, 300, 360, 420, 431, 440):
                samples[index] = (mode, corners.copy(), frame.copy())
        else:
            misses.append(index)
    cap.release()

    print(f"hits {len(hits)} misses {len(misses)}")
    print("miss ranges:", _ranges(misses))
    print("hit sample:", hits[:5], "...", hits[-5:] if hits else [])

    for index, (mode, corners, frame) in sorted(samples.items()):
        pts = corners.reshape(-1, 2)
        vis = frame.copy()
        cv2.drawChessboardCorners(vis, PATTERN, corners, True)
        for i, (x, y) in enumerate(pts):
            if i in (0, 8, 9, 45, 53):
                cv2.circle(vis, (int(x), int(y)), 4, (0, 0, 255), -1)
                cv2.putText(vis, str(i), (int(x) + 5, int(y) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, f"f{index} {mode} n={len(pts)}", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT / f"corners_{index:04d}.png"), vis)
        p0, p8, p9, p53 = pts[0], pts[8], pts[9], pts[53]
        print(f"f{index:4d} {mode:7s} p0=({p0[0]:6.1f},{p0[1]:6.1f}) "
              f"p8=({p8[0]:6.1f},{p8[1]:6.1f}) p9=({p9[0]:6.1f},{p9[1]:6.1f}) "
              f"p53=({p53[0]:6.1f},{p53[1]:6.1f}) "
              f"area={cv2.contourArea(pts.astype(np.float32)):8.0f}")


def _ranges(values: list[int]) -> str:
    if not values:
        return "-"
    out, start, prev = [], values[0], values[0]
    for v in values[1:]:
        if v == prev + 1:
            prev = v
            continue
        out.append(f"{start}-{prev}" if start != prev else f"{start}")
        start = prev = v
    out.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ",".join(out)


if __name__ == "__main__":
    main()
