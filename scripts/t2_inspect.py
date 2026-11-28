"""查看任务二某帧的候选框，可选导出标注图。"""

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lab.inputs import vehicle_case_files, vehicle_frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("a", "b"), required=True)
    parser.add_argument("--frame", type=int, default=0, help="片段内帧号，默认 0")
    parser.add_argument("--draw", action="store_true", help="导出候选框标注图")
    args = parser.parse_args()

    folder = vehicle_case_files(args.case)
    frames = vehicle_frames(args.case, folder)
    frame = next((f for f in frames if f.index == args.frame), None)
    if frame is None:
        print(f"片段 {args.case} 没有帧 {args.frame}", file=sys.stderr)
        return 1

    print(f"片段 {args.case} 帧 {frame.index}：原片 {frame.source_index}，"
          f"t={frame.time_s:.3f} s，blackout={frame.blackout}，"
          f"候选 {len(frame.candidates)} 个")
    for position, detection in enumerate(frame.candidates):
        x1, y1, x2, y2 = detection.xyxy
        cx, cy = detection.center
        print(f"  {position}: center=({cx:.1f}, {cy:.1f}) "
              f"size={x2 - x1:.1f}x{y2 - y1:.1f} conf={detection.confidence:.2f}")

    if not args.draw:
        return 0

    video = cv2.VideoCapture(str(folder / f"{args.case}_clean.mp4"))
    try:
        if not video.set(cv2.CAP_PROP_POS_FRAMES, frame.index):
            raise ValueError("无法定位 clean 视频帧")
        ok, image = video.read()
        if not ok:
            raise ValueError("无法读取 clean 视频帧")
    finally:
        video.release()

    for position, detection in enumerate(frame.candidates):
        x1, y1, x2, y2 = (round(value) for value in detection.xyxy)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cx, cy = (round(value) for value in detection.center)
        cv2.circle(image, (cx, cy), 2, (0, 0, 255), -1)
        cv2.putText(image, str(position), (x1, max(y1 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

    output = ROOT / "work" / f"t2_inspect_{args.case}_{frame.index}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), image):
        print(f"无法写入 {output}", file=sys.stderr)
        return 1
    print(f"已保存：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
