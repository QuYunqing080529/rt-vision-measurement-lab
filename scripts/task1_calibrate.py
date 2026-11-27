"""任务一（1/3）：从原片前 7 秒自选帧，标定相机内参与畸变系数。

用法：
    python3 scripts/task1_calibrate.py                # 自动选帧并标定
    python3 scripts/task1_calibrate.py --list         # 只打印逐帧覆盖度指标
    python3 scripts/task1_calibrate.py --fix-k3       # 只估 k1,k2,p1,p2
    python3 scripts/task1_calibrate.py --windows 8 --max-frames 14
    python3 scripts/task1_calibrate.py --frames 0,20,40,60,80,100,120,140

产出：
    work/task1_calibration.npz      K / dist / image_size / square_size_m
    results/task1_selection.csv     选帧记录（帧号、时间、覆盖度指标、入选理由）
"""

from __future__ import annotations

import argparse
import csv
import json

import cv2
import numpy as np

import labkit as lk

QUADRANTS = ("左上", "右上", "左下", "右下")
BANDS = ("面积小(远)", "面积中", "面积大(近)")
MIN_HULL_AREA = 400.0   # px²，低于此值的视角对位姿解算贡献很小
MIN_TILT_DEG = 12.0


def scan() -> list[dict]:
    """遍历标定段，逐帧记录覆盖度指标。"""
    rows: list[dict] = []
    cap = cv2.VideoCapture(str(lk.VIDEO))
    if not cap.isOpened():
        raise SystemExit(f"无法打开 {lk.VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, lk.CAL_START)
    for index in range(lk.CAL_START, lk.CAL_STOP):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        points = lk.detect(gray)
        if points is None:
            rows.append({"frame": index, "time_s": index / fps, "ok": False})
            continue
        center = points.mean(axis=0)
        rows.append({
            "frame": index,
            "time_s": index / fps,
            "ok": True,
            "points": points,
            "area": lk.hull_area(points),
            "cx": float(center[0]),
            "cy": float(center[1]),
            "sharp": lk.sharpness(gray, points),
        })
    cap.release()
    return rows


def tilt_deg(points: np.ndarray, K: np.ndarray) -> float:
    """棋盘法向与相机光轴的夹角（度）；用初猜内参解一次即可。"""
    objp = lk.object_points(1.0)
    ok, rvec, _ = cv2.solvePnP(objp, points, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return float("nan")
    cos = abs(float(lk.rot(rvec)[2, 2]))
    return float(np.degrees(np.arccos(min(1.0, cos))))


def annotate(valid: list[dict], K0: np.ndarray) -> None:
    max_area = max(r["area"] for r in valid)
    sharp_median = float(np.median([r["sharp"] for r in valid]))
    for r in valid:
        r["area_frac"] = r["area"] / max_area
        r["area_band"] = min(2, int(r["area_frac"] * 3))
        r["quad"] = (0 if r["cx"] < 320 else 1) + (2 if r["cy"] >= 180 else 0)
        r["tilt"] = tilt_deg(r["points"], K0)
        r["usable"] = r["area"] >= MIN_HULL_AREA and r["sharp"] >= 0.30 * sharp_median


def select(valid: list[dict], windows: int, max_frames: int) -> list[dict]:
    """按时间段分窗：每窗取“倾角最大且面积够用”的一帧，再补 2 帧接近正对的视角。

    棋盘格标定最需要的是“朝向有变化”。本视频前 2 秒棋盘又大又正对，后 5 秒
    逐渐倾斜到 40°，所以按时间分窗能同时拿到面积与倾角两类变化。
    """
    pool = [r for r in valid if r["usable"]]
    if not pool:
        raise SystemExit("没有可用标定帧")

    span = lk.CAL_STOP - lk.CAL_START
    chosen: list[dict] = []
    for k in range(windows):
        lo = lk.CAL_START + span * k // windows
        hi = lk.CAL_START + span * (k + 1) // windows
        bucket = [r for r in pool if lo <= r["frame"] < hi]
        if bucket:
            chosen.append(max(bucket, key=lambda r: (r["tilt"], r["area"])))

    frontal = [r for r in pool if r["tilt"] < MIN_TILT_DEG]
    chosen += sorted(frontal, key=lambda r: -r["area"])[:2]

    unique = sorted({r["frame"]: r for r in chosen}.values(), key=lambda r: r["frame"])
    if len(unique) > max_frames:
        keep = sorted(unique, key=lambda r: -r["tilt"])[: max_frames - 2]
        keep += sorted(unique, key=lambda r: -r["area"])[:2]
        unique = sorted({r["frame"]: r for r in keep}.values(), key=lambda r: r["frame"])

    for r in unique:
        r["reason"] = (f"{BANDS[r['area_band']]}；中心{QUADRANTS[r['quad']]}；"
                       f"倾角{r['tilt']:.0f}°；凸包{r['area']:.0f}px²；"
                       f"清晰度{r['sharp']:.0f}")
    return unique


def evaluate_holdout(K, dist, objp) -> list[dict]:
    """在未参与标定的验收帧上做 PnP + 重投影，检查参数的泛化。"""
    results = []
    cap = cv2.VideoCapture(str(lk.VIDEO))
    for frame_index in lk.CHECK_FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        points = lk.detect(gray)
        if points is None:
            results.append({"frame": frame_index, "ok": False})
            continue
        pose = lk.solve_pose(points, objp, K, dist)
        results.append({
            "frame": frame_index,
            "time_s": frame_index / lk.FPS,
            "ok": pose is not None,
            "rmse_px": None if pose is None else round(pose.rmse_px, 4),
            "depth_m": None if pose is None else round(pose.depth_m, 4),
            "distance_m": None if pose is None else round(pose.distance_m, 4),
        })
    cap.release()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="任务一：棋盘格相机标定")
    parser.add_argument("--max-frames", type=int, default=14)
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--frames", type=str, default="")
    parser.add_argument("--square", type=float, default=0.020, help="格长（米）")
    parser.add_argument("--fix-k3", action="store_true", help="固定 k3，只估 4 个畸变参数")
    parser.add_argument("--tag", type=str, default="", help="输出文件后缀")
    parser.add_argument("--list", action="store_true", help="只打印逐帧指标")
    args = parser.parse_args()

    width, height = 640, 360
    K0 = np.array([[600.0, 0.0, width / 2], [0.0, 600.0, height / 2], [0.0, 0.0, 1.0]])

    rows = scan()
    valid = [r for r in rows if r["ok"]]
    print(f"标定段 {lk.CAL_START}-{lk.CAL_STOP - 1} 共 {len(rows)} 帧，"
          f"检出 {len(valid)} 帧，失败 {len(rows) - len(valid)} 帧")
    annotate(valid, K0)

    if args.list:
        print(f"{'frame':>5} {'t(s)':>6} {'hull':>7} {'frac':>5} {'cx':>6} {'cy':>6} "
              f"{'tilt':>5} {'sharp':>7} usable")
        for r in valid:
            print(f"{r['frame']:5d} {r['time_s']:6.2f} {r['area']:7.0f} {r['area_frac']:5.2f} "
                  f"{r['cx']:6.1f} {r['cy']:6.1f} {r['tilt']:5.1f} {r['sharp']:7.1f} "
                  f"{'Y' if r['usable'] else 'n'}")
        return

    if args.frames:
        wanted = {int(x) for x in args.frames.split(",") if x.strip()}
        chosen = [r for r in valid if r["frame"] in wanted]
        for r in chosen:
            r["reason"] = "手动指定"
    else:
        chosen = select(valid, args.windows, args.max_frames)
    if len(chosen) < 4:
        raise SystemExit("入选帧不足 4 帧")

    objp = lk.object_points(args.square)
    objpoints = [objp for _ in chosen]
    imgpoints = [r["points"].astype(np.float32).reshape(-1, 1, 2) for r in chosen]
    flags = cv2.CALIB_FIX_K3 if args.fix_k3 else 0

    print(f"\n入选 {len(chosen)} 帧：")
    for r in chosen:
        print(f"  f{r['frame']:4d}  t={r['time_s']:5.2f}s  倾角{r['tilt']:5.1f}°  {r['reason']}")

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, (width, height), K0.copy(), None, flags=flags,
    )

    per_view = []
    print("\n逐帧重投影误差：")
    for r, rvec, tvec in zip(chosen, rvecs, tvecs):
        projected, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        error = np.linalg.norm(projected.reshape(-1, 2) - r["points"], axis=1)
        rmse = float(np.sqrt(np.mean(error ** 2)))
        per_view.append({"frame": r["frame"], "rmse_px": rmse,
                         "tilt_deg": r["tilt"], "area_frac": r["area_frac"]})
        print(f"  f{r['frame']:4d}  rmse={rmse:6.3f} px  max={error.max():6.3f} px")

    print(f"\n标定 RMS（全部标定帧 54 点合计）= {rms:.4f} px")
    print("相机矩阵 K =\n", np.array2string(K, precision=4, suppress_small=True))
    print("畸变系数 dist =", np.array2string(dist.ravel(), precision=5))
    print(f"图像尺寸 = {width}×{height}，格长 = {args.square * 1000:.1f} mm")

    holdout = evaluate_holdout(K, dist, objp)
    print("\n未参与标定的验收帧（PnP + 重投影）：")
    for item in holdout:
        print(f"  {json.dumps(item, ensure_ascii=False)}")

    text_check = _check_text_side(chosen[0], K, dist, objp, args.square)

    suffix = f"_{args.tag}" if args.tag else ""
    npz = lk.ROOT / "results" / f"task1_calibration{suffix}.npz"
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, K=K, dist=dist, image_size=np.array([width, height]),
             square_size_m=np.array(args.square))
    print(f"\n已保存标定参数：{npz.relative_to(lk.ROOT)}")

    out = lk.ROOT / "results" / f"task1_selection{suffix}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rmse_by_frame = {item["frame"]: item["rmse_px"] for item in per_view}
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_frame", "time_s", "tilt_deg", "hull_area_px",
                         "area_frac", "reprojection_rmse_px", "in_calibration", "reason"])
        for r in chosen:
            writer.writerow([r["frame"], f"{r['time_s']:.3f}", f"{r['tilt']:.1f}",
                             f"{r['area']:.0f}", f"{r['area_frac']:.3f}",
                             f"{rmse_by_frame[r['frame']]:.3f}", 1, r["reason"]])
        for frame in lk.CHECK_FRAMES:
            writer.writerow([frame, f"{frame / lk.FPS:.3f}", "", "", "", "", 0,
                             "验收帧，未参与标定"])
    print(f"已保存选帧记录：{out.relative_to(lk.ROOT)}")

    print("\n摘要：")
    print(json.dumps({"frames": [r["frame"] for r in chosen],
                      "fix_k3": bool(args.fix_k3),
                      "calib_rms_px": round(rms, 4),
                      "holdout": holdout,
                      "plus_y_px": text_check.get("plus_y"),
                      "minus_y_px": text_check.get("minus_y")},
                     ensure_ascii=False, indent=2))


def _check_text_side(chosen: dict, K, dist, objp, square) -> dict:
    """把棋盘 (0, ±2 格, 0) 投回图像：印刷文字在 +Y 侧，应落在图像更下方。"""
    cap = cv2.VideoCapture(str(lk.VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, chosen["frame"])
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return {"ok": False, "reason": "取帧失败"}
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ok, rvec, tvec = cv2.solvePnP(objp, chosen["points"], K, dist,
                                  flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return {"ok": False, "reason": "PnP 失败"}
    result: dict = {"frame": chosen["frame"]}
    for name, points in {"plus_y": np.float32([[0, 2 * square, 0]]),
                         "minus_y": np.float32([[0, -2 * square, 0]])}.items():
        uv, _ = cv2.projectPoints(points, rvec, tvec, K, dist)
        u, v = uv.reshape(-1, 2)[0]
        result[name] = [round(float(u), 1), round(float(v), 1)]
        if 0 <= u < frame.shape[1] and 0 <= v < frame.shape[0]:
            patch = gray[max(int(v) - 3, 0):int(v) + 4, max(int(u) - 3, 0):int(u) + 4]
            result[f"{name}_mean_gray"] = round(float(patch.mean()), 1) if patch.size else None
    result["ok"] = result["plus_y"][1] > result["minus_y"][1]
    result["note"] = "+Y 是印刷文字侧（文字正向时朝下），应在图像中更靠下"
    print("\n文字侧核对（棋盘坐标投回图像）：")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
