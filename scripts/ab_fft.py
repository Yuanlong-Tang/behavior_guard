#!/usr/bin/env python
"""FFT 预处理 A/B 对比实验（写报告/简历时用得上的量化证据）。

对同一段视频分别跑三种设置，统计「人员检测框总数 / 平均置信度 / 每帧耗时」：

  raw      : 不做任何预处理
  gated    : 按 configs/default.yaml 的自适应门控做 FFT（默认部署方式）
  forced   : 每帧都强制做同态滤波（看清“无脑增强”的代价）

用法::

    env/bin/python scripts/ab_fft.py                                   # 用 demo 视频
    env/bin/python scripts/ab_fft.py --source data/videos/夜间.mp4
    env/bin/python scripts/ab_fft.py --source xxx.mp4 --frames 200 --save-frames
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "env" / ".yolo"))

from guard.config import get_path, load_config  # noqa: E402
from guard.detect.yolo import DetectorTracker  # noqa: E402
from guard.preprocess.fft import FFTSuite  # noqa: E402
from guard.video import VideoSource  # noqa: E402


def run_mode(frames: list[np.ndarray], det: DetectorTracker, suite: FFTSuite | None, mode: str) -> dict:
    n_box = 0
    scores: list[float] = []
    t_total = 0.0
    gated_on = 0
    for img in frames:
        t0 = time.perf_counter()
        if suite is None or mode == "raw":
            det_img = img
        elif mode == "forced":
            det_img = suite.apply_always(img)
            gated_on += 1
        else:
            det_img = suite.apply(img)
            gated_on += int(suite.last_active)
        dets = det.detect_only(det_img)
        t_total += time.perf_counter() - t0
        n_box += len(dets)
        scores += [d.score for d in dets]
    n = max(len(frames), 1)
    return {
        "boxes": n_box,
        "boxes_per_frame": n_box / n,
        "mean_score": float(np.mean(scores)) if scores else 0.0,
        "ms_per_frame": 1000 * t_total / n,
        "fft_active_frames": gated_on,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="视频路径，默认用 demo 视频")
    ap.add_argument("--frames", type=int, default=60, help="采样帧数")
    ap.add_argument("--stride", type=int, default=1, help="抽帧步长")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--save-frames", action="store_true", help="把三种结果拼图存到 data/outputs/")
    args = ap.parse_args()

    cfg = load_config()
    source = args.source or get_path(cfg, "video.source")
    src_path = Path(source)
    if not src_path.is_absolute():
        src_path = PROJECT_ROOT / src_path
    if not src_path.exists():
        print(f"[error] 找不到视频 {src_path}，先跑 scripts/make_demo_video.py")
        return 1

    src = VideoSource(str(src_path), max_frames=args.frames * args.stride)
    frames = [f.image for i, f in enumerate(src.frames()) if i % args.stride == 0][: args.frames]
    src.release()
    print(f"[info] 采样 {len(frames)} 帧 from {src_path.name}")

    det = DetectorTracker(
        weights=args.weights or get_path(cfg, "detector.weights"),
        device=get_path(cfg, "detector.device", "auto"),
        imgsz=int(get_path(cfg, "detector.imgsz", 640)),
        conf=float(get_path(cfg, "detector.conf", 0.3)),
    )
    suite = FFTSuite.from_config(get_path(cfg, "preprocess.fft", {}))

    rows = {}
    for mode in ("raw", "gated", "forced"):
        rows[mode] = run_mode(frames, det, suite, mode)
        r = rows[mode]
        print(
            f"  {mode:<7} 框/帧 {r['boxes_per_frame']:6.2f} | 平均置信度 {r['mean_score']:.3f} | "
            f"{r['ms_per_frame']:6.1f} ms/帧 | FFT 生效帧 {r['fft_active_frames']}"
        )

    if args.save_frames and frames:
        out = PROJECT_ROOT / "data" / "outputs"
        out.mkdir(parents=True, exist_ok=True)
        mid = frames[len(frames) // 2]
        tiles = [mid, suite.apply_always(mid) if suite else mid]
        cv2.imwrite(str(out / "fft_ab_compare.jpg"), np.vstack(tiles))
        print(f"[done] 对比图: {out / 'fft_ab_compare.jpg'}（上=原图，下=强制同态滤波）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
