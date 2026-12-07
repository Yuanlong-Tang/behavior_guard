#!/usr/bin/env python
"""命令行入口。

用法示例（在 behavior_guard/ 下执行）::

    env/bin/python run.py                                  # 用默认配置跑 demo 视频
    env/bin/python run.py --source data/videos/demo_pan.mp4 --show
    env/bin/python run.py --source 0 --weights weights/yolov8s.pt     # 摄像头
    env/bin/python run.py --source rtsp://user:pwd@ip:554/stream --no-fft
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
# ultralytics 默认往 ~/.config 写设置；本机该目录不可写，改到项目内
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "env" / ".yolo"))

from guard.config import load_config  # noqa: E402
from guard.pipeline import GuardPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="安防场景人员行为识别与异常检测")
    p.add_argument("--config", default=None, help="YAML 配置文件路径")
    p.add_argument("--source", default=None, help="视频文件 / RTSP / 摄像头编号")
    p.add_argument("--weights", default=None, help="YOLOv8 权重路径")
    p.add_argument("--device", default=None, help="auto / cpu / cuda:0")
    p.add_argument("--tracker", default=None, help="bytetrack.yaml 或 botsort.yaml")
    p.add_argument("--conf", type=float, default=None, help="检测置信度阈值")
    p.add_argument("--imgsz", type=int, default=None, help="推理分辨率")
    p.add_argument("--max-frames", type=int, default=None, help="最多处理多少帧")
    p.add_argument("--fft", dest="fft", action="store_true", default=None, help="启用 FFT 预处理")
    p.add_argument("--no-fft", dest="fft", action="store_false", help="关闭 FFT 预处理")
    p.add_argument("--show", action="store_true", default=None, help="弹窗实时预览")
    p.add_argument("--no-save", dest="save", action="store_false", default=None, help="不写输出视频")
    # ---- 实时流（摄像头 / RTSP）----
    p.add_argument("--backend", default=None, help="实时流后端: auto / ffmpeg / v4l2 / gstreamer")
    p.add_argument("--rtsp-transport", default=None, choices=["tcp", "udp"], help="RTSP 传输层，默认 tcp")
    p.add_argument("--no-reconnect", action="store_true", help="断流不自动重连")
    p.add_argument("--force-live", action="store_true", help="把文件也当成实时流读（联调用）")
    p.add_argument("--fourcc", default=None, help="USB 摄像头像素格式，如 MJPG / YUYV")
    p.add_argument("--width", type=int, default=None, help="强制采集宽度（USB 摄像头）")
    p.add_argument("--height", type=int, default=None, help="强制采集高度（USB 摄像头）")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    live = cfg.setdefault("video", {}).setdefault("live", {})
    if args.backend:
        live["backend"] = args.backend
    if args.rtsp_transport:
        live["rtsp_transport"] = args.rtsp_transport
    if args.no_reconnect:
        live["reconnect"] = False
    if args.fourcc:
        live["fourcc"] = args.fourcc
    if args.width:
        cfg["video"]["width"] = args.width
    if args.height:
        cfg["video"]["height"] = args.height
    pipe = GuardPipeline(
        cfg,
        source=args.source,
        weights=args.weights,
        device=args.device,
        use_fft=args.fft,
        show=args.show,
        save_video=args.save,
        max_frames=args.max_frames,
        conf=args.conf,
        imgsz=args.imgsz,
        tracker=args.tracker,
        force_live=args.force_live,
    )
    print(f"[info] 视频源={pipe.source_cfg} 权重={cfg['detector']['weights']} 设备={pipe.detector.device}")
    print(f"[info] FFT 预处理={'开' if pipe.fft else '关'}")
    stats = pipe.run()
    print("[done] " + json.dumps(stats, ensure_ascii=False, indent=2))
    if stats.get("source_kind") == "live" and stats.get("frames", 0) == 0:
        print(
            "[error] 实时流一帧都没读到。先用探测工具确认源可用：\n"
            f"        env/bin/python scripts/probe_camera.py --source '{pipe.source_cfg}'",
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
