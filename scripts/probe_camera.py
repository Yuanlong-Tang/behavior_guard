#!/usr/bin/env python
"""摄像头 / 视频源连通性探测工具 —— 接上设备先跑这个。

先确认“通不通、多少帧、有没有延迟”，再去跑检测流水线：

    env/bin/python scripts/probe_camera.py --source 0                      # USB 摄像头
    env/bin/python scripts/probe_camera.py --source /dev/video0
    env/bin/python scripts/probe_camera.py --source "rtsp://admin:pass@192.168.1.64:554/Streaming/Channels/101"
    env/bin/python scripts/probe_camera.py --source 0 --width 1280 --height 720 --fps 30
    env/bin/python scripts/probe_camera.py --source data/videos/demo_pan.mp4

输出：源类型、后端、分辨率、fourcc、设备上报 FPS、实测 FPS、丢帧、重连次数、首帧延迟，
并可用 --save 保存一帧截图，先确认“画面是不是我要的那一路”。
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from guard.config import get_path, load_config  # noqa: E402
from guard.video import LiveSource, is_live_source, open_video  # noqa: E402


def build_source(source: str | int, live_cfg: dict, width: int | None, height: int | None):
    live_cfg = dict(live_cfg)
    if width:
        live_cfg["_width"] = width
    if height:
        live_cfg["_height"] = height
    return open_video(
        source,
        live_cfg=live_cfg,
        width=width,
        height=height,
        fps_fallback=25.0,
    )


def probe(source: str | int, seconds: float, live_cfg: dict, save: str | None) -> int:
    kind = "实时流（摄像头/RTSP）" if is_live_source(source) else "视频文件"
    print(f"== 探测 {source!r} ==")
    print(f"   类型判定: {kind}")

    t_open = time.perf_counter()
    try:
        src = build_source(source, live_cfg, live_cfg.get("_width"), live_cfg.get("_height"))
    except Exception as exc:
        print(f"[FAIL] 打开失败: {exc}")
        return 2

    if isinstance(src, LiveSource):
        src.start()
        # 等首帧：打开就失败（端口拒绝/DNS 错）时立刻退出，不必等满 read_timeout
        frame = None
        deadline = time.monotonic() + float(live_cfg.get("read_timeout_s", 8.0))
        while time.monotonic() < deadline:
            frame = src.read(timeout=0.25)
            if frame is not None:
                break
            if src.stats["open_failures"] > 0 and not src.connected:
                break
        open_ms = (time.perf_counter() - t_open) * 1000
        if frame is None:
            st0 = src.stats
            print(
                f"[FAIL] 没读到帧（耗时 {open_ms:.0f} ms，尝试打开 {int(st0['open_attempts'])} 次，"
                f"失败 {int(st0['open_failures'])} 次）"
            )
            print(f"       后端: {src.backend}   错误: {src.error or '未知'}")
            print("       排查顺序：")
            print("         1) 先用 VLC / ffplay 打开同一 URL —— 播不了就是网络/账号/编码问题")
            print("         2) 海康: /Streaming/Channels/101（1=通道1, 01=主码流, 02=子码流）")
            print("            大华: /cam/realmonitor?channel=1&subtype=0")
            print("            宇视: /media/video1    雄迈/通用IPC: /11 或 /live/ch0")
            print("         3) 密码含 @ : / ? # % 等字符必须 URL 编码（@ → %40，: → %3A）")
            print("         4) 换传输: --rtsp-transport udp；换后端: --backend v4l2 / ffmpeg")
            print("         5) 确认摄像头和本机在同一网段: ping 192.168.1.64")
            src.release()
            return 3

        print(f"   后端: {src.backend}")
        print(f"   源信息: {src.describe()}")
        print(f"   首帧延迟: {open_ms:.0f} ms")
        if not src.connected:
            print("   [warn] 首帧后连接已断开（正在重连），注意网络稳定性")
        if save:
            cv2.imwrite(save, frame.image)
            print(f"   截图: {save}")

        n = 0
        timeouts = 0
        t0 = time.time()
        last = frame
        while time.time() - t0 < seconds:
            f = src.read(timeout=2.0)
            if f is None:
                timeouts += 1
                print("   [warn] 读帧超时（断流？看重连次数）")
                continue
            n += 1
            last = f
        elapsed = max(time.time() - t0, 1e-6)
        st = src.stats
        print(f"   实测: {n} 帧 / {elapsed:.1f}s = {n / elapsed:.1f} FPS")
        print(f"   丢帧: {int(st['dropped'])}（处理慢只丢帧，不累积延迟）")
        print(f"   重连: {int(st['reconnects'])} 次 | 读失败: {int(st['read_failures'])} 次 | 超时: {timeouts}")
        if save:
            cv2.imwrite(save, last.image)
        src.release()
        if n == 0:
            print("[FAIL] 一帧都没读到")
            return 3
        ok = n / elapsed >= 5.0
        print("[OK] 源可用" if ok else "[WARN] 帧率偏低（<5 FPS），检查网络或降低分辨率/换子码流")
        return 0

    # 文件
    print(f"   {src.describe()}")
    n = 0
    t0 = time.time()
    last = None
    for frame in src.frames():
        n += 1
        last = frame
        if time.time() - t0 > seconds:
            break
    elapsed = max(time.time() - t0, 1e-6)
    print(f"   实测读取: {n} 帧 / {elapsed:.1f}s = {n / elapsed:.1f} FPS")
    if save and last is not None:
        cv2.imwrite(save, last.image)
        print(f"   截图: {save}")
    src.release()
    return 0 if n else 3


def scan_devices(live_cfg: dict, max_index: int = 6) -> int:
    """枚举本机摄像头：/dev/video* + 逐个索引试打开，告诉你该用哪个 --source。"""
    devs = sorted(glob.glob("/dev/video*"))
    print(f"== 发现 {len(devs)} 个 /dev/video* 节点 ==")
    for d in devs:
        print(f"   {d}")
    if not devs:
        print("   没有 video 设备节点 → 摄像头没被系统识别（换线/换口/检查 BIOS 或权限）")
    found: list[int] = []
    for idx in range(max_index):
        src = LiveSource(idx, open_timeout_s=1.5, read_timeout_s=1.5, max_backoff_s=1.0, reconnect=False,
                         backend=live_cfg.get("backend", "auto"))
        src.start()
        frame = src.read(timeout=2.0)
        if frame is not None:
            h, w = frame.image.shape[:2]
            print(f"   索引 {idx}: 可用 {w}x{h} fourcc={src._fourcc or '?'} "
                  f"fps={src.stats['measured_fps']:.0f} → --source {idx}")
            found.append(idx)
        else:
            print(f"   索引 {idx}: 打不开")
        src.release()
    if found:
        print(f"\n[OK] 可用索引: {found}，例如: env/bin/python run.py --source {found[0]} --show")
        return 0
    print("\n[FAIL] 没有可用摄像头。排查: ls -l /dev/video* / 权限 / 是否被其它程序占用（如浏览器、OBS）")
    return 3


def main() -> int:
    ap = argparse.ArgumentParser(description="摄像头/视频源连通性探测")
    ap.add_argument("--source", default=None, help="0 / /dev/video0 / rtsp://... / 视频文件路径")
    ap.add_argument("--scan", action="store_true", help="枚举本机 USB 摄像头索引")
    ap.add_argument("--seconds", type=float, default=5.0, help="探测时长（默认 5s）")
    ap.add_argument("--backend", default=None, help="auto / ffmpeg / v4l2 / gstreamer")
    ap.add_argument("--rtsp-transport", default=None, choices=["tcp", "udp"])
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--no-reconnect", action="store_true")
    ap.add_argument("--fourcc", default=None, help="USB 摄像头像素格式，如 MJPG / YUYV")
    ap.add_argument("--save", default=None, help="保存一帧截图，例如 data/outputs/probe.jpg")
    args = ap.parse_args()

    live_cfg = dict(get_path(load_config(), "video.live", {}) or {})
    if args.backend:
        live_cfg["backend"] = args.backend
    if args.rtsp_transport:
        live_cfg["rtsp_transport"] = args.rtsp_transport
    if args.no_reconnect:
        live_cfg["reconnect"] = False
    if args.fps:
        live_cfg["fps"] = args.fps
    if args.fourcc:
        live_cfg["fourcc"] = args.fourcc

    if args.scan:
        return scan_devices(live_cfg)
    if not args.source:
        ap.error("需要 --source 或 --scan")
    source: str | int = int(args.source) if str(args.source).isdigit() else args.source
    return probe(source, args.seconds, live_cfg, args.save)


if __name__ == "__main__":
    raise SystemExit(main())
