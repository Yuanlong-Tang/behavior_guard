#!/usr/bin/env python
"""环境冒烟测试：装完环境后跑这一个脚本就知道能不能开工。

覆盖：
  [1] 依赖版本与 GPU 可用性检查
  [2] FFT 预处理（同态滤波 / 陷波滤波）单元验证
  [3] 行为规则单元验证（摔倒 / 打架 / 徘徊 / 闯入，纯逻辑，不依赖模型）
  [4] 端到端流水线（YOLOv8 + ByteTrack + 规则 + 输出视频）

    env/bin/python tests/smoke_test.py            # 全部
    env/bin/python tests/smoke_test.py --quick    # 跳过端到端
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
# 本机 ~/.config 不可写，把 ultralytics 设置目录放到项目内
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "env" / ".yolo"))

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str):
    """装饰器：记录每一步的通过/失败，失败不中断。"""

    def wrapper(fn):
        def run(*a, **kw):
            try:
                msg = fn(*a, **kw) or ""
                RESULTS.append((name, True, str(msg)))
                print(f"  \033[32mPASS\033[0m {name} {msg}")
                return True
            except Exception as exc:
                RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))
                print(f"  \033[31mFAIL\033[0m {name} → {type(exc).__name__}: {exc}")
                traceback.print_exc()
                return False

        return run

    return wrapper


# ----------------------------------------------------------------------
# [1] 依赖与硬件
# ----------------------------------------------------------------------
@check("[1a] 依赖版本")
def test_versions() -> str:
    import cv2
    import torch
    import torchvision
    import ultralytics

    print(
        f"       torch={torch.__version__} torchvision={torchvision.__version__} "
        f"ultralytics={ultralytics.__version__} opencv={cv2.__version__}"
    )
    return ""


@check("[1b] GPU 可用性")
def test_cuda() -> str:
    import torch

    if not torch.cuda.is_available():
        return "（未检测到可用 CUDA → 走 CPU；若在真机上仍如此，请看 README 的 GPU 排障）"
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    return f"{name} sm_{cap[0]}{cap[1]}"


# ----------------------------------------------------------------------
# [2] FFT 预处理
# ----------------------------------------------------------------------
@check("[2a] 同态滤波：压制低频光照不均")
def test_homomorphic() -> str:
    from guard.preprocess.fft import HomomorphicFilter

    h, w = 240, 320
    # 左暗右亮的渐变背景 + 一个“人形”亮块
    ramp = np.tile(np.linspace(20, 235, w, dtype=np.float32), (h, 1))
    img = np.dstack([ramp, ramp, ramp]).astype(np.uint8)
    img[80:200, 150:190] = (60, 60, 60)

    flt = HomomorphicFilter(cutoff=0.10, gamma_low=0.55, gamma_high=1.6, blend=1.0)
    out = flt.apply(img)
    assert out.shape == img.shape and out.dtype == np.uint8

    before = float(img.astype(np.float32).mean(axis=1).std())   # 逐行均值的离散度
    after = float(out.astype(np.float32).mean(axis=1).std())
    assert after < before * 0.98, f"低频光照不均未被压制: {before:.2f} → {after:.2f}"
    return f"行亮度离散度 {before:.2f} → {after:.2f}"


@check("[2b] 陷波滤波：压制周期性条纹噪声")
def test_notch() -> str:
    from guard.preprocess.fft import PeriodicNoiseFilter

    h, w = 240, 320
    base = np.full((h, w), 128, np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = 30.0 * np.sin(2 * np.pi * xx / 8.0)  # 每 8 px 一条的横向条纹
    img = np.clip(base + stripes, 0, 255).astype(np.uint8)
    img = np.dstack([img] * 3)

    flt = PeriodicNoiseFilter(peaks=6, radius=6, dc_guard=12)
    out = flt.apply(img)

    def stripe_energy(gray: np.ndarray) -> float:
        f = np.abs(np.fft.rfft(gray.astype(np.float32), axis=1)).mean(axis=0)
        return float(f[1:].max())

    before = stripe_energy(img[..., 0])
    after = stripe_energy(out[..., 0])
    assert after < before * 0.5, f"条纹未被抑制: {before:.1f} → {after:.1f}"
    return f"条纹峰值能量 {before:.1f} → {after:.1f}（被抑制 {100 * (1 - after / before):.0f}%）"


@check("[2c] Retinex：暗场景整体提亮")
def test_retinex() -> str:
    from guard.preprocess.fft import RetinexFilter

    img = (np.random.RandomState(0).rand(120, 160, 3) * 25 + 10).astype(np.uint8)  # 很暗的画面
    out = RetinexFilter().apply(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out.mean() > img.mean() * 1.5, f"未被提亮: {img.mean():.1f} → {out.mean():.1f}"
    return f"平均亮度 {img.mean():.1f} → {out.mean():.1f}（实验性方案，默认配置未启用）"


# ----------------------------------------------------------------------
# [3] 行为规则（纯逻辑，不加载模型）
# ----------------------------------------------------------------------
def _mk_det(tid: int, cx: float, cy: float, w: float, h: float):
    from guard.detect.yolo import Detection

    return Detection(tid=tid, x1=cx - w / 2, y1=cy - h / 2, x2=cx + w / 2, y2=cy + h / 2, score=0.9)


@check("[3a] 摔倒规则：直立 → 卧倒")
def test_fall_rule() -> str:
    from guard.behavior.features import TrackMemory
    from guard.behavior.rules import FallRule

    memory = TrackMemory()
    rule = FallRule({"ratio_thresh": 1.15, "min_upright_ratio": 1.6, "confirm_frames": 6, "min_box_height": 10})
    events = []
    for i in range(30):
        lying = i >= 12
        det = _mk_det(1, 300, 300, 90 if lying else 40, 45 if lying else 110)
        tracks = memory.update([det], i, i / 25)
        events += rule.update([det], tracks, i, i / 25, (540, 960))
    assert events, "摔倒未被识别"
    return f"第 {events[0].frame} 帧报警: {events[0].message}"


@check("[3b] 徘徊规则：来回走")
def test_loiter_rule() -> str:
    from guard.behavior.features import TrackMemory
    from guard.behavior.rules import LoiterRule

    memory = TrackMemory(history_len=200)
    rule = LoiterRule(
        {"window_sec": 3.0, "max_displacement": 0.8, "min_path_ratio": 2.5, "min_frames": 20}, cooldown_sec=0.0
    )
    events = []
    for i in range(120):
        cx = 400 + 60 * np.sin(2 * np.pi * i / 20.0)  # 在原地来回摆动
        det = _mk_det(7, float(cx), 300, 40, 110)
        tracks = memory.update([det], i, i / 25)
        events += rule.update([det], tracks, i, i / 25, (540, 960))
    assert events, "徘徊未被识别"
    return f"第 {events[0].frame} 帧报警: {events[0].message}"


@check("[3c] 打架规则：贴近 + 剧烈运动")
def test_fight_rule() -> str:
    from guard.behavior.features import TrackMemory
    from guard.behavior.rules import FightRule

    memory = TrackMemory()
    rule = FightRule({"n_frames": 8, "dist_ratio": 1.25, "speed_ratio": 0.55}, cooldown_sec=0.0)
    events = []
    # 两人贴身在原地剧烈扭打：二维复合正弦，避免速度恰好同时归零导致计数被清零
    for i in range(60):
        a = _mk_det(1, 400 + 40 * np.sin(3.0 * i), 300 + 40 * np.cos(3.7 * i), 40, 110)
        b = _mk_det(2, 470 + 40 * np.cos(3.0 * i), 305 + 40 * np.sin(3.7 * i), 40, 110)
        dets = [a, b]
        tracks = memory.update(dets, i, i / 25)
        events += rule.update(dets, tracks, i, i / 25, (540, 960))
    assert events, "打架未被识别"
    return f"第 {events[0].frame} 帧报警: {events[0].message}"


@check("[3d] 闯入规则：进入禁入区")
def test_intrusion_rule() -> str:
    from guard.behavior.features import TrackMemory
    from guard.behavior.rules import IntrusionRule

    zone = [{"name": "禁区", "polygon": [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]]}]
    memory = TrackMemory()
    rule = IntrusionRule({"zones": zone, "confirm_frames": 3}, cooldown_sec=0.0)
    events = []
    for i in range(10):
        det = _mk_det(3, 800, 300, 40, 110)  # 落在画面右半 → 禁区内
        tracks = memory.update([det], i, i / 25)
        events += rule.update([det], tracks, i, i / 25, (540, 960))
    assert events, "闯入未被识别"
    return f"第 {events[0].frame} 帧报警: {events[0].message}"


# ----------------------------------------------------------------------
# [4] 端到端
# ----------------------------------------------------------------------
@check("[4a] demo 视频素材")
def test_demo_video() -> str:
    video = PROJECT_ROOT / "data" / "videos" / "demo_pan.mp4"
    if not video.exists():
        import subprocess

        subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "make_demo_video.py")], check=True)
    assert video.exists() and video.stat().st_size > 10_000, "demo 视频缺失"
    return f"{video.name} ({video.stat().st_size / 1024:.0f} KB)"


@check("[4b] 端到端：YOLOv8 + ByteTrack + 规则 + 输出")
def test_end_to_end() -> str:
    from guard.config import load_config
    from guard.pipeline import GuardPipeline

    cfg = load_config()
    cfg["video"]["source"] = "data/videos/demo_pan.mp4"
    cfg["output"]["video_path"] = "data/outputs/smoke_annotated.mp4"
    cfg["events"]["save_jsonl"] = "data/outputs/smoke_events.jsonl"
    pipe = GuardPipeline(cfg, max_frames=40)
    stats = pipe.run()
    assert stats["frames"] == 40, f"帧数异常: {stats['frames']}"
    out = Path(stats["output_video"])
    assert out.exists() and out.stat().st_size > 10_000, "输出视频未生成"
    return (
        f"{stats['frames']} 帧 / {stats['avg_fps']:.1f} FPS / device={stats['device']} / "
        f"FFT={stats['fft']} / 事件={stats['events']} / 输出 {out.name}"
    )


# ----------------------------------------------------------------------
# [5] 实时流通道（摄像头 / RTSP 的读帧线程与重连）
# ----------------------------------------------------------------------
@check("[5a] 实时流通道：后台线程抓帧 + 只取最新帧")
def test_live_source() -> str:
    from guard.video import LiveSource

    src = LiveSource("data/videos/demo_pan.mp4", fps=25, reconnect=False, warmup_frames=1)
    src.start()
    got = []
    t0 = time.time()
    while time.time() - t0 < 1.0:
        f = src.read(timeout=0.5)
        if f is not None:
            got.append(f)
    src.release()
    assert len(got) > 10, f"读帧太少: {len(got)}"
    assert got[-1].index > got[0].index, "帧序号没有递增"
    assert got[-1].time_s >= got[0].time_s, "时间基准不是单调的"
    return f"1s 读到 {len(got)} 帧，丢帧 {int(src.stats['dropped'])}（覆盖式取帧）"


@check("[5b] 断流自动重连：源晚到 2s 也能接上")
def test_live_reconnect() -> str:
    from guard.video import LiveSource

    tmp = PROJECT_ROOT / "data" / "outputs" / "_late_source.mp4"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.unlink(missing_ok=True)
    src = LiveSource(str(tmp), fps=25, reconnect=True, open_timeout_s=1.0,
                     read_timeout_s=2.0, max_backoff_s=1.0)
    src.start()
    try:
        time.sleep(2.0)
        shutil.copy(PROJECT_ROOT / "data" / "videos" / "demo_pan.mp4", tmp)  # 模拟相机恢复
        frame = None
        t0 = time.time()
        while time.time() - t0 < 6:
            frame = src.read(timeout=1.0)
            if frame is not None:
                break
        st = src.stats
        assert frame is not None, "重连后仍未拿到帧"
        assert st["open_failures"] > 0, "没有发生打开失败，用例没测到重连路径"
        return (
            f"尝试 {int(st['open_attempts'])} 次 / 失败 {int(st['open_failures'])} 次后连上，"
            f"重连计数 {int(st['reconnects'])}"
        )
    finally:
        src.release()
        tmp.unlink(missing_ok=True)


@check("[5c] 后端参数：USB(V4L2) 不得传 FFmpeg 超时参数")
def test_param_attempts() -> str:
    from guard.video import LiveSource

    src = LiveSource(0, open_timeout_s=3, read_timeout_s=3)
    usb_attempts = src.param_attempts(is_usb=True, backend_name="auto")
    net_attempts = src.param_attempts(is_usb=False, backend_name="auto")
    ffmpeg_usb = src.param_attempts(is_usb=True, backend_name="ffmpeg")
    # OpenCV 5 的 V4L2 后端不接受 OPEN/READ_TIMEOUT_MSEC，传了会直接打开失败
    assert usb_attempts == [[]], f"USB 不应带超时参数，实际: {usb_attempts}"
    assert net_attempts[0] and net_attempts[-1] == [], "网络流应先带超时参数、失败后退回不带"
    assert ffmpeg_usb[0] and ffmpeg_usb[-1] == [], "显式 ffmpeg 后端应带超时参数并留退路"
    # 真实尝试一次不存在的设备：必须优雅失败（不抛异常）
    assert src._open_capture() is None
    assert "USB 摄像头" in src.error
    return "USB 走无参数路径；网络流先带超时再回退；打不开时优雅报错"


@check("[5d] probe 工具：打不通的源快速失败（不卡 30s）")
def test_probe_fail_fast() -> str:
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "probe_camera.py"),
         "--source", "rtsp://127.0.0.1:9/none", "--seconds", "0.5"],
        capture_output=True, text=True, timeout=60,
    )
    cost = time.time() - t0
    assert proc.returncode != 0, "打不通的源应该返回非 0"
    assert cost < 12, f"失败得太慢（{cost:.1f}s），超时参数没生效"
    return f"{cost:.1f}s 内失败并给出排查建议"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑不依赖模型的检查")
    args = ap.parse_args()

    print("=" * 72)
    print(" 安防行为识别系统 · 环境冒烟测试")
    print("=" * 72)
    print("\n[1] 依赖与硬件")
    test_versions()
    test_cuda()
    print("\n[2] FFT 频域预处理")
    test_homomorphic()
    test_notch()
    test_retinex()
    print("\n[3] 行为规则（纯逻辑）")
    test_fall_rule()
    test_loiter_rule()
    test_fight_rule()
    test_intrusion_rule()
    if not args.quick:
        print("\n[4] 端到端流水线")
        if test_demo_video():
            test_end_to_end()
        print("\n[5] 实时流通道（摄像头 / RTSP）")
        test_live_source()
        test_live_reconnect()
        test_param_attempts()
        test_probe_fail_fast()

    ok = sum(1 for _, passed, _ in RESULTS if passed)
    total = len(RESULTS)
    print("\n" + "=" * 72)
    print(f" 结果: {ok}/{total} 通过")
    for name, passed, msg in RESULTS:
        if not passed:
            print(f"   ✗ {name}: {msg}")
    print("=" * 72)
    return 0 if ok == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
