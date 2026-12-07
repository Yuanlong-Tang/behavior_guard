#!/usr/bin/env python
"""生成冒烟测试用的 demo 视频（无需外部数据集）。

做法：下载一张真实街景图（bus.jpg，含多人），然后在其上做缓慢平移，
构造出「人群一起移动」的视频，用来验证 检测 → 追踪 ID 稳定 → 输出视频
整条链路是否通畅。真实项目请把现场视频放进 data/videos/。

    env/bin/python scripts/make_demo_video.py
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMG_PATH = PROJECT_ROOT / "data" / "images" / "demo_scene.jpg"
VIDEO_PATH = PROJECT_ROOT / "data" / "videos" / "demo_pan.mp4"

# 含“人”的真实图片源，按顺序尝试（hg-mirror 在国内可直连，优先）
SOURCES = [
    "https://hf-mirror.com/datasets/Ultralytics/COCO8/resolve/main/images/val/000000000049.jpg",
    "https://hf-mirror.com/datasets/Ultralytics/COCO8/resolve/main/images/val/000000000036.jpg",
    "https://ultralytics.com/images/bus.jpg",
]


def download_image(url: str, dst: Path) -> bool:
    """下载并校验：必须能被 cv2 解码成一张正常大小的图片。"""
    try:
        print(f"[info] 下载 {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        if len(data) < 20_000:
            raise ValueError(f"文件过小 ({len(data)} B)")
        dst.write_bytes(data)
        if cv2.imread(str(dst)) is None:  # 不是图片（比如下到了 .pt 权重）
            raise ValueError("不是有效图片")
        return True
    except Exception as exc:
        print(f"[warn] 下载失败: {exc}")
        dst.unlink(missing_ok=True)
        return False


def fallback_image() -> np.ndarray:
    """离线兜底：画一个带“人影”的合成场景（YOLO 识别不到人，仅用于跑通链路）。"""
    img = np.zeros((720, 1280, 3), np.uint8) + 40
    cv2.rectangle(img, (0, 520), (1280, 720), (70, 70, 70), -1)
    for i, x in enumerate(range(200, 1100, 160)):
        cv2.rectangle(img, (x, 380), (x + 60, 560), (200, 200, 200), -1)
        cv2.circle(img, (x + 30, 350), 26, (210, 210, 210), -1)
    cv2.putText(img, "synthetic scene (no internet)", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return img


def build_video(
    base: np.ndarray, out: Path, size=(960, 540), fps=25, frames=150, variant: str = "normal"
) -> None:
    """把一张静态图做成带平移/光照变化的视频。

    variant="dark" 时额外模拟夜視低照度 + 左侧逆光 + 工频条纹，用来验证
    FFT 预处理在恶劣光照下的收益（配合 scripts/ab_fft.py 出量化对比）。
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    scale = max(w / base.shape[1], h / base.shape[0]) * 1.15  # 留出平移余量
    big = cv2.resize(base, (int(base.shape[1] * scale), int(base.shape[0] * scale)), interpolation=cv2.INTER_LINEAR)
    bw, bh = big.shape[1], big.shape[0]
    gradient = np.linspace(0.35, 1.25, w, dtype=np.float32)[None, :, None]  # 左暗右亮的逆光梯度

    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"无法写入 {out}")
    for i in range(frames):
        t = i / max(frames - 1, 1)
        # 前半段静止（让追踪器锁定 ID），后半段缓慢平移
        pan = 0.0 if t < 0.4 else (t - 0.4) / 0.6
        x0 = int((bw - w) * (0.15 + 0.5 * pan))
        y0 = int((bh - h) * 0.45)
        frame = big[y0 : y0 + h, x0 : x0 + w].copy().astype(np.float32)
        # 叠加一点光照变化，方便观察 FFT 同态滤波的效果
        gain = 0.75 + 0.45 * np.sin(2 * np.pi * t)
        if variant == "dark":
            frame *= 0.45 * gradient  # 低照度 + 逆光
            stripes = 8.0 * np.sin(2 * np.pi * np.arange(w) / 7.0)[None, :, None]  # 周期性条纹噪声
            frame += stripes
        else:
            frame *= gain
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(VIDEO_PATH))
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--variant", choices=["normal", "dark"], default="normal",
                    help="dark = 低照度+逆光+条纹噪声，用于验证 FFT 预处理收益")
    args = ap.parse_args()

    IMG_PATH.parent.mkdir(parents=True, exist_ok=True)
    base = None
    # 先看本地已有的图片（含之前下载的 COCO8 样张），避免重复下载
    for cand in [IMG_PATH, *sorted(IMG_PATH.parent.glob("*.jpg")), *sorted(IMG_PATH.parent.glob("*.png"))]:
        if cand.exists():
            img = cv2.imread(str(cand))
            if img is not None:
                base = img
                print(f"[info] 复用本地图片 {cand.name} ({img.shape[1]}x{img.shape[0]})")
                break
            cand.unlink(missing_ok=True)
    if base is None:
        for url in SOURCES:
            if download_image(url, IMG_PATH):
                base = cv2.imread(str(IMG_PATH))
                if base is not None:
                    break
    if base is None:
        print("[warn] 无法获取真实图片，改用合成场景（检测结果将为空）")
        base = fallback_image()

    build_video(base, Path(args.out), frames=args.frames, variant=args.variant)
    print(f"[done] demo 视频({args.variant}): {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
