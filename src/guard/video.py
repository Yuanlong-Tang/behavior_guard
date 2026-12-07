"""视频输入 / 输出封装，支持文件、USB 摄像头、RTSP/HTTP 网络流。

三个类：

- :class:`VideoSource` —— **文件**顺序读取（可循环、可限帧），时间基准 = 帧号/FPS。
- :class:`LiveSource` —— **实时流**（摄像头 / RTSP / MJPEG）读取。后台线程不停
  ``cap.read()``，只保留最新一帧（丢旧帧），因此下游处理慢时**不会累积延迟**；
  断流自动重连；时间基准用墙钟，符合行为规则“真实秒数”的语义。
- :class:`VideoWriter` —— 按源分辨率/FPS 写回标注视频。

实时流的三个关键点（也是接入摄像头最容易踩的坑）：

1. **延迟累积**：直接在主循环里 ``cap.read()``，若处理速度 < 相机帧率，缓冲区会
   越堆越多，画面越来越滞后。这里用“最新帧覆盖 + 丢帧计数”解决。
2. **断流**：RTSP 会因网络抖动/相机重启而断开，``cap.read()`` 之后会一直返回
   False 而不抛异常，必须在后台线程里检测并重连。
3. **打开阻塞**：FFmpeg 打开 RTSP 默认可能等几十秒。这里用
   ``CAP_PROP_OPEN_TIMEOUT_MSEC / CAP_PROP_READ_TIMEOUT_MSEC`` +
   ``OPENCV_FFMPEG_CAPTURE_OPTIONS`` 把超时压到秒级。
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator

import cv2
import numpy as np

LIVE_SCHEMES = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "udp://", "tcp://")

BACKENDS = {
    "auto": None,
    "ffmpeg": cv2.CAP_FFMPEG,
    "gstreamer": cv2.CAP_GSTREAMER,
    "v4l2": cv2.CAP_V4L2,
    "any": cv2.CAP_ANY,
}


@dataclass
class Frame:
    index: int          # 帧序号，从 0 开始
    image: np.ndarray   # BGR
    time_s: float       # 时间戳（文件=按帧率推算；实时流=墙钟秒数）


def is_live_source(source: str | int) -> bool:
    """判断某个 source 是否需要走实时流通道。"""
    if isinstance(source, int):
        return True
    s = str(source).strip()
    if s.isdigit() or s.startswith("/dev/video"):
        return True
    return s.lower().startswith(LIVE_SCHEMES)


# ----------------------------------------------------------------------
# 文件
# ----------------------------------------------------------------------
class VideoSource:
    """顺序读取视频文件。source 也可以是摄像头编号，但实时流建议用 LiveSource。"""

    def __init__(
        self,
        source: str | int,
        width: int | None = None,
        height: int | None = None,
        fps_fallback: float = 25.0,
        max_frames: int | None = None,
        loop: bool = False,
    ) -> None:
        self.source = source
        self.max_frames = max_frames
        self.loop = loop
        self.target_size = (int(width), int(height)) if width and height else None
        self.stats: dict[str, float] = {}

        self.cap = self._open(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频源: {source!r}")

        fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.fps = float(fps) if 1.0 < fps < 240.0 else float(fps_fallback)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    @staticmethod
    def _open(source: str | int) -> cv2.VideoCapture:
        if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
            cap = cv2.VideoCapture(int(source))
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        else:
            cap = cv2.VideoCapture(str(source))
        return cap

    def frames(self) -> Iterator[Frame]:
        idx = 0
        while True:
            ok, img = self.cap.read()
            if not ok:
                if self.loop and self.frame_count > 0:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            if self.target_size is not None:
                img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_LINEAR)
            yield Frame(index=idx, image=img, time_s=idx / self.fps)
            idx += 1
            if self.max_frames is not None and idx >= self.max_frames:
                break

    def release(self) -> None:
        self.cap.release()

    def describe(self) -> str:
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return f"文件 {os.path.basename(str(self.source))} {w}x{h} @ {self.fps:.0f}fps（{self.frame_count} 帧）"

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


# ----------------------------------------------------------------------
# 实时流（USB 摄像头 / RTSP / HTTP-MJPEG）
# ----------------------------------------------------------------------
class LiveSource:
    """实时视频源：后台线程抓帧 + 只保留最新帧 + 自动重连。

    典型用法::

        src = LiveSource("rtsp://admin:pass@192.168.1.64:554/Streaming/Channels/101")
        for frame in src.frames():
            ...

    读取语义：:meth:`read` 永远拿到“最新的那一帧”。下游处理慢时会丢帧
    （``stats["dropped"]`` 会增加），但不会堆出几秒的延迟。
    """

    def __init__(
        self,
        source: str | int,
        *,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        backend: str = "auto",
        rtsp_transport: str = "tcp",
        low_latency: bool = True,
        open_timeout_s: float = 8.0,
        read_timeout_s: float = 8.0,
        reconnect: bool = True,
        max_backoff_s: float = 10.0,
        fourcc: str | None = None,
        warmup_frames: int = 2,
        max_frames: int | None = None,
        max_read_failures: int = 5,
    ) -> None:
        self.source = source
        self.backend = backend
        self.rtsp_transport = rtsp_transport
        self.low_latency = low_latency
        self.open_timeout_s = open_timeout_s
        self.read_timeout_s = read_timeout_s
        self.reconnect = reconnect
        self.max_backoff_s = max_backoff_s
        self.fourcc = (fourcc or "").strip() or None
        self.warmup_frames = warmup_frames
        self.max_frames = max_frames
        self.max_read_failures = max_read_failures
        self.target_size = (int(width), int(height)) if width and height else None
        self.fps_hint = float(fps) if fps else 25.0
        self.fps = self.fps_hint

        self.stats: dict[str, float] = {
            "open_attempts": 0.0,
            "open_failures": 0.0,
            "opened": 0.0,
            "reconnects": 0.0,
            "frames": 0.0,
            "dropped": 0.0,
            "read_failures": 0.0,
            "measured_fps": 0.0,
        }

        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._slot: Frame | None = None
        self._slot_ready = False
        self._index = 0
        self._t0: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._resolution: tuple[int, int] | None = None
        self._fourcc: str = ""
        self._last_ts: float = 0.0
        self.error: str = ""

    # ---------------- 打开 / 环境 ----------------
    def _apply_ffmpeg_env(self) -> None:
        """给 FFmpeg 后端设置低延迟 / 超时参数（必须在创建 VideoCapture 之前）。"""
        if not str(self.source).lower().startswith(("rtsp://", "rtsps://")):
            return
        opts = [f"rtsp_transport;{self.rtsp_transport}", f"rw_timeout;{int(self.read_timeout_s * 1e6)}"]
        if self.low_latency:
            opts += ["fflags;nobuffer", "flags;low_delay", "max_delay;500000", "reorder_queue_size;0"]
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join(opts)

    def _timeout_params(self) -> list[int]:
        return [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(self.open_timeout_s * 1000),
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(self.read_timeout_s * 1000),
        ]

    def param_attempts(self, is_usb: bool, backend_name: str) -> list[list[int]]:
        """决定“带/不带超时参数”的尝试顺序。

        CAP_PROP_OPEN_TIMEOUT_MSEC / READ_TIMEOUT_MSEC 只有 FFmpeg 后端认；
        对 V4L2（USB 摄像头）传它们会被 OpenCV 5 判为“打开失败”，所以 USB
        默认一个参数都不传。网络流先带超时参数（避免卡 30s），失败再退回不带。
        """
        if is_usb and backend_name != "ffmpeg":
            return [[]]
        return [self._timeout_params(), []]

    def _try_open(self, src: str | int, api: int | None, params: list[int]) -> cv2.VideoCapture | None:
        """按给定后端/参数尝试打开；任何异常都吞掉并返回 None。"""
        try:
            cap = cv2.VideoCapture(src, api, params) if (api and params) else (
                cv2.VideoCapture(src, api) if api else cv2.VideoCapture(src)
            )
        except cv2.error as exc:  # OpenCV 5 对不支持的参数会直接抛错
            self.error = f"参数不被后端接受: {str(exc).strip().splitlines()[-1] if str(exc).strip() else exc}"
            return None
        except Exception as exc:  # pragma: no cover
            self.error = f"创建 VideoCapture 失败: {exc}"
            return None
        if not cap.isOpened():
            cap.release()
            return None
        return cap

    def _safe_set(self, cap: cv2.VideoCapture, prop: int, value: float) -> bool:
        try:
            return bool(cap.set(prop, value))
        except Exception:
            return False

    def _open_capture(self) -> cv2.VideoCapture | None:
        self.error = ""
        self._apply_ffmpeg_env()
        src: str | int = int(self.source) if str(self.source).isdigit() else str(self.source)
        backend_name = self.backend.lower()
        is_usb = isinstance(src, int) or str(src).startswith("/dev/video")
        if backend_name == "auto":
            api = cv2.CAP_V4L2 if is_usb else cv2.CAP_FFMPEG
        else:
            api = BACKENDS.get(backend_name)

        # 关键：CAP_PROP_OPEN/READ_TIMEOUT_MSEC 只有 FFmpeg 后端支持。
        # 对 V4L2（USB 摄像头）传这两个参数，OpenCV 5 会直接判“打开失败”。
        # 所以 USB 一律不带超时参数；网络流先带参数、失败再退回不带参数。
        attempts = self.param_attempts(is_usb, backend_name)

        cap: cv2.VideoCapture | None = None
        last_err = ""
        for params in attempts:
            cap = self._try_open(src, api, params)
            if cap is not None:
                break
            last_err = self.error
        if cap is None:
            where = "USB 摄像头" if is_usb else "网络流/文件"
            hint = ""
            if is_usb:
                hint = "（检查设备号：ls /dev/video*；权限：sudo usermod -aG video $USER 后重新登录）"
            self.error = f"打开 {where}失败（backend={backend_name}）{self.source!r}{hint}"
            if last_err:
                self.error += f"；最近错误: {last_err}"
            return None

        # 分辨率/帧率/格式必须在打开之后设置才生效（USB 摄像头）
        if is_usb:
            if self.target_size:
                self._safe_set(cap, cv2.CAP_PROP_FRAME_WIDTH, self.target_size[0])
                self._safe_set(cap, cv2.CAP_PROP_FRAME_HEIGHT, self.target_size[1])
            if self.fourcc:
                self._safe_set(cap, cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc[:4].ljust(4)))
            if self.fps_hint:
                self._safe_set(cap, cv2.CAP_PROP_FPS, self.fps_hint)
        self._safe_set(cap, cv2.CAP_PROP_BUFFERSIZE, 1)  # 尽量少缓冲；RTSP 上不一定生效

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self._resolution = (w, h) if w and h else None
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if 1.0 < fps < 240.0:
            self.fps = float(fps)
            self.stats["measured_fps"] = float(fps)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        self._fourcc = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)) if fourcc else ""
        self.error = ""
        return cap

    # ---------------- 后台线程 ----------------
    def start(self) -> "LiveSource":
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="live-source", daemon=True)
            self._thread.start()
        return self

    def _loop(self) -> None:
        backoff = 0.5
        failures = 0
        while not self._stop.is_set():
            if self._cap is None:
                self.stats["open_attempts"] += 1
                cap = self._open_capture()
                if cap is None:
                    self.stats["open_failures"] += 1
                    failures += 1
                    if not self.reconnect or failures >= self.max_read_failures * 4:
                        break
                    self._sleep(backoff)
                    backoff = min(backoff * 2, self.max_backoff_s)
                    continue
                self._cap = cap
                self.stats["opened"] += 1
                # 连上过又断开重连、或首次就失败后重试成功，都算“重连”
                if self.stats["opened"] > 1 or self.stats["open_failures"] > 0:
                    self.stats["reconnects"] += 1
                backoff = 0.5
                failures = 0
                for _ in range(max(self.warmup_frames, 0)):  # RTSP 首帧常是花屏/旧帧
                    self._cap.read()

            ok, img = self._cap.read()
            if not ok:
                self.stats["read_failures"] += 1
                self._close_cap()
                if not self.reconnect:
                    break
                self._sleep(0.2)
                continue

            if self.target_size:
                img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_LINEAR)
            self._publish(img)
            if self.max_frames is not None and self._index >= self.max_frames:
                break
        self._stop.set()

    def _publish(self, img: np.ndarray) -> None:
        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
        with self._cond:
            if self._slot_ready:  # 上一帧还没被消费 → 丢弃（降延迟的关键）
                self.stats["dropped"] += 1
            self._slot = Frame(index=self._index, image=img, time_s=now - self._t0)
            self._slot_ready = True
            self._index += 1
            self.stats["frames"] += 1
            if self._last_ts > 0.0:
                inst = 1.0 / max(now - self._last_ts, 1e-3)
                prev = self.stats["measured_fps"] or inst
                self.stats["measured_fps"] = 0.9 * prev + 0.1 * inst
            self._last_ts = now
            self._cond.notify_all()

    def _close_cap(self) -> None:
        """只关闭底层 VideoCapture（可在后台线程内安全调用）。"""
        cap, self._cap = self._cap, None
        if cap is not None:
            cap.release()

    def _sleep(self, seconds: float) -> None:
        self._stop.wait(seconds)

    # ---------------- 消费 ----------------
    def read(self, timeout: float | None = None) -> Frame | None:
        """取最新一帧；超时未拿到返回 None。"""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while not self._slot_ready:
                if self._stop.is_set() and self._thread is not None and not self._thread.is_alive():
                    return None
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(0.1 if remaining is None else min(remaining, 0.1))
            frame = self._slot
            self._slot_ready = False
            return frame

    def frames(self, idle_timeout: float | None = None) -> Iterator[Frame]:
        """持续产出最新帧；连续 idle_timeout 秒没有新帧则结束。"""
        self.start()
        idle_timeout = self.read_timeout_s if idle_timeout is None else idle_timeout
        misses = 0
        while not self._stop.is_set():
            frame = self.read(timeout=min(idle_timeout, 1.0))
            if frame is None:
                misses += 1
                if misses >= max(int(idle_timeout), 1):
                    break
                continue
            misses = 0
            yield frame
            if self.max_frames is not None and frame.index + 1 >= self.max_frames:
                break

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._close_cap()

    def describe(self) -> str:
        res = f"{self._resolution[0]}x{self._resolution[1]}" if self._resolution else "分辨率未知"
        fourcc = f" {self._fourcc}" if self._fourcc.strip("0") else ""
        kind = "USB摄像头" if str(self.source).isdigit() or str(self.source).startswith("/dev/video") else "网络流"
        return f"{kind} {self.source} {res}{fourcc} @ {self.stats['measured_fps']:.0f}fps"

    @property
    def connected(self) -> bool:
        return self._cap is not None

    def __enter__(self) -> "LiveSource":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.release()


# ----------------------------------------------------------------------
# 工厂
# ----------------------------------------------------------------------
def open_video(
    source: str | int,
    *,
    live_cfg: dict | None = None,
    width: int | None = None,
    height: int | None = None,
    fps_fallback: float = 25.0,
    max_frames: int | None = None,
    loop: bool = False,
    force_live: bool = False,
) -> VideoSource | LiveSource:
    """按 source 自动选择文件通道或实时流通道（force_live 可强制走实时流做联调）。"""
    live_cfg = live_cfg or {}
    if force_live or is_live_source(source):
        return LiveSource(
            source,
            width=width,
            height=height,
            fps=live_cfg.get("fps"),
            backend=str(live_cfg.get("backend", "auto")),
            rtsp_transport=str(live_cfg.get("rtsp_transport", "tcp")),
            low_latency=bool(live_cfg.get("low_latency", True)),
            open_timeout_s=float(live_cfg.get("open_timeout_s", 8.0)),
            read_timeout_s=float(live_cfg.get("read_timeout_s", 8.0)),
            reconnect=bool(live_cfg.get("reconnect", True)),
            max_backoff_s=float(live_cfg.get("max_backoff_s", 10.0)),
            fourcc=live_cfg.get("fourcc"),
            warmup_frames=int(live_cfg.get("warmup_frames", 2)),
            max_frames=max_frames,
        )
    return VideoSource(
        source,
        width=width,
        height=height,
        fps_fallback=fps_fallback,
        max_frames=max_frames,
        loop=loop,
    )


# ----------------------------------------------------------------------
# 输出
# ----------------------------------------------------------------------
class VideoWriter:
    """简单封装 cv2.VideoWriter，首帧到达时自动确定分辨率。"""

    def __init__(self, path: str, fps: float, size: tuple[int, int] | None = None) -> None:
        self.path = path
        self.fps = max(float(fps), 1.0)
        self.size = size
        self._writer: cv2.VideoWriter | None = None

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            h, w = frame.shape[:2]
            self.size = self.size or (w, h)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(self.path, fourcc, self.fps, self.size)
            if not self._writer.isOpened():
                raise RuntimeError(f"无法创建输出视频: {self.path}")
        self._writer.write(frame)

    def release(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
