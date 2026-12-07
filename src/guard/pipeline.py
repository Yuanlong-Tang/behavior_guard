"""主流水线：视频输入 → FFT 预处理 → YOLOv8 检测 → 多目标追踪 → 行为规则 → 输出。

数据流::

    frame ──► FFT 增强(可选) ──► YOLOv8 + ByteTrack ──► TrackMemory(时序特征)
                                                       └► RuleEngine ──► Event(jsonl/可视化/输出视频)

只依赖 ultralytics / opencv / numpy，可跑在 CPU 上（demo 用 yolov8n，几 FPS 到几十 FPS）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2

from .behavior.features import TrackMemory
from .behavior.rules import Event, IntrusionRule, RuleEngine
from .config import ensure_parent, get_path, load_config, resolve_path
from .detect.yolo import DetectorTracker
from .preprocess.fft import FFTSuite
from .video import LiveSource, VideoSource, VideoWriter, open_video
from .visualize import TextOverlay, draw_detections, draw_event_banner, draw_hud, draw_zones


class GuardPipeline:
    """安防行为识别流水线。"""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        source: str | int | None = None,
        weights: str | None = None,
        device: str | None = None,
        use_fft: bool | None = None,
        show: bool | None = None,
        save_video: bool | None = None,
        max_frames: int | None = None,
        conf: float | None = None,
        imgsz: int | None = None,
        tracker: str | None = None,
        force_live: bool = False,
    ) -> None:
        self.cfg = cfg if cfg is not None else load_config()

        # ---- 视频 ----
        vcfg = self.cfg.get("video", {})
        src: str | int = source if source is not None else vcfg.get("source", 0)
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        self.source_cfg: str | int = src
        self.max_frames = max_frames if max_frames is not None else vcfg.get("max_frames")
        self.loop = bool(vcfg.get("loop", False))
        self.width = vcfg.get("width")
        self.height = vcfg.get("height")
        self.fps_fallback = float(self.cfg.get("behavior", {}).get("fps_fallback", 25.0))
        self.live_cfg = dict(vcfg.get("live") or {})
        self.force_live = bool(force_live or self.live_cfg.get("force", False))

        # ---- 检测/追踪 ----
        dcfg = self.cfg.get("detector", {})
        tcfg = self.cfg.get("tracker", {})
        self.detector = DetectorTracker(
            weights=weights or dcfg.get("weights", "weights/yolov8n.pt"),
            device=device or dcfg.get("device", "auto"),
            imgsz=int(imgsz or dcfg.get("imgsz", 640)),
            conf=float(conf if conf is not None else dcfg.get("conf", 0.30)),
            iou=float(dcfg.get("iou", 0.50)),
            classes=list(dcfg.get("classes", [0])),
            max_det=int(dcfg.get("max_det", 60)),
            half=bool(dcfg.get("half", False)),
            agnostic_nms=bool(dcfg.get("agnostic_nms", False)),
            tracker_config=tracker or tcfg.get("config", "bytetrack.yaml"),
            persist=bool(tcfg.get("persist", True)),
        )

        # ---- FFT 预处理 ----
        fft_cfg = get_path(self.cfg, "preprocess.fft", {}) or {}
        if use_fft is False:
            fft_cfg = {**fft_cfg, "enabled": False}
        elif use_fft is True:
            fft_cfg = {**fft_cfg, "enabled": True}
        self.fft: FFTSuite | None = FFTSuite.from_config(fft_cfg)

        # ---- 行为规则 ----
        bcfg = self.cfg.get("behavior", {})
        self.memory = TrackMemory(
            history_len=int(bcfg.get("history_len", 90)),
            upright_ratio=float(get_path(self.cfg, "behavior.fall.min_upright_ratio", 1.6)),
        )
        self.engine = RuleEngine(bcfg, self.cfg.get("events", {}))

        # ---- 输出 ----
        ocfg = self.cfg.get("output", {})
        self.show = bool(ocfg.get("show", False)) if show is None else bool(show)
        self.save_video = bool(ocfg.get("save_video", True)) if save_video is None else bool(save_video)
        self.out_video = ocfg.get("video_path", "data/outputs/annotated.mp4")
        self.draw_zones_flag = bool(ocfg.get("draw_zones", True))
        self.events_path = get_path(self.cfg, "events.save_jsonl")

        self.stats: dict[str, Any] = {"frames": 0, "events": 0, "elapsed_s": 0.0, "avg_fps": 0.0}
        self.overlay = TextOverlay()

    # ------------------------------------------------------------------
    def _zones_for_draw(self, shape: tuple[int, int]) -> list[dict]:
        for rule in self.engine.rules:
            if isinstance(rule, IntrusionRule):
                return rule.scaled_zones(shape)
        return []

    def _source_hud(self) -> str:
        """实时流时在 HUD 上显示丢帧/重连，便于现场排查。"""
        src = getattr(self, "source", None)
        if isinstance(src, LiveSource):
            st = src.stats
            return (
                f"LIVE {st['measured_fps']:.0f}fps 丢{int(st['dropped'])}帧 "
                f"重连{int(st['reconnects'])}次"
            )
        return ""

    def run(self) -> dict[str, Any]:
        """跑完整条流水线，返回统计信息。"""
        events_file = ensure_parent(self.events_path) if self.events_path else None
        jsonl = events_file.open("w", encoding="utf-8") if events_file else None

        writer: VideoWriter | None = None
        fps_ema = 0.0
        t_start = time.time()
        event_counts: dict[str, int] = {}
        recent_events: list[Event] = []

        source = open_video(
            self.source_cfg,
            live_cfg=self.live_cfg,
            width=self.width,
            height=self.height,
            fps_fallback=self.fps_fallback,
            max_frames=self.max_frames,
            loop=self.loop,
            force_live=self.force_live,
        )
        self.source = source
        try:
            if self.save_video:
                writer = VideoWriter(str(ensure_parent(self.out_video)), source.fps)
            for frame in source.frames():
                t0 = time.perf_counter()
                img = frame.image
                shape = (img.shape[0], img.shape[1])

                # 1) FFT 频域增强（抑制光照不均 / 周期性噪声）
                det_img = self.fft.apply(img) if self.fft is not None else img

                # 2) 检测 + 追踪
                dets = self.detector.infer(det_img)

                # 3) 时序特征 + 行为规则
                tracks = self.memory.update(dets, frame.index, frame.time_s)
                events = self.engine.update(dets, tracks, frame.index, frame.time_s, shape)
                for ev in events:
                    event_counts[ev.kind] = event_counts.get(ev.kind, 0) + 1
                    recent_events.append(ev)
                    if jsonl is not None:
                        jsonl.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")

                # 4) 可视化（画在原图上，坐标一致；中文文字统一由 TextOverlay 渲染）
                if self.save_video or self.show:
                    active = {tid: ev.kind for ev in events for tid in ev.tids}
                    draw_detections(img, dets, self.overlay, active)
                    if self.draw_zones_flag:
                        draw_zones(img, self._zones_for_draw(shape), self.overlay)
                    dt = time.perf_counter() - t0
                    inst_fps = 1.0 / dt if dt > 0 else 0.0
                    fps_ema = inst_fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst_fps
                    fft_label = "off" if self.fft is None else ("on" if self.fft.last_active else "gated")
                    draw_hud(img, fps_ema, recent_events, fft_label, self.overlay, self._source_hud())
                    draw_event_banner(img, events, self.overlay)
                    self.overlay.flush(img)

                if writer is not None:
                    writer.write(img)
                if self.show:
                    cv2.imshow("guard", img)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break

                self.stats["frames"] += 1
        finally:
            source.release()
            if writer is not None:
                writer.release()
            if jsonl is not None:
                jsonl.close()
            if self.show:
                cv2.destroyAllWindows()

        self.stats["elapsed_s"] = round(time.time() - t_start, 3)
        self.stats["avg_fps"] = round(self.stats["frames"] / max(self.stats["elapsed_s"], 1e-6), 2)
        self.stats["events"] = sum(event_counts.values())
        self.stats["event_counts"] = event_counts
        self.stats["device"] = self.detector.device
        self.stats["fft"] = self.fft is not None
        self.stats["source"] = str(self.source_cfg)
        self.stats["source_kind"] = "live" if isinstance(source, LiveSource) else "file"
        if isinstance(source, LiveSource):
            self.stats["source_stats"] = {k: int(v) for k, v in source.stats.items()}
        self.stats["output_video"] = str(resolve_path(self.out_video)) if self.save_video else None
        self.stats["events_jsonl"] = str(events_file) if events_file else None
        return self.stats
