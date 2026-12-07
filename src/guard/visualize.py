"""可视化：框、ID、区域多边形、HUD 与事件横幅。

中文渲染说明：cv2.putText 只支持 Hershey 矢量字体，画中文会变成 "???"，
所以这里做了一个 :class:`TextOverlay`——先用 cv2 画几何图形，再把这一帧
所有文字通过 Pillow + 系统 CJK 字体（Noto Sans CJK 等）一次性绘制（每帧
只做一次 BGR↔RGB 转换，开销可接受）。系统若没有中文字体，会自动退化为
cv2.putText + ASCII 文本。
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from .behavior.rules import Event
from .detect.yolo import Detection

KIND_COLORS = {
    "fall": (0, 0, 255),        # 红
    "fight": (0, 90, 255),      # 橙
    "loiter": (0, 215, 255),    # 黄
    "intrusion": (255, 0, 200), # 紫
}
KIND_NAMES_EN = {"fall": "FALL", "fight": "FIGHT", "loiter": "LOITER", "intrusion": "INTRUSION"}
BOX_COLOR = (0, 255, 0)
ZONE_COLOR = (255, 128, 0)

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

_CJK = re.compile(r"[\u3000-\u9fff\uff00-\uffef]+")


class TextOverlay:
    """收集一帧内所有文字，最后统一绘制（支持中文）。"""

    def __init__(self, font_path: str | Path | None = None) -> None:
        self.items: list[tuple[str, tuple[int, int], int, tuple[int, int, int], int]] = []
        self.font_path = str(font_path) if font_path else self._detect_font()
        self._font_cache: dict[int, object] = {}
        self.cjk = bool(self.font_path) and "dejavu" not in str(self.font_path).lower()

    @staticmethod
    def _detect_font() -> str | None:
        for p in FONT_CANDIDATES:
            if Path(p).exists():
                return p
        return None

    def add(
        self,
        text: str,
        org: tuple[int, int],
        size: int = 16,
        color: tuple[int, int, int] = (0, 255, 255),
        stroke: int = 2,
    ) -> None:
        if text:
            self.items.append((text, (int(org[0]), int(org[1])), int(size), color, int(stroke)))

    def _font(self, size: int):
        from PIL import ImageFont

        if size not in self._font_cache:
            self._font_cache[size] = ImageFont.truetype(self.font_path, size)
        return self._font_cache[size]

    def flush(self, frame: np.ndarray) -> np.ndarray:
        if not self.items:
            return frame
        if self.font_path:
            try:
                self._flush_pil(frame)
                self.items.clear()
                return frame
            except Exception:
                self.font_path = ""  # 退化到 cv2
        self._flush_cv2(frame)
        self.items.clear()
        return frame

    def _flush_pil(self, frame: np.ndarray) -> None:
        from PIL import Image, ImageDraw

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for text, (x, y), size, color, stroke in self.items:
            draw.text(
                (x, y),
                text,
                font=self._font(size),
                fill=(color[2], color[1], color[0]),
                stroke_width=max(stroke - 1, 0),
                stroke_fill=(0, 0, 0),
            )
        frame[:] = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

    def _flush_cv2(self, frame: np.ndarray) -> None:
        for text, (x, y), size, color, stroke in self.items:
            clean = text if self.cjk else _CJK.sub("", text)
            clean = clean.strip()
            if not clean:
                continue
            scale = size / 30.0
            cv2.putText(
                frame, clean, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), stroke + 1, cv2.LINE_AA
            )
            cv2.putText(frame, clean, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, scale, color, stroke, cv2.LINE_AA)

    def clear(self) -> None:
        self.items.clear()


def draw_detections(
    frame: np.ndarray,
    dets: list[Detection],
    overlay: TextOverlay,
    active: dict[int, str] | None = None,
) -> None:
    """画人员框；active 里记有 tid → 异常类型，用于高亮。"""
    active = active or {}
    for det in dets:
        kind = active.get(det.tid)
        color = KIND_COLORS.get(kind, BOX_COLOR)
        thickness = 3 if kind else 2
        p1 = (int(det.x1), int(det.y1))
        p2 = (int(det.x2), int(det.y2))
        cv2.rectangle(frame, p1, p2, color, thickness)
        tag = f"ID {det.tid}" + (f" {KIND_NAMES_EN.get(kind, kind)}" if kind else "")
        overlay.add(f"{tag} {det.score:.2f}", (p1[0], max(p1[1] - 22, 2)), size=15, color=color)


def draw_zones(frame: np.ndarray, zones: list[dict], overlay: TextOverlay) -> None:
    for z in zones:
        poly = np.asarray(z["polygon"], dtype=np.int32)
        tinted = frame.copy()
        cv2.fillPoly(tinted, [poly], ZONE_COLOR)
        cv2.addWeighted(tinted, 0.15, frame, 0.85, 0, frame)
        cv2.polylines(frame, [poly], True, ZONE_COLOR, 2)
        overlay.add(
            str(z.get("name", "zone")),
            (int(poly[:, 0].min()) + 6, int(poly[:, 1].min()) + 4),
            size=16,
            color=ZONE_COLOR,
        )


def draw_hud(
    frame: np.ndarray,
    fps: float,
    events: list[Event],
    fft_label: str,
    overlay: TextOverlay,
    source_label: str = "",
) -> None:
    h = frame.shape[0]
    lines = [f"FPS {fps:5.1f}", f"FFT {fft_label}"]
    if source_label:
        lines.append(source_label)
    lines += [f"[{e.kind_cn}] {e.message}" for e in events[-4:]]
    for i, text in enumerate(lines):
        y = 8 + i * 26
        if y > h - 30:
            break
        color = (0, 255, 255) if i < 3 else (80, 80, 255)
        overlay.add(text, (10, y), size=18, color=color)


def draw_event_banner(frame: np.ndarray, events: list[Event], overlay: TextOverlay) -> None:
    if not events:
        return
    e = events[-1]
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 40), (w, h), (0, 0, 0), -1)
    overlay.add(
        f"ALERT: {e.kind_cn}   {e.message}",
        (10, h - 34),
        size=19,
        color=KIND_COLORS.get(e.kind, (0, 0, 255)),
        stroke=3,
    )
