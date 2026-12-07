"""YOLOv8 人员检测 + 多目标追踪（ByteTrack / BoT-SORT）。

把「检测」与「追踪」封装成一层 ``DetectorTracker``：
- 检测：ultralytics YOLOv8（权重可换 yolov8n/s/m，或自己训练的 best.pt）
- 追踪：ultralytics 内置 tracker（``bytetrack.yaml`` / ``botsort.yaml``），
  通过 ``model.track(..., persist=True)`` 在同一进程内保持轨迹状态，
  输出带稳定 ``track_id`` 的人员框。

如果想换 DeepSORT，可保留 :class:`Detection` 这一层接口，
在 :class:`DetectorTracker` 里把 ``model.track`` 的 ``tracker`` 参数换成
自定义 tracker yaml，或在此处接入外部 DeepSORT 实现。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import resolve_path


@dataclass
class Detection:
    """一个人员检测框（带轨迹 ID）。"""

    tid: int
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    label: str = "person"

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(self.w, 0.0) * max(self.h, 0.0)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def foot(self) -> tuple[float, float]:
        """落脚点（框底中点），判断是否进入禁入区更合理。"""
        return self.cx, self.y2

    @property
    def center(self) -> tuple[float, float]:
        return self.cx, self.cy

    def as_xyxy(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=np.float32)

    def iou(self, other: "Detection") -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        union = self.area + other.area - inter
        return float(inter / union) if union > 0 else 0.0


@dataclass
class DetectorTracker:
    """YOLOv8 + 内置 tracker 的组合封装。"""

    weights: str = "weights/yolov8n.pt"
    device: str = "auto"
    imgsz: int = 640
    conf: float = 0.30
    iou: float = 0.50
    classes: list[int] = field(default_factory=lambda: [0])
    max_det: int = 60
    half: bool = False
    agnostic_nms: bool = False
    tracker_config: str = "bytetrack.yaml"
    persist: bool = True

    model: object = field(default=None, init=False)
    names: dict = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        from ultralytics import YOLO  # 延迟导入：避免只做纯逻辑测试时也拖入 torch

        weights = resolve_path(self.weights)
        if not Path(weights).exists():
            raise FileNotFoundError(f"找不到权重文件: {weights}")

        self.model = YOLO(str(weights))
        # device=auto 时 ultralytics 自己选 cuda/cpu
        self.device = self.device if self.device != "auto" else ("cuda:0" if self._cuda_ok() else "cpu")
        self.names = getattr(self.model, "names", {}) or {}

    @staticmethod
    def _cuda_ok() -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:  # pragma: no cover - 无 GPU 时正常走这里
            return False

    def infer(self, frame: np.ndarray) -> list[Detection]:
        """单帧推理 + 追踪，返回带 track_id 的人员列表。"""
        kwargs = dict(
            source=frame,
            persist=self.persist,
            tracker=self.tracker_config,
            device=self.device,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            classes=self.classes,
            max_det=self.max_det,
            agnostic_nms=self.agnostic_nms,
            verbose=False,
        )
        # FP16 只在 CUDA 上有效；新版 ultralytics 用 quantize 取代了 half，
        # 老版本仍只认 half —— 先按新参数试，失败再退回旧参数
        if self.half and str(self.device).startswith("cuda"):
            try:
                return self._parse(self.model.track(**kwargs, quantize=16))
            except TypeError:
                return self._parse(self.model.track(**kwargs, half=True))
        return self._parse(self.model.track(**kwargs))

    def detect_only(self, frame: np.ndarray) -> list[Detection]:
        """只检测不追踪（用于对比实验 / 单帧图像）。"""
        results = self.model.predict(
            source=frame,
            device=self.device,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            classes=self.classes,
            max_det=self.max_det,
            verbose=False,
        )
        return self._parse(results, with_tid=False)

    def _parse(self, results: list, with_tid: bool = True) -> list[Detection]:
        dets: list[Detection] = []
        if not results:
            return dets
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return dets

        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if (with_tid and boxes.id is not None) else None

        for i in range(len(xyxy)):
            tid = int(ids[i]) if ids is not None else -1
            if with_tid and tid < 0:
                continue  # 追踪器尚未确认的框先丢掉，避免规则抖动
            x1, y1, x2, y2 = xyxy[i].tolist()
            dets.append(
                Detection(
                    tid=tid,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=float(scores[i]),
                    label=str(self.names.get(int(clss[i]), "person")),
                )
            )
        return dets
