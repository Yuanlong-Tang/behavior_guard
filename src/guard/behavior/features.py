"""轨迹特征：给行为规则提供“干净”的时序量。

每条轨迹维护一个定长历史队列，派生出速度、姿态比、路径长度等特征，
规则只看这些特征，便于单测和调参。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from ..detect.yolo import Detection


@dataclass
class TrackPoint:
    frame: int
    time_s: float
    cx: float
    cy: float
    w: float
    h: float

    @property
    def aspect(self) -> float:
        """高/宽 —— 站立约 2~3，躺倒 < 1.2。"""
        return self.h / self.w if self.w > 1e-6 else 0.0

    @property
    def scale(self) -> float:
        """尺度基准（框高），用于把像素速度归一化成与远近无关的量。"""
        return max(self.h, 1e-6)


@dataclass
class TrackState:
    tid: int
    points: deque[TrackPoint] = field(default_factory=deque)
    first_frame: int = 0
    last_frame: int = 0
    was_upright: bool = False      # 是否出现过“站立”姿态（摔倒规则的前提）
    still_frames: int = 0          # 连续低运动帧数（用于确认摔倒后不动）

    # ---------------- 基础访问 ----------------
    @property
    def last(self) -> TrackPoint:
        return self.points[-1]

    def __len__(self) -> int:
        return len(self.points)

    def duration_s(self) -> float:
        if len(self.points) < 2:
            return 0.0
        return self.points[-1].time_s - self.points[0].time_s

    # ---------------- 派生特征 ----------------
    def speed(self) -> float:
        """最近一帧的中心位移速度（像素/帧）。"""
        if len(self.points) < 2:
            return 0.0
        a, b = self.points[-2], self.points[-1]
        dt = max(b.time_s - a.time_s, 1e-3)
        dist = ((b.cx - a.cx) ** 2 + (b.cy - a.cy) ** 2) ** 0.5
        return dist / dt

    def norm_speed(self) -> float:
        """用身高归一化的速度（身高/秒），跨尺度可比。"""
        return self.speed() / self.last.scale

    def aspect(self) -> float:
        return self.last.aspect

    def path_length(self) -> float:
        total = 0.0
        for a, b in zip(self.points, list(self.points)[1:]):
            total += ((b.cx - a.cx) ** 2 + (b.cy - a.cy) ** 2) ** 0.5
        return total

    def net_displacement(self) -> float:
        if len(self.points) < 2:
            return 0.0
        a, b = self.points[0], self.points[-1]
        return ((b.cx - a.cx) ** 2 + (b.cy - a.cy) ** 2) ** 0.5

    def wander_ratio(self) -> float:
        """路径长度 / 净位移 —— 越大越像来回徘徊。"""
        net = self.net_displacement()
        return self.path_length() / net if net > 1e-6 else float("inf") if len(self.points) > 4 else 1.0

    def window_speed(self, window_s: float) -> float:
        """窗口内的平均归一化速度。"""
        if len(self.points) < 2:
            return 0.0
        t_end = self.points[-1].time_s
        pts = [p for p in self.points if p.time_s >= t_end - window_s]
        if len(pts) < 2:
            return 0.0
        dist = sum(
            ((b.cx - a.cx) ** 2 + (b.cy - a.cy) ** 2) ** 0.5 for a, b in zip(pts, pts[1:])
        )
        dt = max(pts[-1].time_s - pts[0].time_s, 1e-3)
        return (dist / dt) / max(pts[-1].scale, 1e-6)


class TrackMemory:
    """所有轨迹的容器：负责更新、淘汰、查询。"""

    def __init__(
        self, history_len: int = 90, max_age_frames: int = 45, upright_ratio: float = 1.6
    ) -> None:
        self.history_len = history_len
        self.max_age_frames = max_age_frames
        self.upright_ratio = float(upright_ratio)
        self.tracks: dict[int, TrackState] = {}

    def update(self, dets: list[Detection], frame_idx: int, time_s: float) -> dict[int, TrackState]:
        for det in dets:
            state = self.tracks.get(det.tid)
            if state is None:
                state = TrackState(tid=det.tid, first_frame=frame_idx)
                self.tracks[det.tid] = state
            state.points.append(
                TrackPoint(
                    frame=frame_idx,
                    time_s=time_s,
                    cx=det.cx,
                    cy=det.cy,
                    w=det.w,
                    h=det.h,
                )
            )
            while len(state.points) > self.history_len:
                state.points.popleft()
            state.last_frame = frame_idx
            if state.last.aspect >= self.upright_ratio:
                state.was_upright = True
            if state.speed() < state.last.scale * 0.02:
                state.still_frames += 1
            else:
                state.still_frames = 0

        self._prune(frame_idx)
        return self.tracks

    def _prune(self, frame_idx: int) -> None:
        stale = [tid for tid, s in self.tracks.items() if frame_idx - s.last_frame > self.max_age_frames]
        for tid in stale:
            self.tracks.pop(tid, None)

    def active(self, frame_idx: int, tol: int = 0) -> list[TrackState]:
        return [s for s in self.tracks.values() if frame_idx - s.last_frame <= tol]
