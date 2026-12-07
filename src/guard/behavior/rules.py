"""行为/异常规则引擎。

四条规则都是「时序状态机 + 逻辑判断」：
每条规则自己维护计数器与冷却时间，只依赖 :class:`~guard.behavior.features.TrackState`
给出的时序特征，因此可单独单测、也可以平滑替换成时序模型（LSTM/ST-GCN）——
只要输出同样的 :class:`Event`。

- :class:`FallRule`      摔倒：由「直立 → 卧倒 + 之后不动」判定
- :class:`FightRule`     打架：两人贴近 + 双方剧烈运动持续 N 帧
- :class:`LoiterRule`    徘徊：窗口内路径长度远超净位移（来回游荡）
- :class:`IntrusionRule` 闯入：落脚点落入禁入多边形
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..detect.yolo import Detection
from .features import TrackState

KIND_FALL = "fall"
KIND_FIGHT = "fight"
KIND_LOITER = "loiter"
KIND_INTRUSION = "intrusion"

KIND_NAMES_CN = {
    KIND_FALL: "摔倒",
    KIND_FIGHT: "打架",
    KIND_LOITER: "徘徊",
    KIND_INTRUSION: "闯入",
}


@dataclass
class Event:
    """一次异常事件。"""

    frame: int
    time_s: float
    kind: str
    tids: list[int]
    message: str
    score: float = 1.0

    @property
    def kind_cn(self) -> str:
        return KIND_NAMES_CN.get(self.kind, self.kind)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "time_s": round(self.time_s, 3),
            "kind": self.kind,
            "kind_cn": self.kind_cn,
            "tids": list(self.tids),
            "message": self.message,
            "score": round(float(self.score), 3),
        }


class BaseRule:
    """规则基类：统一处理确认计数与冷却时间。"""

    kind: str = "base"

    def __init__(self, cfg: dict[str, Any] | None = None, cooldown_sec: float = 2.0) -> None:
        self.cfg = cfg or {}
        self.enabled = bool(self.cfg.get("enabled", True))
        self.cooldown_sec = float(cooldown_sec)
        self._counters: dict[Any, int] = {}
        self._last_fire: dict[Any, float] = {}

    # ---- 冷却/计数工具 ----
    def _bump(self, key: Any) -> int:
        self._counters[key] = self._counters.get(key, 0) + 1
        return self._counters[key]

    def _reset(self, key: Any) -> None:
        self._counters.pop(key, None)

    def _cooled(self, key: Any, time_s: float) -> bool:
        last = self._last_fire.get(key)
        return last is None or (time_s - last) >= self.cooldown_sec

    def _fire(self, key: Any, time_s: float) -> None:
        self._last_fire[key] = time_s
        self._counters.pop(key, None)

    def update(
        self,
        dets: list[Detection],
        tracks: dict[int, TrackState],
        frame_idx: int,
        time_s: float,
        shape: tuple[int, int],
    ) -> list[Event]:  # pragma: no cover - 由子类实现
        raise NotImplementedError


class FallRule(BaseRule):
    """摔倒：先确认此人曾直立，随后 h/w 持续变小且动作停住。"""

    kind = KIND_FALL

    def __init__(self, cfg: dict[str, Any] | None = None, cooldown_sec: float = 2.0) -> None:
        super().__init__(cfg, cooldown_sec)
        self.ratio_thresh = float(self.cfg.get("ratio_thresh", 1.15))
        self.min_upright = float(self.cfg.get("min_upright_ratio", 1.6))
        self.confirm_frames = int(self.cfg.get("confirm_frames", 6))
        self.min_box_height = float(self.cfg.get("min_box_height", 40))

    def update(self, dets, tracks, frame_idx, time_s, shape):
        events: list[Event] = []
        for det in dets:
            state = tracks.get(det.tid)
            if state is None or len(state) < 5:
                continue
            if det.h < self.min_box_height:
                continue
            lying = state.aspect() < self.ratio_thresh
            upright_before = state.was_upright
            if not (lying and upright_before):
                self._reset(det.tid)
                continue
            n = self._bump(det.tid)
            if n >= self.confirm_frames and self._cooled(det.tid, time_s):
                self._fire(det.tid, time_s)
                events.append(
                    Event(
                        frame=frame_idx,
                        time_s=time_s,
                        kind=self.kind,
                        tids=[det.tid],
                        message=f"检测到人员摔倒 (ID {det.tid}, 高宽比 {state.aspect():.2f})",
                        score=min(1.0, 1.0 - state.aspect() / max(self.ratio_thresh, 1e-3) + 0.5),
                    )
                )
        return events


class FightRule(BaseRule):
    """打架：两人距离过近且双方都在剧烈运动，持续若干帧。"""

    kind = KIND_FIGHT

    def __init__(self, cfg: dict[str, Any] | None = None, cooldown_sec: float = 2.0) -> None:
        super().__init__(cfg, cooldown_sec)
        self.n_frames = int(self.cfg.get("n_frames", 8))
        self.dist_ratio = float(self.cfg.get("dist_ratio", 1.25))
        self.speed_ratio = float(self.cfg.get("speed_ratio", 0.55))

    def update(self, dets, tracks, frame_idx, time_s, shape):
        events: list[Event] = []
        alive = [d for d in dets if d.tid in tracks]
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                a, b = alive[i], alive[j]
                sa, sb = tracks[a.tid], tracks[b.tid]
                if len(sa) < 4 or len(sb) < 4:
                    continue
                avg_h = (a.h + b.h) / 2.0
                dist = ((a.cx - b.cx) ** 2 + (a.cy - b.cy) ** 2) ** 0.5
                close = dist < self.dist_ratio * avg_h
                violent = sa.norm_speed() > self.speed_ratio and sb.norm_speed() > self.speed_ratio
                key = (min(a.tid, b.tid), max(a.tid, b.tid))
                if close and violent:
                    n = self._bump(key)
                    if n >= self.n_frames and self._cooled(key, time_s):
                        self._fire(key, time_s)
                        events.append(
                            Event(
                                frame=frame_idx,
                                time_s=time_s,
                                kind=self.kind,
                                tids=list(key),
                                message=(
                                    f"疑似肢体冲突 (ID {key[0]} ↔ {key[1]}, "
                                    f"间距 {dist / max(avg_h, 1e-3):.2f}×身高)"
                                ),
                                score=min(1.0, n / self.n_frames),
                            )
                        )
                else:
                    self._reset(key)
        return events


class LoiterRule(BaseRule):
    """徘徊：窗口内停留同一区域、路径远长于净位移。"""

    kind = KIND_LOITER

    def __init__(self, cfg: dict[str, Any] | None = None, cooldown_sec: float = 2.0) -> None:
        super().__init__(cfg, cooldown_sec)
        self.window_sec = float(self.cfg.get("window_sec", 8.0))
        self.max_displacement = float(self.cfg.get("max_displacement", 0.8))
        self.min_path_ratio = float(self.cfg.get("min_path_ratio", 2.5))
        self.min_frames = int(self.cfg.get("min_frames", 24))

    def update(self, dets, tracks, frame_idx, time_s, shape):
        events: list[Event] = []
        for det in dets:
            state = tracks.get(det.tid)
            if state is None or len(state) < self.min_frames:
                continue
            t_end = state.points[-1].time_s
            pts = [p for p in state.points if p.time_s >= t_end - self.window_sec]
            if len(pts) < self.min_frames // 2:
                continue
            path = sum(
                ((b.cx - a.cx) ** 2 + (b.cy - a.cy) ** 2) ** 0.5 for a, b in zip(pts, pts[1:])
            )
            net = ((pts[-1].cx - pts[0].cx) ** 2 + (pts[-1].cy - pts[0].cy) ** 2) ** 0.5
            scale = max(pts[-1].h, 1e-6)
            ratio = path / max(net, 0.2 * scale)
            if net < self.max_displacement * scale and ratio > self.min_path_ratio:
                n = self._bump(det.tid)
                if n >= self.min_frames and self._cooled(det.tid, time_s):
                    self._fire(det.tid, time_s)
                    events.append(
                        Event(
                            frame=frame_idx,
                            time_s=time_s,
                            kind=self.kind,
                            tids=[det.tid],
                            message=(
                                f"检测到人员徘徊 (ID {det.tid}, "
                                f"净位移 {net / scale:.2f}×身高, 路径比 {ratio:.1f})"
                            ),
                            score=min(1.0, ratio / (self.min_path_ratio * 2)),
                        )
                    )
        return events


class IntrusionRule(BaseRule):
    """闯入：落脚点落入配置的禁入多边形。"""

    kind = KIND_INTRUSION

    def __init__(self, cfg: dict[str, Any] | None = None, cooldown_sec: float = 2.0) -> None:
        super().__init__(cfg, cooldown_sec)
        self.confirm_frames = int(self.cfg.get("confirm_frames", 3))
        self.zones: list[dict[str, Any]] = []
        for z in self.cfg.get("zones") or []:
            poly = np.array(z["polygon"], dtype=np.float32)
            self.zones.append({"name": z.get("name", "zone"), "polygon": poly})
        if not self.zones:
            self.zones.append(
                {"name": "默认区域", "polygon": np.array([[0.0, 0.66], [1.0, 0.66], [1.0, 1.0], [0.0, 1.0]], np.float32)}
            )

    def scaled_zones(self, shape: tuple[int, int]) -> list[dict[str, Any]]:
        h, w = shape
        out = []
        for z in self.zones:
            poly = z["polygon"].copy()
            poly[:, 0] *= w
            poly[:, 1] *= h
            out.append({"name": z["name"], "polygon": poly.astype(np.int32)})
        return out

    def update(self, dets, tracks, frame_idx, time_s, shape):
        events: list[Event] = []
        zones = self.scaled_zones(shape)
        for det in dets:
            fx, fy = det.foot
            for z in zones:
                inside = _point_in_polygon(fx, fy, z["polygon"])
                key = (det.tid, z["name"])
                if not inside:
                    self._reset(key)
                    continue
                n = self._bump(key)
                if n >= self.confirm_frames and self._cooled(key, time_s):
                    self._fire(key, time_s)
                    events.append(
                        Event(
                            frame=frame_idx,
                            time_s=time_s,
                            kind=self.kind,
                            tids=[det.tid],
                            message=f"有人闯入「{z['name']}」(ID {det.tid})",
                            score=min(1.0, n / self.confirm_frames),
                        )
                    )
        return events


def _point_in_polygon(x: float, y: float, poly: np.ndarray) -> bool:
    """射线法判断点是否在多边形内（不依赖 cv2）。"""
    if len(poly) < 3:
        return False
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


class RuleEngine:
    """把所有规则组装起来，统一去抖与事件输出。"""

    def __init__(self, behavior_cfg: dict[str, Any], events_cfg: dict[str, Any] | None = None) -> None:
        events_cfg = events_cfg or {}
        cooldown = float(events_cfg.get("cooldown_sec", 2.0))
        self.rules: list[BaseRule] = [
            FallRule(behavior_cfg.get("fall"), cooldown),
            FightRule(behavior_cfg.get("fight"), cooldown),
            LoiterRule(behavior_cfg.get("loiter"), cooldown),
            IntrusionRule(behavior_cfg.get("intrusion"), cooldown),
        ]
        self.rules = [r for r in self.rules if r.enabled]

    def update(
        self,
        dets: list[Detection],
        tracks: dict[int, TrackState],
        frame_idx: int,
        time_s: float,
        shape: tuple[int, int],
    ) -> list[Event]:
        events: list[Event] = []
        for rule in self.rules:
            try:
                events.extend(rule.update(dets, tracks, frame_idx, time_s, shape))
            except Exception as exc:  # 单条规则出错不影响整条流水线
                print(f"[warn] 规则 {rule.kind} 异常: {exc}")
        return events
