"""FFT 频域预处理：为复杂光照 / 噪声环境下的人员检测做画面增强。

两种增强的共同点是：都在频率域用 FFT 构造传递函数再逆变换回空域。

1. :class:`RetinexFilter` —— FFT 低通估计照度场 + Retinex 重建（默认）
   照度属于低频缓变量，直接在 log 频谱上做高斯低通即可估出照度 L，
   反射率 R = log I − log L 与光照强弱无关，再做百分位拉伸 + gamma，
   把逆光 / 局部过曝 / 夜间低照度的画面拉回可检测的对比度范围。

2. :class:`HomomorphicFilter` —— 同态滤波（可选对比方案）
   在频域压低频、放高频，改善光照不均但不改变整体亮度，适合“光照方向
   不均但总体够亮”的场景。

3. :class:`PeriodicNoiseFilter` —— 陷波滤波
   摄像头工频闪烁、行条纹、电网干扰等周期性噪声在频谱上表现为成对的
   离轴亮点。自动定位这些峰并置零，即可在几乎不影响主体的前提下消除条纹。

4. :class:`IlluminationGate` —— 自适应门控
   只在照明确实糟糕（过暗 / 过曝）的帧上做增强，正常帧透传，保证不损伤
   本来就好检测的画面。

用法::

    suite = FFTSuite.from_config(cfg["preprocess"]["fft"])
    enhanced = suite.apply(frame_bgr)
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def _radial_grid(h: int, w: int) -> np.ndarray:
    """以频谱中心为原点的归一化半径网格（fftshift 之后坐标系）。"""
    u = np.fft.fftfreq(h)[:, None]          # 行 → 垂直频率
    v = np.fft.fftfreq(w)[None, :]          # 列 → 水平频率
    d = np.sqrt(u * u + v * v)
    # fftfreq 的 0 频在角上，转成 fftshift 的居中排列
    return np.fft.fftshift(d)


class HomomorphicFilter:
    """对数域高斯高通 + 低频增益的同态滤波（纯 numpy FFT）。"""

    def __init__(
        self,
        cutoff: float = 0.10,
        gamma_low: float = 0.85,
        gamma_high: float = 1.25,
        blend: float = 0.60,
    ) -> None:
        self.cutoff = float(cutoff)
        self.gamma_low = float(gamma_low)
        self.gamma_high = float(gamma_high)
        self.blend = float(np.clip(blend, 0.0, 1.0))
        self._cache: tuple[tuple[int, int], np.ndarray] | None = None

    def transfer(self, h: int, w: int) -> np.ndarray:
        """高斯型传递函数 H = (γH-γL)(1-exp(-D²/2D0²)) + γL。"""
        if self._cache is not None and self._cache[0] == (h, w):
            return self._cache[1]
        d = _radial_grid(h, w)
        d0 = max(self.cutoff, 1e-4)
        hf = (self.gamma_high - self.gamma_low) * (1.0 - np.exp(-(d * d) / (2.0 * d0 * d0))) + self.gamma_low
        hf = hf.astype(np.float32)
        self._cache = ((h, w), hf)
        return hf

    def apply(self, bgr: np.ndarray) -> np.ndarray:
        """对 BGR 图像做同态滤波；只改亮度，色度按比例保留。"""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) + 1.0
        log_img = np.log(gray)
        spec = np.fft.fft2(log_img)
        spec = np.fft.fftshift(spec) * self.transfer(*gray.shape)
        restored = np.exp(np.real(np.fft.ifft2(np.fft.ifftshift(spec))))

        # 用增益图（均值归一到 1）作用到彩色图，避免偏色
        gain = restored / gray
        gain /= max(float(gain.mean()), 1e-6)
        out = bgr.astype(np.float32) * gain[..., None]
        if self.blend < 1.0:
            out = self.blend * out + (1.0 - self.blend) * bgr.astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)


class RetinexFilter:
    """基于 FFT 低通估计照度场的 Retinex 光照均衡（默认增强方式）。

    思路（Retinex 理论）：图像 I = 照度 L × 反射率 R。
    照度是缓变的低频分量，可在频域用高斯低通从 log 频谱里直接滤出来：

        L = exp( IFFT( FFT(log I) · H_low ) )      # 照度场
        R = I / L                                   # 光照无关的反射率

    再把 R 的均值拉到一个目标亮度（默认 115）并做 gamma，就同时解决了
    「整体太暗」和「一半亮一半暗（逆光/单侧光源）」两类问题：暗部被抬起、
    亮部被压回，人体轮廓在两种区域里都保持可检测的对比度。

    与同态滤波（:class:`HomomorphicFilter`）相比：同态只重新分配频域增益、
    不改变整体亮度，对“整体太暗”帮助有限；Retinex 会按反射率重建成像，
    暗区能真正救回来。
    """

    def __init__(
        self,
        cutoff: float = 0.06,     # 照度估计的低通截止频率（越小 → 照度场越平滑）
        target_mean: float = 115.0,  # 均衡后的目标平均亮度
        gamma: float = 0.85,      # <1 提亮中间调
        blend: float = 0.85,      # 与原图融合比例
        max_gain: float = 4.0,    # 增益上限，避免噪声被放大成雪花
    ) -> None:
        self.cutoff = float(cutoff)
        self.target_mean = float(target_mean)
        self.gamma = float(gamma)
        self.blend = float(np.clip(blend, 0.0, 1.0))
        self.max_gain = float(max_gain)
        self._cache: tuple[tuple[int, int], np.ndarray] | None = None

    def lowpass(self, h: int, w: int) -> np.ndarray:
        """高斯低通传递函数（fftshift 居中坐标系）。"""
        if self._cache is not None and self._cache[0] == (h, w):
            return self._cache[1]
        d = _radial_grid(h, w)
        d0 = max(self.cutoff, 1e-4)
        lp = np.exp(-(d * d) / (2.0 * d0 * d0)).astype(np.float32)
        self._cache = ((h, w), lp)
        return lp

    def illumination(self, gray: np.ndarray) -> np.ndarray:
        """用 FFT 低通从对数域估计照度场 L（与 gray 同尺寸）。"""
        log_i = np.log(gray)
        spec = np.fft.fftshift(np.fft.fft2(log_i)) * self.lowpass(*gray.shape)
        log_l = np.real(np.fft.ifft2(np.fft.ifftshift(spec)))
        return np.exp(np.clip(log_l, 0.0, 8.0))

    def apply(self, bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) + 1.0
        illum = self.illumination(gray)

        # 反射率 = 原图 / 照度：把光照不均抹平，同时保留纹理与轮廓
        reflectance = gray / np.maximum(illum, 1.0)
        reflectance *= self.target_mean / max(float(reflectance.mean()), 1e-6)
        target = 255.0 * np.power(np.clip(reflectance / 255.0, 0.0, 1.0), self.gamma)

        gain = np.clip(target / gray, 1.0 / self.max_gain, self.max_gain)
        out = bgr.astype(np.float32) * gain[..., None]
        if self.blend < 1.0:
            out = self.blend * out + (1.0 - self.blend) * bgr.astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)


class PeriodicNoiseFilter:
    """自动定位并抑制频谱中的周期噪声亮点（成对陷波）。"""

    def __init__(self, peaks: int = 6, radius: int = 6, dc_guard: int = 12) -> None:
        self.peaks = int(peaks)
        self.radius = int(radius)
        self.dc_guard = int(dc_guard)
        self.noise_energy = 0.0  # 最近一帧被抑制的能量占比，便于调参观察

    def apply(self, bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        spec = np.fft.fftshift(np.fft.fft2(gray))
        mag = np.log1p(np.abs(spec))

        h, w = gray.shape
        cy, cx = h // 2, w // 2
        work = mag.copy()
        work[cy - self.dc_guard : cy + self.dc_guard, cx - self.dc_guard : cx + self.dc_guard] = 0.0

        mask = np.ones((h, w), np.float32)
        total = float(mag.sum()) or 1.0
        suppressed = 0.0
        yy, xx = np.ogrid[:h, :w]
        for _ in range(self.peaks):
            idx = int(np.argmax(work))
            py, px = divmod(idx, w)
            value = work[py, px]
            # 阈值：只处理明显强于邻域的孤立峰
            if value < mag.mean() * 3.0:
                break
            suppressed += float(value)
            disk = (yy - py) ** 2 + (xx - px) ** 2 <= self.radius**2
            mask[disk] = 0.0
            # 对称峰一起消掉，保证输出仍为实数图像
            sy, sx = 2 * cy - py, 2 * cx - px
            disk2 = (yy - sy) ** 2 + (xx - sx) ** 2 <= self.radius**2
            mask[disk2] = 0.0
            work[disk | disk2] = 0.0

        self.noise_energy = suppressed / total
        if self.noise_energy <= 0.0:
            return bgr
        filtered = np.real(np.fft.ifft2(np.fft.ifftshift(spec * mask)))
        gray_out = np.clip(filtered, 0, 255)
        gain = (gray_out + 1.0) / (gray + 1.0)
        out = bgr.astype(np.float32) * gain[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)


class IlluminationGate:
    """判断当前帧是否值得做增强（暗场景 / 过曝场景 / 干扰条纹）。

    增强并非越勤越好：正常曝光的画面做同态滤波会削掉一点对比度，反而让
    小目标置信度下降。所以默认只在“照明确实糟糕”的帧上动手，其余帧直接
    透传——同一段视频里明暗交替时也能逐帧自适应。
    """

    def __init__(self, dark_frac: float = 0.18, bright_frac: float = 0.25, dark_level: float = 60.0,
                 bright_level: float = 235.0) -> None:
        self.dark_frac = float(dark_frac)
        self.bright_frac = float(bright_frac)
        self.dark_level = float(dark_level)
        self.bright_level = float(bright_level)
        self.last_stats: dict[str, float] = {}

    def need(self, bgr: np.ndarray) -> bool:
        small = bgr[::4, ::4]  # 降采样足够判断亮度分布，省 CPU
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        dark = float((gray < self.dark_level).mean())
        bright = float((gray > self.bright_level).mean())
        self.last_stats = {"dark_frac": dark, "bright_frac": bright, "mean": float(gray.mean())}
        return dark > self.dark_frac or bright > self.bright_frac


@dataclass
class FFTSuite:
    """把「照度增强（Retinex / 同态）」与「陷波去噪」串起来的入口。"""

    enhancer: RetinexFilter | HomomorphicFilter | None = None
    notch: PeriodicNoiseFilter | None = None
    gate: IlluminationGate | None = None
    method: str = "retinex"
    last_active: bool = False   # 最近一帧是否真的做了增强（HUD 用）

    @classmethod
    def from_config(cls, cfg: dict) -> "FFTSuite | None":
        """从 ``preprocess.fft`` 配置段构建；未启用时返回 None。"""
        if not cfg or not cfg.get("enabled", False):
            return None
        method = str(cfg.get("method", "retinex")).lower()
        nt_cfg = cfg.get("notch") or {}
        gate_cfg = cfg.get("auto_gate") or {}

        enhancer = None
        if method == "homomorphic":
            hm = cfg.get("homomorphic") or {}
            if hm.get("enabled", True):
                enhancer = HomomorphicFilter(
                    cutoff=hm.get("cutoff", 0.10),
                    gamma_low=hm.get("gamma_low", 0.85),
                    gamma_high=hm.get("gamma_high", 1.25),
                    blend=hm.get("blend", 0.60),
                )
        else:
            rx = cfg.get("retinex") or {}
            if rx.get("enabled", True):
                enhancer = RetinexFilter(
                    cutoff=rx.get("cutoff", 0.06),
                    target_mean=rx.get("target_mean", 115.0),
                    gamma=rx.get("gamma", 0.85),
                    blend=rx.get("blend", 0.85),
                    max_gain=rx.get("max_gain", 4.0),
                )

        notch = (
            PeriodicNoiseFilter(
                peaks=nt_cfg.get("peaks", 6),
                radius=nt_cfg.get("radius", 6),
                dc_guard=nt_cfg.get("dc_guard", 12),
            )
            if nt_cfg.get("enabled", False)
            else None
        )
        gate = (
            IlluminationGate(
                dark_frac=gate_cfg.get("dark_frac", 0.18),
                bright_frac=gate_cfg.get("bright_frac", 0.25),
                dark_level=gate_cfg.get("dark_level", 60.0),
                bright_level=gate_cfg.get("bright_level", 235.0),
            )
            if gate_cfg.get("enabled", True)
            else None
        )
        return cls(enhancer=enhancer, notch=notch, gate=gate, method=method)

    def apply(self, frame: np.ndarray) -> np.ndarray:
        if self.gate is not None and not self.gate.need(frame):
            self.last_active = False
            return frame
        return self.apply_always(frame)

    def apply_always(self, frame: np.ndarray) -> np.ndarray:
        """强制增强（忽略门控；A/B 对比实验也用这个）。"""
        out = frame
        if self.enhancer is not None:
            out = self.enhancer.apply(out)
        if self.notch is not None:
            out = self.notch.apply(out)
        self.last_active = True
        return out
