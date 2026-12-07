"""配置加载与轻量访问工具。

配置文件是 YAML，用 ``load_config`` 读成普通 dict，再用 ``get_path`` 取值，
避免引入额外依赖；需要补默认值时在 :data:`DEFAULTS` 里加。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取 YAML 配置；path 为 None 时使用 configs/default.yaml。"""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = str(cfg_path)
    return cfg


def get_path(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    """按 ``"preprocess.fft.homomorphic.cutoff"`` 形式取嵌套值。"""
    node: Any = cfg
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def resolve_path(path: str | Path) -> Path:
    """把配置里的相对路径解析到项目根目录下。"""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_parent(path: str | Path) -> Path:
    """确保文件所在目录存在，返回解析后的绝对路径。"""
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
