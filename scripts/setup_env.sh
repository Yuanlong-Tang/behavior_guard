#!/usr/bin/env bash
# 一键重建运行环境（幂等，可重复执行）
#   bash scripts/setup_env.sh
# 说明：
#   * 默认用国内镜像（清华 PyPI + 阿里云 PyTorch cu128 轮子），不需要科学上网
#   * torch 选 cu128 分支：RTX 50 系（Blackwell / sm_120）只有 cu128 及以上的轮子支持
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
ENV_DIR="$ROOT/env"

echo "==> [1/4] 选择 Python 解释器（要求 3.10 ~ 3.12）"
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
    for cand in python3.12 python3.11 python3.10 /home/ronin/miniconda3/envs/lerobot/bin/python3.12; do
        if command -v "$cand" >/dev/null 2>&1; then PY="$cand"; break; fi
    done
fi
if [ -z "$PY" ]; then
    echo "!! 未找到 Python 3.10~3.12。Ubuntu 26.04 默认是 3.14，PyTorch 生态支持滞后，" >&2
    echo "   请先安装 3.12（例如: conda create -p ./env python=3.12），再重跑本脚本。" >&2
    exit 1
fi
echo "    使用: $PY ($($PY -V 2>&1))"

if [ ! -x "$ENV_DIR/bin/python" ]; then
    echo "==> [2/4] 创建虚拟环境 $ENV_DIR"
    "$PY" -m venv "$ENV_DIR"
else
    echo "==> [2/4] 复用已有虚拟环境 $ENV_DIR"
fi

mkdir -p "$ENV_DIR/pip"
cat > "$ENV_DIR/pip.conf" <<'EOF'
[global]
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
extra-index-url = https://mirrors.aliyun.com/pytorch-wheels/cu128/
timeout = 60
retries = 5
EOF

PYBIN="$ENV_DIR/bin/python"
"$PYBIN" -m pip install -U pip -q

echo "==> [3/4] 安装 PyTorch (CUDA 12.8)"
"$PYBIN" -m pip install \
    --find-links https://mirrors.aliyun.com/pytorch-wheels/cu128/ \
    "torch==2.9.1+cu128" "torchvision==0.24.1+cu128"

echo "==> [4/4] 安装其余依赖"
"$PYBIN" -m pip install -r "$ROOT/requirements.txt"

echo
echo "== 环境就绪 =="
"$PYBIN" - <<'PY'
import torch, torchvision, cv2, ultralytics
print(f"torch      : {torch.__version__}  cuda_available={torch.cuda.is_available()}")
print(f"torchvision: {torchvision.__version__}")
print(f"opencv     : {cv2.__version__}")
print(f"ultralytics: {ultralytics.__version__}")
PY
echo
echo "下一步:"
echo "  env/bin/python scripts/make_demo_video.py     # 生成 demo 视频（首次）"
echo "  env/bin/python tests/smoke_test.py            # 冒烟测试"
echo "  env/bin/python run.py --source data/videos/demo_pan.mp4"
