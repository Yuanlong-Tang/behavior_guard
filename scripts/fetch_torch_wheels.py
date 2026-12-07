#!/usr/bin/env python
"""加速安装 PyTorch：绕开 pip 的慢速下载，把轮子并行抓到本地再离线安装。

背景：本机 pip 单连接从镜像下载只有 ~0.3~2 MB/s，而 curl 能跑到 12 MB/s，
装 torch + CUDA 依赖（约 4 GB）耗时差 10 倍以上。本脚本：

  1. 用 HTTP Range 请求，只读 torch 轮子 zip 的目录与 METADATA（约几百 KB），
     拿到精确依赖列表（不需要下载 900 MB 的轮子本体）；
  2. 从镜像的 simple 索引里为每个依赖挑选匹配当前平台（Linux x86_64 / cp312）的轮子；
  3. 用 curl 并行下载到 ./wheels/（支持断点续传），最后提示离线安装命令。

用法::

    env/bin/python scripts/fetch_torch_wheels.py            # 下载到 wheels/
    env/bin/python scripts/fetch_torch_wheels.py --jobs 8
    # 下载完成后：
    env/bin/pip install --no-index --find-links wheels/ torch torchvision

只在 pip 下载太慢时使用；正常网络直接 pip install 即可。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import urllib.request
import zlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WHEELS_DIR = PROJECT_ROOT / "wheels"

ALIYUN_PYPI = "https://mirrors.aliyun.com/pypi/simple"
ALIYUN_TORCH = "https://mirrors.aliyun.com/pytorch-wheels/cu128"
DEFAULT_TARGETS = [
    f"{ALIYUN_TORCH}/torch-2.9.1%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl",
    f"{ALIYUN_TORCH}/torchvision-0.24.1%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl",
]
UA = {"User-Agent": "Mozilla/5.0 (wheel-fetcher)"}


def http_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def content_length(url: str) -> int:
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        cr = resp.headers.get("Content-Range") or ""
    m = re.search(r"/(\d+)$", cr)
    if not m:
        raise RuntimeError(f"无法获取文件大小: {url}")
    return int(m.group(1))


def zip_entries(url: str) -> list[dict]:
    """只读 zip 中央目录，返回条目信息（名称/压缩方法/大小/偏移）。"""
    size = content_length(url)
    tail_len = min(65536, size)
    tail = http_range(url, size - tail_len, size - 1)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise RuntimeError("未找到 zip EOCD（文件可能分卷或损坏）")
    eocd = tail[pos : pos + 22]
    cd_size, cd_off = int.from_bytes(eocd[12:16], "little"), int.from_bytes(eocd[16:20], "little")
    entries: list[dict] = []
    cd = http_range(url, cd_off, cd_off + cd_size - 1)
    i = 0
    while i + 46 <= len(cd) and cd[i : i + 4] == b"PK\x01\x02":
        method = int.from_bytes(cd[i + 10 : i + 12], "little")
        comp_size = int.from_bytes(cd[i + 20 : i + 24], "little")
        name_len = int.from_bytes(cd[i + 28 : i + 30], "little")
        extra_len = int.from_bytes(cd[i + 30 : i + 32], "little")
        comment_len = int.from_bytes(cd[i + 32 : i + 34], "little")
        local_off = int.from_bytes(cd[i + 42 : i + 46], "little")
        name = cd[i + 46 : i + 46 + name_len].decode("utf-8", "replace")
        entries.append(
            {
                "name": name,
                "method": method,
                "comp_size": comp_size,
                "local_off": local_off,
            }
        )
        i += 46 + name_len + extra_len + comment_len
    return entries


def read_zip_member(url: str, entry: dict) -> bytes:
    """按 Range 请求读取 zip 内单个成员的内容。"""
    head = http_range(url, entry["local_off"], entry["local_off"] + 29)
    if head[:4] != b"PK\x03\x04":
        raise RuntimeError("local header 解析失败")
    name_len = int.from_bytes(head[26:28], "little")
    extra_len = int.from_bytes(head[28:30], "little")
    data_start = entry["local_off"] + 30 + name_len + extra_len
    raw = http_range(url, data_start, data_start + entry["comp_size"] - 1)
    if entry["method"] == 0:
        return raw
    return zlib.decompress(raw, -15)


def wheel_deps(url: str) -> list[str]:
    """从远端轮子的 METADATA 里读出 Requires-Dist。"""
    entries = zip_entries(url)
    meta = next((e for e in entries if e["name"].endswith(".dist-info/METADATA")), None)
    if meta is None:
        raise RuntimeError(f"轮子里没有 METADATA: {url}")
    text = read_zip_member(url, meta).decode("utf-8", "replace")
    return [line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("Requires-Dist:")]


def relevant(req: str) -> bool:
    """按当前平台求值环境标记（Windows/macOS/aarch64 依赖直接跳过）。"""
    from pip._vendor.packaging.markers import Marker, default_environment

    if ";" not in req:
        return True
    name_part, marker = req.split(";", 1)
    try:
        return Marker(marker.strip()).evaluate(default_environment())
    except Exception:
        return True


def parse_req(req: str) -> tuple[str, str]:
    body = req.split(";", 1)[0].strip()
    m = re.match(r"([A-Za-z0-9._-]+)\s*(\[[^\]]*\])?\s*(.*)", body)
    assert m, f"无法解析依赖: {req}"
    spec = (m.group(3) or "").strip()
    # METADATA 里偶尔写成 "pkg (==1.2.3)"，SpecifierSet 不接受括号
    if spec.startswith("(") and spec.endswith(")"):
        spec = spec[1:-1].strip()
    return m.group(1), spec


def pick_wheel(pkg: str, spec: str) -> str | None:
    """在镜像 simple 索引里挑一个当前平台可用的轮子，返回绝对 URL。"""
    from pip._vendor.packaging.specifiers import SpecifierSet
    from pip._vendor.packaging.version import Version

    base = f"{ALIYUN_PYPI}/{pkg.lower().replace('_', '-')}/"
    try:
        with urllib.request.urlopen(urllib.request.Request(base, headers=UA), timeout=60) as r:
            html = r.read().decode("utf-8", "replace")
    except Exception as exc:
        print(f"  [warn] 索引读取失败 {pkg}: {exc}")
        return None

    want = SpecifierSet(spec) if spec else SpecifierSet("")
    best: tuple[Version, str] | None = None
    for href, name in re.findall(r'<a[^>]*href="([^"]+)"[^>]*>([^<]+)</a>', html):
        if not name.endswith(".whl"):
            continue
        if any(t in name for t in ("aarch64", "arm", "win_", "macosx", "musllinux", "i686", "ppc64", "s390x")):
            continue
        # 平台轮子必须带 x86_64；纯 Python 轮子必须是 none-any
        if not (name.endswith("none-any.whl") or ("manylinux" in name and "x86_64" in name)):
            continue
        if "cp312" not in name and "py3-none" not in name and "py2.py3" not in name:
            continue
        m = re.match(re.escape(pkg.replace("-", "_")) + r"-([0-9][^-]*)-", name.replace("+", "+"))
        if not m:
            m = re.match(r".*?-(\d[^-]*)-", name)
        if not m:
            continue
        try:
            ver = Version(m.group(1))
        except Exception:
            continue
        if want and ver not in want:
            continue
        if best is None or ver > best[0]:
            url = href if href.startswith("http") else "https://mirrors.aliyun.com/pypi/" + href.split("#")[0].lstrip("./")
            url = url.split("#")[0]
            best = (ver, url)
    return best[1] if best else None


def curl_download(url: str, dst: Path) -> None:
    subprocess.run(
        ["curl", "-sSL", "--retry", "5", "--retry-delay", "2", "-C", "-", "-o", str(dst), url],
        check=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6, help="并行下载数")
    ap.add_argument("--out", default=str(WHEELS_DIR))
    ap.add_argument("--depth", type=int, default=1, help="依赖递归深度（1 足够：torch 会显式列出所有 CUDA 包）")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"==> [1/3] 读取远端轮子元数据，解析依赖树")
    urls: dict[str, str] = {}   # 文件名 → url
    seen: set[str] = set()

    def resolve(url: str, depth: int = 0) -> None:
        fname = url.split("/")[-1].replace("%2B", "+")
        if fname in urls:
            return
        urls[fname] = url
        if depth >= args.depth:
            return
        for req in wheel_deps(url):
            if not relevant(req):
                continue
            pkg, spec = parse_req(req)
            key = f"{pkg}{spec}"
            if key in seen:
                continue
            seen.add(key)
            dep_url = pick_wheel(pkg, spec)
            if dep_url is None:
                print(f"  [warn] 跳过（镜像未找到匹配轮子）: {pkg} {spec}")
                continue
            print(f"  + {pkg:<28} {spec or '(any)'}", flush=True)
            resolve(dep_url, depth + 1)

    for t in DEFAULT_TARGETS:
        print(f"  * 目标: {t.split('/')[-1].replace('%2B', '+')}", flush=True)
        resolve(t)

    print(f"\n==> [2/3] 并行下载 {len(urls)} 个轮子 -> {out}", flush=True)
    todo = [u for f, u in urls.items() if not (out / f).exists()]
    print(f"    已有 {len(urls) - len(todo)} 个，需要下载 {len(todo)} 个")
    procs = []
    urls_by_file = {f: u for f, u in urls.items()}
    queue = list(todo)
    running: dict[subprocess.Popen, str] = {}
    while queue or running:
        while queue and len(running) < args.jobs:
            u = queue.pop(0)
            fname = u.split("/")[-1].replace("%2B", "+")
            p = subprocess.Popen(
                ["curl", "-sSL", "--retry", "5", "--retry-delay", "2", "-C", "-", "-o", str(out / fname), u]
            )
            running[p] = fname
        for p in list(running):
            if p.poll() is not None:
                fname = running.pop(p)
                status = "OK " if p.returncode == 0 else f"ERR({p.returncode})"
                size = (out / fname).stat().st_size / 1e6 if (out / fname).exists() else 0
                print(f"    {status} {fname} ({size:.0f} MB)", flush=True)

    print("\n==> [3/3] 完成。离线安装：")
    print(f"    env/bin/pip install --no-index --find-links {out} torch torchvision")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
