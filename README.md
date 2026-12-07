# 安防场景 · 人员行为识别与异常检测（behavior_guard）

> **项目 1 的工程骨架 + 已装好的可运行环境。**
> 链路：**YOLOv8 人员检测 → ByteTrack 多目标追踪 → 轨迹时序特征 + 逻辑规则**
> 识别「摔倒 / 打架 / 徘徊 / 闯入」，并加入 **FFT 频域预处理**（光照不均抑制 + 周期噪声陷波 + 逐帧门控）提升复杂环境下的稳定性。
> 输入：**本地视频 / USB 摄像头 / RTSP(NVR·IPC) 网络流**，实时流带「丢帧抗积压 + 断线自动重连 + 秒级超时」。

**状态：环境和骨架都已验证通过 —— 冒烟测试 15/15，demo 视频 CPU 上 ~24 FPS。**

**目录导航**：[5 分钟上手](#0-5-分钟上手) · [环境清单](#1-环境清单本机实测) · [验证结果](#2-验证结果) · [目录结构](#3-目录结构) · [命令速查](#4-命令速查) · [**接摄像头/RTSP**](#5-接摄像头--rtsp-数据重点) · [设计与调参](#6-关键设计与调参) · [换自己的数据](#7-换自己的数据--训自己的模型) · [GPU 说明](#8-gpu--设备说明重要) · [环境重建](#9-环境重建--换机部署) · [踩坑与修复](#10-踩坑与修复记录) · [已知限制](#11-已知限制) · [迭代路线](#12-后续迭代路线)

---

## 0. 5 分钟上手

```bash
cd ~/桌面/综述/behavior_guard

env/bin/python tests/smoke_test.py                     # ① 确认环境（15 项，约 40s）
env/bin/python run.py                                  # ② 跑 demo 视频，出标注视频 + 事件
env/bin/python scripts/probe_camera.py --scan          # ③ 找摄像头索引
env/bin/python run.py --source 0 --show                # ④ 接摄像头实时跑
```

产物落在 `data/outputs/`：
- `annotated.mp4` —— 框 / 轨迹 ID / 禁入区 / HUD（FPS、FFT 状态、LIVE 丢帧重连）/ 报警横幅
- `events.jsonl` —— 逐条异常事件（帧号、时间、类型、涉及 ID、说明、置信度）

```json
{"frame":103,"time_s":4.12,"kind":"loiter","kind_cn":"徘徊","tids":[1],
 "message":"检测到人员徘徊 (ID 1, 净位移 0.12×身高, 路径比 3.1)","score":0.628}
```

## 1. 环境清单（本机实测）

| 项 | 值 |
| --- | --- |
| 项目根 | `~/桌面/综述/behavior_guard` |
| 解释器 | `env/bin/python` — CPython **3.12.14**（项目内独立 venv，不动系统 Python、不污染别的项目） |
| 深度学习 | **torch 2.9.1+cu128**、**torchvision 0.24.1+cu128**（cu128 才含 RTX 50 系 Blackwell `sm_120` 内核） |
| 检测 / 追踪 | **ultralytics 8.4.225**（YOLOv8 + ByteTrack / BoT-SORT）、lap 0.5.14、filterpy 2.0.0 |
| 视觉 | **opencv-python 5.1.0**（编译选项：**FFMPEG = YES**、**v4l2 = YES**、**GStreamer = NO**）、Pillow 13.0.0 |
| 数值 / 工具 | numpy 2.5.5、scipy 1.18.1、pandas 3.1.2、matplotlib、pyyaml、rich、pytest、supervision |
| 权重 | `weights/yolov8n.pt`（6.3 MB）、`weights/yolov8s.pt`（22 MB） |
| 镜像 | 阿里云 PyPI + 阿里云 PyTorch cu128 轮子 + 清华 PyPI 兜底（**全程无需科学上网**） |
| 离线重装包 | `wheels/`（3.9 GB，torch + 全部 CUDA 依赖；不需要可删） |

补充说明：
- 系统有 `gst-launch-1.0`，但 OpenCV 未编译 GStreamer 后端 → 默认后端是 **FFmpeg（网络流）/ V4L2（USB）**。
- `ffmpeg`、`v4l2-ctl` 命令行本机**没装**（Python 链路不需要）。想在终端用 `ffplay` / `v4l2-ctl` 排查再装：`sudo apt install -y ffmpeg v4l-utils`。
- `ultralytics` 默认往 `~/.config/Ultralytics` 写设置，本机该目录不可写 → `run.py` / 测试脚本已自动把 `YOLO_CONFIG_DIR` 指到 `env/.yolo/`。

## 2. 验证结果

`env/bin/python tests/smoke_test.py` 实际输出（15/15 通过）：

```
[1] 依赖与硬件
       torch=2.9.1+cu128 torchvision=0.24.1+cu128 ultralytics=8.4.225 opencv=5.1.0
  PASS [1a] 依赖版本
  PASS [1b] GPU 可用性 （未检测到可用 CUDA → 走 CPU；若在真机上仍如此，请看 §8）

[2] FFT 频域预处理
  PASS [2a] 同态滤波：压制低频光照不均 行亮度离散度 4.61 → 2.62
  PASS [2b] 陷波滤波：压制周期性条纹噪声 条纹峰值能量 4832.5 → 9.2（被抑制 100%）
  PASS [2c] Retinex：暗场景整体提亮 平均亮度 22.0 → 77.5（实验性方案，默认配置未启用）

[3] 行为规则（纯逻辑）
  PASS [3a] 摔倒规则：直立 → 卧倒 第 17 帧报警: 检测到人员摔倒 (ID 1, 高宽比 0.50)
  PASS [3b] 徘徊规则：来回走 第 38 帧报警: 检测到人员徘徊 (ID 7, 净位移 0.32×身高, 路径比 12.6)
  PASS [3c] 打架规则：贴近 + 剧烈运动 第 12 帧报警: 疑似肢体冲突 (ID 1 ↔ 2, 间距 0.96×身高)
  PASS [3d] 闯入规则：进入禁入区 第 2 帧报警: 有人闯入「禁区」(ID 3)

[4] 端到端流水线
  PASS [4a] demo 视频素材 demo_pan.mp4 (1781 KB)
  PASS [4b] 端到端：YOLOv8 + ByteTrack + 规则 + 输出 40 帧 / 26.1 FPS / device=cpu / FFT=True / 事件=0

[5] 实时流通道（摄像头 / RTSP）
  PASS [5a] 实时流通道：后台线程抓帧 + 只取最新帧 1s 读到 149 帧，丢帧 0（覆盖式取帧）
  PASS [5b] 断流自动重连：源晚到 2s 也能接上 尝试 4 次 / 失败 3 次后连上，重连计数 1
  PASS [5c] 后端参数：USB(V4L2) 不得传 FFmpeg 超时参数 USB 走无参数路径；网络流先带超时再回退
  PASS [5d] probe 工具：打不通的源快速失败（不卡 30s） 0.4s 内失败并给出排查建议
====================================================================
 结果: 15/15 通过
```

> 只跑不依赖模型的检查（几秒）：`env/bin/python tests/smoke_test.py --quick`

默认配置跑完整 demo（150 帧）实测：

```json
{"frames":150,"avg_fps":23.96,"device":"cpu","fft":true,
 "event_counts":{"loiter":1},
 "output_video":"data/outputs/annotated.mp4","events_jsonl":"data/outputs/events.jsonl"}
```

## 3. 目录结构

```
behavior_guard/
├── env/                     # Python 3.12 venv（torch / ultralytics / opencv 全在里面）
├── wheels/                  # 离线轮子缓存（可删，省 ~3.9 GB）
├── weights/                 # yolov8n.pt / yolov8s.pt
├── configs/default.yaml     # ★ 唯一需要改的配置：视频源、阈值、规则、FFT
├── run.py                   # CLI 入口（文件 / 摄像头 / RTSP 通用）
├── src/guard/
│   ├── config.py            # YAML 配置加载 + 相对路径解析
│   ├── video.py             # ★ VideoSource(文件) / LiveSource(实时流) / VideoWriter / open_video 工厂
│   ├── preprocess/fft.py    # ★ FFT：同态滤波 / Retinex / 陷波滤波 / 光照门控
│   ├── detect/yolo.py       # YOLOv8 + tracker 封装（输出带 track_id 的 Detection）
│   ├── behavior/features.py # 轨迹时序特征（速度 / 高宽比 / 路径长度 / 游荡度 / 静止帧数）
│   ├── behavior/rules.py    # 四条行为规则 + 冷却去抖 + Event 数据结构
│   ├── visualize.py         # 画框 / 区域 / HUD / 报警横幅（中文用 Pillow + Noto CJK 渲染）
│   └── pipeline.py          # 主流水线串联
├── scripts/
│   ├── probe_camera.py      # ★ 摄像头 / RTSP 连通性探测 + 设备枚举
│   ├── ab_fft.py            # FFT 开关 A/B 对比实验（出量化数据）
│   ├── make_demo_video.py   # 生成 demo 视频（--variant dark 出低照度+逆光+条纹版本）
│   ├── fetch_torch_wheels.py# pip 太慢时：Range 读元数据 + curl 并行抓轮子
│   └── setup_env.sh         # 一键重建环境（镜像已配好）
├── tests/smoke_test.py      # 冒烟测试（15 项）
└── data/{videos,images,outputs}
```

## 4. 命令速查

### 4.1 `run.py` —— 主程序

```bash
env/bin/python run.py                                   # 用 configs/default.yaml 里的 video.source
env/bin/python run.py --source data/videos/x.mp4 --show  # 本地视频 + 实时预览
env/bin/python run.py --source 0 --show                  # USB 摄像头
env/bin/python run.py --source "rtsp://admin:pwd@ip:554/Streaming/Channels/101"
env/bin/python run.py --no-fft                           # 关掉 FFT 做对照
env/bin/python run.py --weights weights/yolov8s.pt --imgsz 960 --conf 0.2   # 检测调优
env/bin/python run.py --tracker botsort.yaml             # 换追踪器
env/bin/python run.py --device cpu                       # 强制 CPU
```

| 参数 | 说明 |
| --- | --- |
| `--source` | 视频文件 / 摄像头编号（`0`、`/dev/video0`）/ RTSP·HTTP 地址 |
| `--weights` `--device` `--imgsz` `--conf` `--tracker` | 检测与追踪调优 |
| `--fft` / `--no-fft` | 开关 FFT 预处理 |
| `--backend` | 实时流后端：`auto` / `ffmpeg` / `v4l2` / `gstreamer` |
| `--rtsp-transport` | `tcp`（稳定，默认）/ `udp`（低延迟） |
| `--no-reconnect` | 断流不自动重连 |
| `--force-live` | 把本地文件也当实时流读（没有摄像头时验证实时链路） |
| `--fourcc` `--width` `--height` | USB 摄像头像素格式 / 采集分辨率 |
| `--max-frames` `--show` `--no-save` `--config` | 限帧 / 预览 / 不写视频 / 指定配置 |

### 4.2 `scripts/probe_camera.py` —— 接摄像头第一件事

```bash
env/bin/python scripts/probe_camera.py --scan                  # 枚举本机摄像头索引
env/bin/python scripts/probe_camera.py --source 0              # 探测 + 实测帧率/延迟
env/bin/python scripts/probe_camera.py --source 0 --fourcc MJPG --width 1280 --height 720
env/bin/python scripts/probe_camera.py --source "rtsp://..." --rtsp-transport tcp --save data/outputs/probe.jpg
```

打不通时 **0.4~8 s 内失败**并打印排查清单（裸 OpenCV 会卡 30 s）。

### 4.3 其他脚本

```bash
# FFT 开关 A/B（框/帧、平均置信度、ms/帧），换现场素材先跑这个
env/bin/python scripts/ab_fft.py --source data/videos/现场.mp4 --frames 80

# 重新生成 demo 素材（normal / dark 两版）
env/bin/python scripts/make_demo_video.py
env/bin/python scripts/make_demo_video.py --variant dark --out data/videos/demo_dark.mp4

# 重建环境（幂等）
bash scripts/setup_env.sh
# 离线/加速装 torch（pip 单连接被镜像限速时）
env/bin/python scripts/fetch_torch_wheels.py --jobs 6
env/bin/python -m pip install --no-index --find-links wheels torch torchvision
```

## 5. 接摄像头 / RTSP 数据（重点）

### 5.1 三种输入，只改一个参数

| 你要接的 | `--source` | 实际通道 |
| --- | --- | --- |
| USB / 笔记本摄像头 | `0`、`1`、`/dev/video0` | `LiveSource` + **V4L2** |
| 网络摄像机 / NVR | `rtsp://user:pass@ip:554/...` | `LiveSource` + **FFmpeg** |
| HTTP-MJPEG / RTMP | `http://ip:8080/video`、`rtmp://ip/live/s` | `LiveSource` + **FFmpeg** |
| 本地录像文件 | `data/videos/x.mp4` | `VideoSource`（顺序读，可循环/限帧） |

生效优先级：**CLI 参数 > `configs/default.yaml`**。想“一劳永逸”就把 `video.source` 改成摄像头/RTSP 地址，之后直接 `env/bin/python run.py`。

### 5.2 各厂商 RTSP 地址速查

| 厂商 | 地址格式 |
| --- | --- |
| 海康 Hikvision | `rtsp://user:pass@ip:554/Streaming/Channels/101`（1=通道1；**01 主码流 / 02 子码流**） |
| 大华 Dahua | `rtsp://user:pass@ip:554/cam/realmonitor?channel=1&subtype=0`（`subtype=1` 子码流） |
| 宇视 Uniview | `rtsp://user:pass@ip:554/media/video1` |
| 通用 / 雄迈系 IPC | `rtsp://user:pass@ip:554/11`、`/live/ch0`、`/user=admin_password=xxx_channel=1_stream=0.sdp?real_stream` |
| 海康 NVR 第 3 通道主码流 | `.../Streaming/Channels/301`（= `通道号*100+1`） |

**密码里的特殊字符必须 URL 编码**：`@`→`%40`、`:`→`%3A`、`/`→`%2F`、`#`→`%23`、`?`→`%3F`。

### 5.3 实时流为什么这么实现（三个必然踩到的坑）

`src/guard/video.py::LiveSource`：

1. **延迟累积** —— 若在主循环里直接 `cap.read()`，处理速度一旦低于相机帧率，缓冲区越堆越多，
   画面越来越滞后（挂一夜能差几十秒）。现在后台线程不停读帧、**只保留最新一帧**，
   处理慢就丢旧帧（HUD 上 `丢N帧`），端到端延迟恒定在“一帧”。
2. **断流** —— RTSP 断开后 `cap.read()` 只是一直返回 `False`、不抛异常。这里检测到读失败就关流，
   **指数退避重连**（0.5→1→2→…→`max_backoff_s`），期间下游 `read()` 返回 `None`，不崩。
3. **打开阻塞** —— 裸 OpenCV 打开 RTSP 可能等 30 s 以上。这里用
   `CAP_PROP_OPEN_TIMEOUT_MSEC` / `CAP_PROP_READ_TIMEOUT_MSEC` +
   `OPENCV_FFMPEG_CAPTURE_OPTIONS`（`rtsp_transport;tcp|rw_timeout;…|fflags;nobuffer|flags;low_delay|max_delay;500000|reorder_queue_size;0`）
   把超时压到秒级、延迟压到百毫秒级。
   **注意**：这两个属性只有 FFmpeg 后端认，V4L2 传了会直接打开失败（见 §10 的坑 1）。

配置在 `configs/default.yaml → video.live`：

```yaml
video:
  source: "data/videos/demo_pan.mp4"   # 改成 0 / "rtsp://..." 即可
  width: null                          # USB 采集分辨率（null=不强制）
  height: null
  live:
    backend: auto        # auto / ffmpeg / v4l2 / gstreamer
    rtsp_transport: tcp  # tcp 稳定；udp 延迟低但易丢包花屏
    low_latency: true
    open_timeout_s: 8
    read_timeout_s: 8    # 连续这么久没有新帧 → 判定断流
    reconnect: true
    max_backoff_s: 10
    warmup_frames: 2     # 打开后先丢几帧（RTSP 首帧常为花屏/旧帧）
    fps: null            # 期望帧率，null=使用设备上报值
    fourcc: null         # USB 像素格式，如 "MJPG"（很多摄像头只有 MJPG 才 30fps）
```

### 5.4 多路部署

每路一套 `LiveSource` + `DetectorTracker` + `TrackMemory`（tracker 的 `persist` 状态是实例级的，
**不要**多路共用一个进程里的 track 状态）：

```python
from guard.config import load_config
from guard.detect.yolo import DetectorTracker
from guard.behavior import TrackMemory, RuleEngine
from guard.video import LiveSource

cfg = load_config()
det = DetectorTracker(weights="weights/yolov8s.pt", device="cuda:0", half=True)
engine = RuleEngine(cfg["behavior"], cfg["events"])
channels = {"前门": "101", "后门": "102"}
srcs = {n: LiveSource(f"rtsp://user:pass@ip:554/Streaming/Channels/{ch}", width=1280, height=720)
        for n, ch in channels.items()}
memories = {n: TrackMemory() for n in channels}
```

吞吐参考：yolov8n @640 在 5060 上约 3~6 ms/帧（25 fps 单路很轻松），CPU 上约 25~30 FPS 只够 1 路。
多路请做线程/进程或 batch 推理（见 §12）。

### 5.5 现象 → 处理（现场对照表）

| 现象 / 报错 | 原因与处理 |
| --- | --- |
| `[FAIL] 没读到帧` | 跑 `probe_camera.py`；VLC 播同一 URL；检查账号密码 URL 编码、通道号、`subtype` |
| `Failed to apply invalid or unsupported parameter: [53]=8000` | **已修复**：属性 53 = `OPEN_TIMEOUT_MSEC`，V4L2 不认。现在 USB 不传超时参数、网络流先带再回退（§10 坑 1） |
| `can't open camera by index` | 设备号不对 → `probe_camera.py --scan`；或权限 → `sudo usermod -aG video $USER` 后重新登录；或被其它程序占用（浏览器/OBS） |
| USB 摄像头只有 5 FPS | 默认 YUYV 没协商 MJPG → `--fourcc MJPG --width 1280 --height 720`；`v4l2-ctl --list-formats-ext` 看设备支持 |
| 能播但很卡 / 花屏 | `--rtsp-transport tcp`；改用**子码流**（`102` / `subtype=1`）降分辨率 |
| 画面越来越滞后 | 已是丢帧模型；仍滞后就降 `detector.imgsz`、加 `--no-save`、开 CUDA + `detector.half: true` |
| 隔几分钟断一次 | 相机/NVR 踢连接或网络抖动；`reconnect: true` 自愈，HUD 上看 `重连N次` |
| 内网被代理拦 | `export NO_PROXY=192.168.0.0/16,127.0.0.1`（FFmpeg 也读环境变量） |
| 想硬解省 CPU | 本机 OpenCV 未编译 GStreamer；换带 GStreamer 的 OpenCV，或用 PyAV / 独立 GStreamer 管线 |
| 预览窗口报错 | 没有图形界面就别加 `--show`（会把画面写到 `annotated.mp4`） |

联调小技巧：没摄像头也能验证实时链路 —— `--force-live` 让文件走实时流通道：

```bash
env/bin/python run.py --source data/videos/demo_pan.mp4 --force-live
```

## 6. 关键设计与调参

### 6.1 检测 + 追踪（`src/guard/detect/yolo.py`）

一次 `model.track(..., persist=True)` 完成「YOLOv8 检测 + tracker 关联」，直接输出带 `track_id` 的人员框。

| 旋钮 | 位置 | 说明 |
| --- | --- | --- |
| `imgsz` | `detector.imgsz` | 640 平衡；小目标提到 960（CPU 明显变慢） |
| `conf` / `iou` | `detector.conf` / `iou` | 默认 0.30 / 0.50；漏检多降 `conf`，误检多升 `conf` |
| `classes` | `detector.classes` | 默认 `[0]` 只留 person（COCO 里 0=person） |
| `half` | `detector.half` | CUDA 上开 FP16；代码会优先用新版 `quantize=16`，老版自动回退 `half` |
| `tracker.config` | `tracker.config` | `bytetrack.yaml`（快）/ `botsort.yaml`（相机运动时更稳，可开 GMC） |

换 DeepSORT：保留 `Detection` 接口，在 `DetectorTracker.infer()` 内替换成 ultralytics 自定义 tracker yaml
或外部 DeepSORT 实现（外观 ReID 权重需另行准备）。

### 6.2 FFT 预处理（`src/guard/preprocess/fft.py`，项目亮点落地）

1. **同态滤波（默认）**：图像 = 照度(低频) × 反射率(高频) → 取对数 → FFT → 乘高斯型传递函数
   `H = (γH−γL)(1−e^(−D²/2D0²)) + γL` → IFFT → 取指数。压低频光照不均、提轮廓细节；只改亮度不改色。
2. **陷波滤波（可选）**：工频闪烁/行条纹在频谱上是成对离轴亮点，自动定位最强峰置零（含对称点），
   实测条纹峰值能量降 100%。
3. **光照门控（默认开）**：逐帧统计暗像素(<60)/高光(>235)占比，只在照度确实糟糕的帧上增强，
   正常帧透传 —— 避免“无脑增强”削掉小目标对比度。
4. **Retinex（实验性，默认关）**：FFT 低通估照度场后按反射率重建成像，暗场提亮更狠（22→77），但放大噪声。

**A/B 实测**（`scripts/ab_fft.py`，demo 视频 80 帧，CPU）：

| 模式 | 框/帧 | 平均置信度 | ms/帧 |
| --- | --- | --- | --- |
| raw（不用 FFT） | 0.40 | 0.446 | 21.3 |
| gated（默认，门控） | **0.60** | 0.377 | 31.2 |
| forced（每帧强制） | 0.60 | 0.377 | 29.0 |

结论：这段素材上**召回 +50%**，代价是平均置信度 −0.07、+10 ms/帧。
**FFT 不是万能增益** —— 换现场素材请先 `ab_fft.py` 量一遍再决定开关（§10 坑 4）。

### 6.3 四条行为规则（`src/guard/behavior/rules.py`）

都是「时序状态机 + 逻辑判断」，带确认帧数与冷却去抖，参数全在 YAML 里：

| 规则 | 判据 | 关键参数 |
| --- | --- | --- |
| 摔倒 `fall` | 曾直立（h/w ≥ 1.6）→ 高宽比 < 1.15 持续 6 帧 | `ratio_thresh` `min_upright_ratio` `confirm_frames` `min_box_height` |
| 打架 `fight` | 两人中心距 < 1.25×平均身高，且**双方**速度 > 0.55 身高/秒，持续 8 帧 | `dist_ratio` `speed_ratio` `n_frames` |
| 徘徊 `loiter` | 8 s 窗口内净位移 < 0.8×身高，且路径/净位移 > 2.5，持续 24 帧 | `window_sec` `max_displacement` `min_path_ratio` |
| 闯入 `intrusion` | 落脚点（框底中点）落入归一化多边形禁入区，持续 3 帧 | `zones[].polygon`（0~1 坐标，可多区域） |

**升级到时序模型**：规则层只依赖 `TrackState` 的特征序列 + `Event` 结构。
把 `TrackState.points` 导出成定长序列（如 32 帧 × 4 维：cx/cy/w/h），
训练 LSTM / 1D-CNN / ST-GCN 后替换 `FallRule` 即可，流水线其余部分不动。

## 7. 换自己的数据 / 训自己的模型

1. **不写代码**：改 `configs/default.yaml` 的 `video.source`，或用 `--source`。
2. **禁入区**：改 `behavior.intrusion.zones[].polygon`（归一化坐标，换分辨率不用重画，支持多区域）。
3. **训专属模型**（按 YOLO 格式标注 → `data.yaml`）：
   ```bash
   env/bin/python -c "from ultralytics import YOLO; \
       YOLO('yolov8n.pt').train(data='data.yaml', imgsz=640, epochs=100, device=0)"
   # 然后把 detector.weights 指向 runs/detect/train/weights/best.pt
   ```
4. **改角色/场景阈值**：先 `ab_fft.py` 定 FFT 开关，再用 `--conf 0.2` / `--imgsz 960` 压漏检，
   最后用测试视频回放核对事件数量是否合理。

## 8. GPU / 设备说明（重要）

- 机器是 **RTX 5060 Laptop（sm_120）**，驱动 595.99.02 已加载（`/proc/driver/nvidia/gpus/*/information` 可查），
  你的 `run.py` 日志里已经出现 `设备=cuda:0` → **GPU 链路正常**。
- 但**我这次的自动化会话跑在隔离沙箱里**（`/dev` 只有 null/zero/tty，没有 `/dev/video*`，
  `nvidia-smi` 无法通信），所以我的测试都是 CPU、且没法替你验证真实摄像头。**这是沙箱现象，不是系统问题。**
- 自己验证一条命令即可：
  ```bash
  nvidia-smi
  ls /dev/video*
  cd ~/桌面/综述/behavior_guard
  env/bin/python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  env/bin/python scripts/probe_camera.py --source 0
  ```
  若 `nvidia-smi` 真失败：`sudo bash ~/桌面/综述/fix-nvidia-driver.sh` 然后重启。
- GPU 可用后无需改代码（`detector.device: auto`）；再开 `detector.half: true` 可再快 1.3~1.8×。

## 9. 环境重建 / 换机部署

```bash
bash scripts/setup_env.sh          # 幂等：有 env 就复用，没有就用 python3.12 建
```

pip 单连接在国内镜像只有 ~0.3~2 MB/s，torch+CUDA（约 4 GB）会装很久，仓库里带了更快的路子：

```bash
env/bin/python scripts/fetch_torch_wheels.py --jobs 6      # Range 读元数据 + curl 并行（~12 MB/s）
env/bin/python -m pip install --no-index --find-links wheels torch torchvision
```

镜像配置写在 `env/pip.conf`（阿里云 index + 清华 extra）。

## 10. 踩坑与修复记录

研究代码前建议先看这几条，很多“奇怪的写法”都是被坑出来的：

| # | 坑 | 现象 | 现在的处理 |
| --- | --- | --- | --- |
| 1 | **OpenCV 5 + V4L2 不认超时属性** | `Failed to apply invalid or unsupported parameter: [53]=8000` → `can't be used to capture by index`，摄像头明明在也打不开 | 属性 53/54 是 FFmpeg 专用的，USB 一律不传；网络流先带参数、失败自动回退不带（`LiveSource.param_attempts()`，用例 5c 守着） |
| 2 | **pip 被镜像限速** | 单连接 300 KB/s，4 GB 依赖装不完 | `scripts/fetch_torch_wheels.py`：HTTP Range 只读 wheel 元数据解析依赖树 + curl 并行下载 |
| 3 | **中文标注变 `???`** | cv2.putText 只支持 Hershey 字体 | `TextOverlay`：几何用 cv2，文字用 Pillow + Noto Sans CJK 一次性绘制（每帧只做一次 BGR↔RGB） |
| 4 | **FFT 无脑增强掉召回** | 最激进的同态参数让明亮画面从 10 框掉到 3 框 | 改保守默认（cutoff 0.10 / γL 0.85 / γH 1.25 / blend 0.60）+ **逐帧光照门控**；Retinex 因放大噪声默认关闭 |
| 5 | **ultralytics 参数弃用** | `'half' is deprecated ... Use 'quantize' instead` 刷屏 | FP16 优先传 `quantize=16`，捕获 `TypeError` 回退 `half=True` |
| 6 | **线程内 self.release() 崩溃** | `RuntimeError: cannot join current thread` | 拆出 `_close_cap()`（只关设备），`release()` 才负责 join |
| 7 | **RTSP 打开卡 30 s** | 打不通的地址要等半分钟 | `OPEN/READ_TIMEOUT_MSEC` + `OPENCV_FFMPEG_CAPTURE_OPTIONS`，实测 0.4 s 失败并给排查建议 |

## 11. 已知限制

- **极端低照度救不回来**：合成 0.5× 亮度 + 强逆光 + 条纹的素材上，纯频域增强恢复不出人体纹理
  （增强前后都是 0 框）→ 该换低照度相机/红外，或做低光域适应的检测模型。
- **Retinex 放大噪声**，默认关闭。
- **打架规则对人群聚集敏感**：基于距离+速度，密集场景建议结合骨架（`yolov8n-pose.pt`）或时序模型。
- **摔倒规则基于框高宽比**：俯视/侧视角判别力弱 → 建议接骨架关键点。
- **追踪 ID 在遮挡/交叉时会跳变**：做长时徘徊统计前建议过滤短命轨迹。
- **实时流并发**：当前“一路一 tracker、串行推理”，多路需自起线程/进程或 batch 推理。
- **实时流只做了逻辑级验证**：线程取帧/丢帧/重连/超时/参数选择都有用例（5a~5d），
  但真实 USB 摄像头与真实 IPC 需要你在本机用 `probe_camera.py` 跑一次。
- 本机未安装 `ffmpeg` / `v4l2-ctl` 命令行（Python 链路不需要）。

## 12. 后续迭代路线

- [ ] `yolov8n-pose.pt` 骨架版摔倒/打架判定（权重本机暂未下载，可 `--weights` 指定后直接换）
- [ ] 徘徊/打架升级为时序模型（LSTM / 1D-CNN / ST-GCN），保留 `Event` 接口
- [ ] 多路并发 + batch 推理（动态 batch、imgsz 自适应）、TensorRT / ONNX 加速
- [ ] 硬解链路（GStreamer `nvv4l2decoder` / PyAV）替代软解，压 4K 多路 CPU 占用
- [ ] 报警联动：MQTT / HTTP webhook / 事件前后 5 s 录像切片
- [ ] 摄像头掉线看门狗（>N 秒无帧 → 主动告警上报）
- [ ] Web 看板：把 `events.jsonl` 落库 + 实时列表/回放
