# 海量 URL 图像水印检测：部署方案大纲（最终确认版 v3）

日期：2026-03-03  
场景：内部离线批处理（非对外 API，AGPL 合规无风险）

---

## 统一目标与约束

- 输入：CDN URL 图像，WebP 格式，最长边 ≤1536，RGB 无透明通道，不需要 EXIF 旋转
- 输出：检测到的水印 bbox，按原图归一化 `xyxy` 坐标（范围 `[0,1]`）
- 精度策略：优先"完整覆盖水印"，允许适度外扩，避免覆盖不全
- 规模时限：60 万/1 天；600 万/5 天（全链路吞吐约 7~14 img/s）
- 资源：单机 4/8 GPU（单卡 ≥ 48GB）+ 64~128 CPU 核 + ≥300GB 内存 + 万兆网络
- 网络稳定，坏图 <1%，适当异常处理即可
- 工程偏好：效率优先，不采用 TensorRT/DALI 等复杂工程

---

## 模型信息

- HF: `ayan4m1/Watermark-Detection-YOLO11-ONNX`（AGPL-3.0）
- fp32 版 11.1MB（nano 级别），使用 fp32（fp16 在 ORT 非 TensorRT 下无收益有风险）
- 输入：最长边 resize 到 640 + pad 到 640×640（rescale 1/255，不做 normalize）
- 输出：`[B, 5, 8400]`（5 = `[xc, yc, w, h, score]`，单类别 watermark）
- 模型不含内置 NMS，需自行后处理

---

## 确认方案：A1（单进程 async 下载 + 推理队列解耦，单 GPU）

### 架构

```
[asyncio 下载协程池] ---(asyncio.Queue)---> [推理消费者: 预处理→ORT GPU→后处理→写出]
     并发 64~128                                  同步顺序推理
```

- 单进程、单 GPU，下载和推理通过队列解耦
- GPU 不等网络：下载协程持续填充队列，推理侧从队列取数据

### 算力余量

| 指标 | 数值 |
|---|---|
| 目标吞吐 | 7~14 img/s |
| 单卡 ORT-GPU batch=1 估算 | 200~400 img/s |
| GPU 利用率预计 | < 1% |

### 预处理链路

```
cv2.imdecode(buf, IMREAD_COLOR)     → BGR HWC uint8
img[:,:,::-1]                        → RGB（必须转，否则无声精度下降）
cv2.resize(img, (new_w, new_h))      → 等比缩放长边到 640
numpy pad to 640×640                 → 填充值 114，记录 (scale, pad_x, pad_y)
.astype(float32) / 255.0            → rescale
transpose + expand_dims              → CHW + batch dim
```

### 后处理链路

```
模型输出 [1, 5, 8400]
    ↓ transpose → [8400, 5]
    ↓ score 过滤 ≥ 0.25（需先确认是否要 sigmoid）
    ↓ 贪心 NMS（IoU ≥ 0.45，单类别）
    ↓ xywh → xyxy，bbox 外扩 15%，clip 到 [0, 640]
    ↓ 反变换：减 pad_x/pad_y，除 scale → 原图像素坐标
    ↓ 除 (W_orig, H_orig) → 归一化 xyxy [0,1]，clip
```

### 坐标反变换公式

```
预处理时记录：
  scale = 640 / max(W_orig, H_orig)
  new_w = round(W_orig * scale)
  new_h = round(H_orig * scale)
  pad_x = (640 - new_w) / 2    # 居中 pad（待实测确认）
  pad_y = (640 - new_h) / 2

反变换（640→原图）：
  x1_orig = (x1_640 - pad_x) / scale
  y1_orig = (y1_640 - pad_y) / scale
  x2_orig = (x2_640 - pad_x) / scale
  y2_orig = (y2_640 - pad_y) / scale

归一化：
  x1_norm = clip(x1_orig / W_orig, 0, 1)
  y1_norm = clip(y1_orig / H_orig, 0, 1)
  ...
```

### 可恢复写出

- 输出 JSONL（append-only），每 100~500 条 `flush()`
- 重启时：读已有 JSONL 的 URL 到 `set`，跳过已完成
- 坏图/异常：记 error log，跳过继续

### 异常处理

- `cv2.imdecode` 返回 `None`（损坏图片）→ 显式检查，记录跳过
- 下载超时 / 网络错误 → 记录跳过
- 其他异常 → `except Exception` 兜底 + error log

---

## 实施计划

### 阶段 0：模型验证

1. 下载 `model.onnx`（fp32, 11.1MB）
2. 用测试图跑推理，确认输出 shape、score 值域（sigmoid 与否）
3. 把检测框画回原图，确认位置正确（确认 pad 方式）

### 阶段 1：核心模块

4. 预处理模块：bytes → decode → RGB → resize → pad → rescale → CHW
5. 推理模块：ORT GPU session，fp32
6. 后处理模块：score 过滤 → NMS → 外扩 → 反变换 → 归一化

### 阶段 2：A1 架构

7. async 下载协程池（aiohttp，并发 64~128）→ asyncio.Queue
8. 推理消费者从队列取 → 预处理 → 推理 → 后处理 → 写结果

### 阶段 3：可恢复写出

9. JSONL 输出 + flush
10. 启动时加载已完成 URL set
11. error log

### 阶段 4：验证

12. 抽样验证坐标正确性
13. benchmark 端到端吞吐

---

## 上线前检查项

1. [ ] 确认输出 score 是否已过 sigmoid
2. [ ] 确认 letterbox pad 方向（居中 vs 左上）和填充值
3. [ ] 用自有数据抽样评估 precision/recall
4. [ ] benchmark 确认吞吐 > 14 img/s
