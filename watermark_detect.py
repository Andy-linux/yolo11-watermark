"""
海量 URL 图像水印检测 — 方案 A1 (v2: 监控 + 稳态 + 准确度增强)
单进程 asyncio 下载 + 推理队列解耦，单 GPU/CPU

新增 v2:
  - 分阶段耗时统计 (download/decode/preprocess/infer/postprocess)
  - 滑动窗口 P50/P95/P99 延迟报告
  - 队列深度 + 下载分类计数器 (ok/http_err/timeout/other_err)
  - 下载重试 (指数退避, 可配置次数)
  - Graceful shutdown (SIGINT 安全退出)
  - NMS IoU 阈值参数化
  - Soft-NMS (--nms-mode soft)
  - 多尺度推理 (--multiscale, 640+960 融合)

用法:
  python watermark_detect.py --urls urls.txt --output results.jsonl
  python watermark_detect.py --urls urls.txt --output results.jsonl --device cuda
  python watermark_detect.py --urls urls.txt --output results.jsonl --multiscale
  python watermark_detect.py --urls urls.txt --output results.jsonl --nms-mode soft
"""

import argparse
import asyncio
import collections
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

import aiohttp
import cv2
import numpy as np
import onnxruntime as ort

# ============================================================
# 配置默认值
# ============================================================

DEFAULT_MODEL_PATH = "model/model.onnx"
INPUT_SIZE = 640
PAD_VALUE = 114
SCORE_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.45
BBOX_EXPAND_RATIO = 0.15  # 外扩 15%
DOWNLOAD_CONCURRENCY = 64
DOWNLOAD_TIMEOUT = aiohttp.ClientTimeout(total=8, connect=1, sock_read=5)
DOWNLOAD_MAX_RETRIES = 2  # 最多重试次数 (0=不重试)
QUEUE_MAXSIZE = 128
FLUSH_INTERVAL = 200  # 每 N 条 flush 一次
MULTISCALE_SIZES = [640, 960]  # 多尺度推理的尺寸
SOFT_NMS_SIGMA = 0.5  # Soft-NMS 高斯衰减 sigma
LATENCY_WINDOW = 500  # 滑动窗口大小 (最近 N 张图的耗时)


# ============================================================
# 监控: 延迟追踪器
# ============================================================


class LatencyTracker:
    """滑动窗口延迟统计，支持分阶段追踪和百分位计算"""

    def __init__(self, window_size: int = LATENCY_WINDOW):
        self.window_size = window_size
        # 各阶段延迟 (ms)
        self.stages: dict[str, collections.deque[float]] = {
            "download": collections.deque(maxlen=window_size),
            "decode": collections.deque(maxlen=window_size),
            "preprocess": collections.deque(maxlen=window_size),
            "infer": collections.deque(maxlen=window_size),
            "postprocess": collections.deque(maxlen=window_size),
            "total": collections.deque(maxlen=window_size),
        }

    def record(self, stage: str, ms: float):
        """记录一次耗时"""
        if stage in self.stages:
            self.stages[stage].append(ms)

    def percentiles(self, stage: str) -> dict[str, float]:
        """计算 P50/P95/P99"""
        data = self.stages.get(stage)
        if not data or len(data) == 0:
            return {"p50": 0, "p95": 0, "p99": 0, "avg": 0}
        arr = sorted(data)
        n = len(arr)
        return {
            "p50": arr[int(n * 0.50)],
            "p95": arr[min(int(n * 0.95), n - 1)],
            "p99": arr[min(int(n * 0.99), n - 1)],
            "avg": sum(arr) / n,
        }

    def summary(self) -> str:
        """生成全阶段延迟摘要"""
        lines = []
        for stage in self.stages:
            p = self.percentiles(stage)
            if p["avg"] == 0:
                continue
            lines.append(
                f"  {stage:>12s}: avg={p['avg']:6.1f}ms  "
                f"p50={p['p50']:6.1f}ms  p95={p['p95']:6.1f}ms  p99={p['p99']:6.1f}ms"
            )
        return "\n".join(lines)


# ============================================================
# 监控: 计数器
# ============================================================


class Counters:
    """运行时计数器"""

    def __init__(self):
        self.processed = 0
        self.detected = 0
        # 下载分类
        self.dl_ok = 0
        self.dl_http_err = 0
        self.dl_timeout = 0
        self.dl_other_err = 0
        # 处理错误
        self.decode_err = 0
        self.infer_err = 0
        # 时间
        self.start_time = time.time()

    @property
    def errors_total(self) -> int:
        return self.dl_http_err + self.dl_timeout + self.dl_other_err + self.decode_err + self.infer_err

    @property
    def dl_total(self) -> int:
        return self.dl_ok + self.dl_http_err + self.dl_timeout + self.dl_other_err

    def elapsed(self) -> float:
        return time.time() - self.start_time

    def rate(self) -> float:
        e = self.elapsed()
        return self.processed / e if e > 0 else 0


# ============================================================
# 预处理
# ============================================================


def preprocess(img_bgr: np.ndarray, input_size: int = INPUT_SIZE) -> tuple[np.ndarray, dict]:
    """
    BGR uint8 图像 → 模型输入 tensor + 反变换参数

    Args:
        img_bgr: BGR uint8 图像
        input_size: 模型输入尺寸 (默认 640)

    Returns:
        tensor: [1, 3, input_size, input_size] float32
        meta: {W_orig, H_orig, scale, pad_x, pad_y, input_size}
    """
    # BGR → RGB
    img = img_bgr[:, :, ::-1]
    H_orig, W_orig = img.shape[:2]

    # 等比缩放，长边 → input_size
    scale = input_size / max(W_orig, H_orig)
    new_w = round(W_orig * scale)
    new_h = round(H_orig * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # 居中 pad 到 input_size×input_size
    pad_x = (input_size - new_w) / 2
    pad_y = (input_size - new_h) / 2
    pad_left = int(pad_x)
    pad_top = int(pad_y)
    pad_right = input_size - new_w - pad_left
    pad_bottom = input_size - new_h - pad_top

    img_padded = cv2.copyMakeBorder(
        img_resized, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=(PAD_VALUE, PAD_VALUE, PAD_VALUE)
    )

    # rescale → float32 → CHW → batch
    tensor = img_padded.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))  # HWC → CHW
    tensor = np.expand_dims(tensor, axis=0)    # → [1, 3, H, W]

    meta = {
        "W_orig": W_orig,
        "H_orig": H_orig,
        "scale": scale,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "input_size": input_size,
    }
    return tensor, meta


# ============================================================
# 后处理: NMS 变体
# ============================================================


def nms_greedy(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """贪心 NMS，返回保留的索引"""
    if len(boxes_xyxy) == 0:
        return np.array([], dtype=int)

    x1, y1, x2, y2 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-8)
        remaining = np.where(iou <= iou_threshold)[0]
        order = order[remaining + 1]

    return np.array(keep, dtype=int)


def nms_soft(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
    sigma: float = SOFT_NMS_SIGMA,
    score_threshold: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Soft-NMS (Gaussian decay)。
    不直接删除高 IoU 框，而是用高斯衰减降低其 score。
    保留所有 score > score_threshold 的框。

    Returns:
        keep_indices: 保留的索引
        new_scores: 衰减后的 score
    """
    if len(boxes_xyxy) == 0:
        return np.array([], dtype=int), np.array([], dtype=np.float32)

    N = len(boxes_xyxy)
    # 工作副本
    boxes = boxes_xyxy.copy().astype(np.float64)
    sc = scores.copy().astype(np.float64)
    indices = np.arange(N)

    keep = []
    keep_scores = []

    while len(sc) > 0:
        max_idx = sc.argmax()
        max_score = sc[max_idx]

        if max_score < score_threshold:
            break

        keep.append(indices[max_idx])
        keep_scores.append(max_score)

        # 计算当前最高分框与其余框的 IoU
        cur_box = boxes[max_idx]
        xx1 = np.maximum(cur_box[0], boxes[:, 0])
        yy1 = np.maximum(cur_box[1], boxes[:, 1])
        xx2 = np.minimum(cur_box[2], boxes[:, 2])
        yy2 = np.minimum(cur_box[3], boxes[:, 3])

        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_cur = (cur_box[2] - cur_box[0]) * (cur_box[3] - cur_box[1])
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iou = inter / (area_cur + areas - inter + 1e-8)

        # Gaussian decay
        decay = np.exp(-(iou ** 2) / sigma)
        sc *= decay

        # 移除当前框
        mask = np.ones(len(sc), dtype=bool)
        mask[max_idx] = False
        boxes = boxes[mask]
        sc = sc[mask]
        indices = indices[mask]

    return np.array(keep, dtype=int), np.array(keep_scores, dtype=np.float32)


# ============================================================
# 后处理: 主函数
# ============================================================


def postprocess(
    output: np.ndarray,
    meta: dict,
    score_threshold: float = SCORE_THRESHOLD,
    nms_iou_threshold: float = NMS_IOU_THRESHOLD,
    expand_ratio: float = BBOX_EXPAND_RATIO,
    nms_mode: str = "greedy",
) -> tuple[list[list[float]], list[float]]:
    """
    模型输出 → 归一化 xyxy bbox 列表

    Args:
        output: [1, 5, N] — [xc, yc, w, h, score]
        meta: 预处理时的反变换参数 (含 input_size)
        score_threshold: 置信度过滤阈值
        nms_iou_threshold: NMS IoU 阈值
        expand_ratio: bbox 外扩比例
        nms_mode: "greedy" 或 "soft"

    Returns:
        bboxes: [[x1, y1, x2, y2], ...] 归一化到 [0, 1]
        scores: [score1, score2, ...]
    """
    input_size = meta.get("input_size", INPUT_SIZE)

    # [1, 5, N] → [N, 5]
    preds = output[0].T

    xc, yc, w, h, scores = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3], preds[:, 4]

    # score 过滤
    mask = scores >= score_threshold
    if not mask.any():
        return [], []

    xc, yc, w, h, scores = xc[mask], yc[mask], w[mask], h[mask], scores[mask]

    # xywh → xyxy（input_size 空间）
    x1 = xc - w / 2
    y1 = yc - h / 2
    x2 = xc + w / 2
    y2 = yc + h / 2
    boxes_px = np.stack([x1, y1, x2, y2], axis=1)

    # NMS
    if nms_mode == "soft":
        keep, scores = nms_soft(boxes_px, scores, nms_iou_threshold)
    else:
        keep = nms_greedy(boxes_px, scores, nms_iou_threshold)
        scores = scores[keep] if len(keep) > 0 else scores[:0]

    if len(keep) == 0:
        return [], []

    boxes_px = boxes_px[keep]

    # 外扩
    bw = boxes_px[:, 2] - boxes_px[:, 0]
    bh = boxes_px[:, 3] - boxes_px[:, 1]
    expand_w = bw * expand_ratio / 2
    expand_h = bh * expand_ratio / 2
    boxes_px[:, 0] -= expand_w
    boxes_px[:, 1] -= expand_h
    boxes_px[:, 2] += expand_w
    boxes_px[:, 3] += expand_h

    # clip 到 input_size 有效区域
    boxes_px = np.clip(boxes_px, 0, input_size)

    # 反变换：input_size → 原图像素坐标
    scale = meta["scale"]
    pad_x = meta["pad_x"]
    pad_y = meta["pad_y"]
    W_orig = meta["W_orig"]
    H_orig = meta["H_orig"]

    boxes_orig = np.empty_like(boxes_px)
    boxes_orig[:, 0] = (boxes_px[:, 0] - pad_x) / scale
    boxes_orig[:, 1] = (boxes_px[:, 1] - pad_y) / scale
    boxes_orig[:, 2] = (boxes_px[:, 2] - pad_x) / scale
    boxes_orig[:, 3] = (boxes_px[:, 3] - pad_y) / scale

    # 归一化到 [0, 1]
    boxes_norm = np.empty_like(boxes_orig)
    boxes_norm[:, 0] = boxes_orig[:, 0] / W_orig
    boxes_norm[:, 1] = boxes_orig[:, 1] / H_orig
    boxes_norm[:, 2] = boxes_orig[:, 2] / W_orig
    boxes_norm[:, 3] = boxes_orig[:, 3] / H_orig

    # clip 到 [0, 1]
    boxes_norm = np.clip(boxes_norm, 0.0, 1.0)

    # 转为 Python list，保留 4 位小数
    bboxes_out = [[round(float(c), 4) for c in box] for box in boxes_norm]
    scores_out = [round(float(s), 4) for s in scores]

    return bboxes_out, scores_out


# ============================================================
# 多尺度推理融合
# ============================================================


def merge_boxes_multi_scale(
    all_boxes: list[list[list[float]]],
    all_scores: list[list[float]],
    nms_iou_threshold: float = NMS_IOU_THRESHOLD,
    nms_mode: str = "greedy",
) -> tuple[list[list[float]], list[float]]:
    """
    合并多个尺度的归一化 xyxy bbox 结果，做最终 NMS 去重。

    Args:
        all_boxes: 各尺度的 bboxes 列表 (归一化 [0,1])
        all_scores: 各尺度的 scores 列表
        nms_iou_threshold: 最终 NMS IoU 阈值
        nms_mode: "greedy" 或 "soft"

    Returns:
        merged bboxes, merged scores
    """
    # 拼接
    merged_b = []
    merged_s = []
    for boxes, scores in zip(all_boxes, all_scores):
        merged_b.extend(boxes)
        merged_s.extend(scores)

    if not merged_b:
        return [], []

    boxes_arr = np.array(merged_b, dtype=np.float64)
    scores_arr = np.array(merged_s, dtype=np.float64)

    # 最终 NMS（在归一化空间做）
    if nms_mode == "soft":
        keep, new_scores = nms_soft(boxes_arr, scores_arr, nms_iou_threshold)
        scores_arr = new_scores
    else:
        keep = nms_greedy(boxes_arr, scores_arr, nms_iou_threshold)
        scores_arr = scores_arr[keep] if len(keep) > 0 else scores_arr[:0]

    if len(keep) == 0:
        return [], []

    boxes_arr = boxes_arr[keep]
    bboxes_out = [[round(float(c), 4) for c in box] for box in boxes_arr]
    scores_out = [round(float(s), 4) for s in scores_arr]
    return bboxes_out, scores_out


# ============================================================
# 推理 Session
# ============================================================


def create_session(model_path: str, device: str = "cpu") -> ort.InferenceSession:
    """创建 ORT 推理 session"""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if device == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    session = ort.InferenceSession(model_path, opts, providers=providers)
    input_name = session.get_inputs()[0].name

    # 预热 (用默认 640 尺寸)
    dummy = np.random.rand(1, 3, INPUT_SIZE, INPUT_SIZE).astype(np.float32)
    session.run(None, {input_name: dummy})
    logging.info(f"ORT session 已创建并预热 (providers={session.get_providers()})")

    return session


def infer(session: ort.InferenceSession, tensor: np.ndarray) -> np.ndarray:
    """单张推理，返回 [1, 5, N]"""
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: tensor})
    return outputs[0]


# ============================================================
# 下载 (含重试 + 分类计数)
# ============================================================


async def download_image(
    session: aiohttp.ClientSession,
    url: str,
    counters: Counters,
    latency: LatencyTracker,
    max_retries: int = DOWNLOAD_MAX_RETRIES,
) -> bytes | None:
    """
    下载单张图，返回 bytes；失败返回 None。
    支持指数退避重试，分类记录错误类型。
    """
    last_err = None
    for attempt in range(1 + max_retries):
        if attempt > 0:
            delay = 0.5 * (2 ** (attempt - 1))  # 0.5s, 1s, 2s, ...
            await asyncio.sleep(delay)

        t0 = time.perf_counter()
        try:
            async with session.get(url) as resp:
                if resp.status != 200:
                    counters.dl_http_err += 1
                    logging.warning(f"HTTP {resp.status}: {url} (attempt {attempt+1})")
                    last_err = f"http_{resp.status}"
                    continue  # 可重试
                data = await resp.read()
                dt = (time.perf_counter() - t0) * 1000
                latency.record("download", dt)
                counters.dl_ok += 1
                return data
        except asyncio.TimeoutError:
            counters.dl_timeout += 1
            logging.warning(f"下载超时: {url} (attempt {attempt+1})")
            last_err = "timeout"
        except Exception as e:
            counters.dl_other_err += 1
            logging.warning(f"下载失败 [{type(e).__name__}]: {url} (attempt {attempt+1})")
            last_err = type(e).__name__

    logging.warning(f"下载最终失败 [{last_err}] (重试{max_retries}次): {url}")
    return None


async def download_worker(
    http_session: aiohttp.ClientSession,
    url_queue: asyncio.Queue,
    data_queue: asyncio.Queue,
    semaphore: asyncio.Semaphore,
    counters: Counters,
    latency: LatencyTracker,
    max_retries: int,
    shutdown_event: asyncio.Event,
):
    """下载协程：从 url_queue 取 URL，下载后放入 data_queue"""
    while True:
        if shutdown_event.is_set():
            break
        url = await url_queue.get()
        if url is None:  # 毒丸信号
            url_queue.task_done()
            break

        async with semaphore:
            img_bytes = await download_image(
                http_session, url, counters, latency, max_retries
            )

        await data_queue.put((url, img_bytes))
        url_queue.task_done()


# ============================================================
# 主流程
# ============================================================


def decode_image(img_bytes: bytes) -> np.ndarray | None:
    """bytes → BGR ndarray，失败返回 None"""
    buf = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img  # 可能是 None（损坏图片）


def load_completed_urls(output_path: str) -> set[str]:
    """从已有 JSONL 加载已完成的 URL 集合"""
    completed = set()
    if not os.path.exists(output_path):
        return completed
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                completed.add(record["url"])
            except (json.JSONDecodeError, KeyError):
                continue
    logging.info(f"从 {output_path} 加载了 {len(completed)} 条已完成记录")
    return completed


def load_urls(urls_path: str, completed: set[str]) -> list[str]:
    """加载 URL 列表，跳过已完成的"""
    urls = []
    total = 0
    with open(urls_path, "r", encoding="utf-8") as f:
        for line in f:
            url = line.strip()
            if not url:
                continue
            total += 1
            if url not in completed:
                urls.append(url)
    skipped = total - len(urls)
    logging.info(f"URL 总数: {total}, 已完成跳过: {skipped}, 待处理: {len(urls)}")
    return urls


def emit_status_report(
    counters: Counters,
    latency: LatencyTracker,
    total_urls: int,
    data_queue_size: int,
):
    """输出全面的状态报告"""
    elapsed = counters.elapsed()
    rate = counters.rate()
    pct = counters.processed / total_urls * 100 if total_urls > 0 else 0

    # ETA
    remaining = total_urls - counters.processed
    eta_s = remaining / rate if rate > 0 else float("inf")
    if eta_s < 3600:
        eta_str = f"{eta_s:.0f}s"
    elif eta_s < 86400:
        eta_str = f"{eta_s/3600:.1f}h"
    else:
        eta_str = f"{eta_s/86400:.1f}d"

    report = (
        f"\n{'='*65}\n"
        f"  进度: {counters.processed}/{total_urls} ({pct:.1f}%)  "
        f"速度: {rate:.1f} img/s  ETA: {eta_str}\n"
        f"  检测到水印: {counters.detected}  "
        f"({counters.detected/max(counters.processed,1)*100:.1f}%)\n"
        f"  下载统计: ok={counters.dl_ok}  http_err={counters.dl_http_err}  "
        f"timeout={counters.dl_timeout}  other={counters.dl_other_err}\n"
        f"  处理错误: decode={counters.decode_err}  infer={counters.infer_err}\n"
        f"  队列深度: data_queue={data_queue_size}\n"
        f"  耗时: {elapsed:.0f}s\n"
        f"  延迟 (最近{LATENCY_WINDOW}张, ms):\n"
        f"{latency.summary()}\n"
        f"{'='*65}"
    )
    logging.info(report)


async def run(args):
    """主运行函数"""
    # 加载已完成记录（断点续跑）
    completed = load_completed_urls(args.output)

    # 加载 URL 列表
    urls = load_urls(args.urls, completed)
    if not urls:
        logging.info("所有 URL 已处理完成，无需操作")
        return

    # 创建推理 session
    session = create_session(args.model, args.device)

    # 打开输出文件（append 模式）
    result_file = open(args.output, "a", encoding="utf-8")
    error_file = open(args.error_log, "a", encoding="utf-8")

    # 监控
    counters = Counters()
    latency = LatencyTracker()

    # Graceful shutdown
    shutdown_event = asyncio.Event()

    def _signal_handler():
        if not shutdown_event.is_set():
            logging.warning("收到中断信号，正在安全退出 (等待当前任务完成)...")
            shutdown_event.set()

    # 注册信号 (Windows 只支持 SIGINT)
    loop = asyncio.get_running_loop()
    if sys.platform != "win32":
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, _signal_handler)
    else:
        # Windows: 通过 signal module 注册 SIGINT
        signal.signal(signal.SIGINT, lambda s, f: _signal_handler())

    # 推理参数
    nms_mode = args.nms_mode
    score_threshold = args.score_threshold
    nms_iou_threshold = args.nms_iou_threshold
    expand_ratio = args.expand_ratio
    multiscale = args.multiscale
    ms_sizes = MULTISCALE_SIZES if multiscale else [INPUT_SIZE]

    if multiscale:
        logging.info(f"多尺度推理已启用: sizes={ms_sizes}")
    if nms_mode == "soft":
        logging.info(f"Soft-NMS 已启用 (sigma={SOFT_NMS_SIGMA})")

    # 队列与并发控制
    concurrency = args.concurrency
    url_queue: asyncio.Queue[str | None] = asyncio.Queue()
    data_queue: asyncio.Queue[tuple[str, bytes | None]] = asyncio.Queue(maxsize=QUEUE_MAXSIZE)
    semaphore = asyncio.Semaphore(concurrency)

    # 启动下载协程
    num_workers = min(concurrency, len(urls))
    connector = aiohttp.TCPConnector(limit=concurrency, limit_per_host=32)
    async with aiohttp.ClientSession(timeout=DOWNLOAD_TIMEOUT, connector=connector) as http_session:
        # 填充 URL 队列 + 毒丸信号
        for url in urls:
            await url_queue.put(url)
        for _ in range(num_workers):
            await url_queue.put(None)

        workers = [
            asyncio.create_task(
                download_worker(
                    http_session, url_queue, data_queue, semaphore,
                    counters, latency, args.max_retries, shutdown_event,
                )
            )
            for _ in range(num_workers)
        ]

        # 推理消费者（主协程）
        finished_workers = 0
        while not shutdown_event.is_set() and (finished_workers < num_workers or not data_queue.empty()):
            try:
                url, img_bytes = await asyncio.wait_for(data_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                finished_workers = sum(1 for w in workers if w.done())
                continue

            # 处理单张图
            t_total_start = time.perf_counter()
            try:
                if img_bytes is None:
                    error_file.write(f"{url}\tdownload_failed\n")
                    continue

                # decode
                t0 = time.perf_counter()
                img = decode_image(img_bytes)
                latency.record("decode", (time.perf_counter() - t0) * 1000)

                if img is None:
                    error_file.write(f"{url}\tdecode_failed\n")
                    counters.decode_err += 1
                    continue

                if multiscale:
                    # 多尺度推理
                    all_boxes = []
                    all_scores = []
                    t_pre_total = 0.0
                    t_inf_total = 0.0
                    t_post_total = 0.0
                    for sz in ms_sizes:
                        t0 = time.perf_counter()
                        tensor, meta = preprocess(img, input_size=sz)
                        t_pre_total += (time.perf_counter() - t0) * 1000

                        t0 = time.perf_counter()
                        output = infer(session, tensor)
                        t_inf_total += (time.perf_counter() - t0) * 1000

                        t0 = time.perf_counter()
                        bboxes, scores = postprocess(
                            output, meta, score_threshold, nms_iou_threshold,
                            expand_ratio, nms_mode,
                        )
                        t_post_total += (time.perf_counter() - t0) * 1000

                        all_boxes.append(bboxes)
                        all_scores.append(scores)

                    # 记录全部尺度的累计延迟
                    latency.record("preprocess", t_pre_total)
                    latency.record("infer", t_inf_total)
                    latency.record("postprocess", t_post_total)

                    # 融合
                    bboxes, scores = merge_boxes_multi_scale(
                        all_boxes, all_scores, nms_iou_threshold, nms_mode,
                    )
                else:
                    # 单尺度推理
                    t0 = time.perf_counter()
                    tensor, meta = preprocess(img)
                    latency.record("preprocess", (time.perf_counter() - t0) * 1000)

                    t0 = time.perf_counter()
                    output = infer(session, tensor)
                    latency.record("infer", (time.perf_counter() - t0) * 1000)

                    t0 = time.perf_counter()
                    bboxes, scores = postprocess(
                        output, meta, score_threshold, nms_iou_threshold,
                        expand_ratio, nms_mode,
                    )
                    latency.record("postprocess", (time.perf_counter() - t0) * 1000)

                record = {
                    "url": url,
                    "has_watermark": len(bboxes) > 0,
                    "bboxes": bboxes,
                    "scores": scores,
                }
                result_file.write(json.dumps(record, ensure_ascii=False) + "\n")

                counters.processed += 1
                if bboxes:
                    counters.detected += 1

                latency.record("total", (time.perf_counter() - t_total_start) * 1000)

                # 定期 flush + 状态报告
                if counters.processed % FLUSH_INTERVAL == 0:
                    result_file.flush()
                    error_file.flush()
                    emit_status_report(counters, latency, len(urls), data_queue.qsize())

            except Exception as e:
                error_file.write(f"{url}\t{type(e).__name__}\t{e}\n")
                counters.infer_err += 1

        # Graceful shutdown: 清空剩余队列中的信号
        if shutdown_event.is_set():
            logging.info("正在清理队列...")
            # 放入足够的 None 让 workers 退出
            for _ in range(num_workers):
                try:
                    url_queue.put_nowait(None)
                except asyncio.QueueFull:
                    pass

        # 等待所有 workers 完成
        await asyncio.gather(*workers, return_exceptions=True)

    # 最终 flush
    result_file.flush()
    error_file.flush()
    result_file.close()
    error_file.close()

    # 最终报告
    emit_status_report(counters, latency, len(urls), 0)

    elapsed = counters.elapsed()
    if shutdown_event.is_set():
        logging.info(f"安全退出完成 (已处理 {counters.processed}/{len(urls)})")
    else:
        logging.info(f"全部完成! 处理 {counters.processed}/{len(urls)}, 耗时 {elapsed:.1f}s")


# ============================================================
# CLI
# ============================================================


def main():
    parser = argparse.ArgumentParser(description="海量 URL 图像水印检测 (v2)")
    parser.add_argument("--urls", required=True, help="URL 列表文件（每行一个 URL）")
    parser.add_argument("--output", default="results.jsonl", help="输出 JSONL 文件路径")
    parser.add_argument("--error-log", default="errors.log", help="错误日志路径")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="ONNX 模型路径")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="推理设备")
    parser.add_argument("--concurrency", type=int, default=DOWNLOAD_CONCURRENCY, help="下载并发数")
    parser.add_argument("--max-retries", type=int, default=DOWNLOAD_MAX_RETRIES, help="下载最大重试次数")

    # 准确度参数
    parser.add_argument("--score-threshold", type=float, default=SCORE_THRESHOLD, help="置信度阈值 (default: 0.25)")
    parser.add_argument("--nms-iou-threshold", type=float, default=NMS_IOU_THRESHOLD, help="NMS IoU 阈值 (default: 0.45)")
    parser.add_argument("--expand-ratio", type=float, default=BBOX_EXPAND_RATIO, help="bbox 外扩比例 (default: 0.15)")
    parser.add_argument("--nms-mode", default="greedy", choices=["greedy", "soft"], help="NMS 模式: greedy 或 soft (default: greedy)")
    parser.add_argument("--multiscale", action="store_true", help="启用多尺度推理 (640+960, 吞吐降约50%%)")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
