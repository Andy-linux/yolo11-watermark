# yolo11-watermark

主线工程按「水印批量检测」组织，辅助抓取与测试工具统一放到 `tools/`。

## 主线入口

- `watermark_detect.py`: YOLO11 ONNX 的批量 URL 水印检测主脚本（生产主线）
- `model/`: 模型目录（默认读取 `model/model.onnx`）
- `input/`: 主线输入目录（建议放 URL 列表）

快速运行示例：

```bash
python watermark_detect.py --urls input/urls.txt --output results.jsonl --device cuda
```

## 辅助工具

- `tools/watermark/verify_model.py`: 模型输出结构和 score 值域验证
- `tools/watermark/test_local.py`: 本地图片推理与可视化验证
- `tools/watermark/test_images/`: 本地测试图片

- `tools/gallery/scripts/stress_test_playwright_gallery.py`: Playwright 版频道采样/补齐脚本
- `tools/gallery/scripts/stress_test_gallery.py`: aiohttp 版频道采样脚本
- `tools/gallery/input/`: 辅助测试 URL 列表
- `tools/gallery/output/`: 下载的频道图片与测试输出
- `tools/gallery/audit/`: 频道审计结果文件

## 文档

- `docs/watermark_deployment_3_options.md`: 部署方案说明
- `docs/research/`: 调研问答与原始研究记录
