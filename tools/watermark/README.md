# Watermark Local Tools

主线检测脚本的本地验证辅助工具。

- `verify_model.py`: 快速检查 ONNX 输入输出和 score 值域
- `test_local.py`: 本地图像推理、坐标与可视化验证
- `test_images/`: 本地测试图片

示例：

```bash
python tools/watermark/verify_model.py
python tools/watermark/test_local.py
```
