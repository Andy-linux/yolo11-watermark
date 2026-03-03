"""
阶段0：模型验证脚本
- 检查输出 shape
- 检查 score 值域（判断 sigmoid 与否）
- 检查输入/输出节点信息
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODEL_PATH = Path(__file__).resolve().parents[2] / "model" / "model.onnx"

# 1. 加载模型，打印输入输出信息
print("=" * 60)
print("加载模型:", MODEL_PATH)
sess = ort.InferenceSession(str(MODEL_PATH))

print("\n--- 输入节点 ---")
for inp in sess.get_inputs():
    print(f"  name={inp.name}, shape={inp.shape}, dtype={inp.type}")

print("\n--- 输出节点 ---")
for out in sess.get_outputs():
    print(f"  name={out.name}, shape={out.shape}, dtype={out.type}")

# 2. 用假数据跑一次推理，确认实际输出 shape
print("\n" + "=" * 60)
print("用 640x640 假图跑推理...")

# 模拟预处理后的输入: [1, 3, 640, 640] float32, 值域 [0, 1]
dummy_input = np.random.rand(1, 3, 640, 640).astype(np.float32)
input_name = sess.get_inputs()[0].name
outputs = sess.run(None, {input_name: dummy_input})

print(f"\n输出数量: {len(outputs)}")
for i, out in enumerate(outputs):
    arr = np.array(out)
    print(f"  output[{i}]: shape={arr.shape}, dtype={arr.dtype}")
    print(f"    min={arr.min():.6f}, max={arr.max():.6f}, mean={arr.mean():.6f}")

# 3. 分析 score 列
print("\n" + "=" * 60)
print("分析 score 列...")

out0 = np.array(outputs[0])  # 预期 [1, 5, N]
if out0.ndim == 3 and out0.shape[1] == 5:
    scores = out0[0, 4, :]  # 第5行是 score
    print(f"  score 列 shape: {scores.shape}")
    print(f"  score min={scores.min():.6f}, max={scores.max():.6f}")
    print(f"  score mean={scores.mean():.6f}, std={scores.std():.6f}")
    print(f"  score > 0 的数量: {(scores > 0).sum()}")
    print(f"  score > 0.25 的数量: {(scores > 0.25).sum()}")
    print(f"  score > 0.5 的数量: {(scores > 0.5).sum()}")
    
    if scores.min() < 0 or scores.max() > 1.0:
        print("\n  >>> 判断: score 可能是 raw logits（未过 sigmoid），需要手动 sigmoid")
    else:
        print("\n  >>> 判断: score 已在 [0,1] 范围，大概率已过 sigmoid")
    
    # 看坐标列的值域
    xc = out0[0, 0, :]
    yc = out0[0, 1, :]
    w = out0[0, 2, :]
    h = out0[0, 3, :]
    print(f"\n  xc: min={xc.min():.2f}, max={xc.max():.2f}")
    print(f"  yc: min={yc.min():.2f}, max={yc.max():.2f}")
    print(f"  w:  min={w.min():.2f}, max={w.max():.2f}")
    print(f"  h:  min={h.min():.2f}, max={h.max():.2f}")
    
    if xc.max() > 1.0 or yc.max() > 1.0:
        print("\n  >>> 判断: 坐标是 640x640 像素空间（非归一化）")
    else:
        print("\n  >>> 判断: 坐标可能已归一化到 [0,1]")
else:
    print(f"  输出 shape 不符合预期 [B,5,N]: {out0.shape}")
    print("  需要进一步分析...")

print("\n" + "=" * 60)
print("验证完成")
