"""
阶段4：本地测试 — 验证预处理/推理/后处理/坐标反变换正确性
用本地 WebP 文件测试，不走网络
"""
import sys
from pathlib import Path

import cv2


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_MODEL_PATH = ROOT_DIR / "model" / "model.onnx"
DEFAULT_TEST_IMAGES = [
    ROOT_DIR / "tools" / "watermark" / "test_images" / "test_watermark.webp",
    ROOT_DIR / "tools" / "watermark" / "test_images" / "test_clean.webp",
]

# 复用主程序的模块
from watermark_detect import preprocess, postprocess, create_session, infer


def test_local_image(image_path: str, model_path: str = str(DEFAULT_MODEL_PATH)):
    image_path = str(Path(image_path))
    print(f"\n{'='*60}")
    print(f"测试图像: {image_path}")

    # 1. 读取
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        print("  [错误] 无法读取图像")
        return
    H, W = img_bgr.shape[:2]
    print(f"  原图尺寸: {W}x{H} (WxH)")

    # 2. 预处理
    tensor, meta = preprocess(img_bgr)
    print(f"  预处理后 tensor shape: {tensor.shape}")
    print(f"  meta: scale={meta['scale']:.4f}, pad_x={meta['pad_x']:.1f}, pad_y={meta['pad_y']:.1f}")

    # 3. 推理
    session = create_session(model_path, "cpu")
    output = infer(session, tensor)
    print(f"  模型输出 shape: {output.shape}")

    # 看 score 分布
    scores_all = output[0, 4, :]
    top_k = 10
    top_indices = scores_all.argsort()[::-1][:top_k]
    print(f"  Top-{top_k} scores: {[f'{scores_all[i]:.4f}' for i in top_indices]}")

    # 4. 后处理
    bboxes, scores = postprocess(output, meta)
    print(f"  检测到 {len(bboxes)} 个水印框")

    if bboxes:
        for i, (box, score) in enumerate(zip(bboxes, scores)):
            print(f"    框 {i}: xyxy_norm={box}, score={score}")
            # 还原到像素坐标验证
            x1_px = box[0] * W
            y1_px = box[1] * H
            x2_px = box[2] * W
            y2_px = box[3] * H
            print(f"           xyxy_pixel=[{x1_px:.1f}, {y1_px:.1f}, {x2_px:.1f}, {y2_px:.1f}]")

        # 5. 可视化：画框保存
        vis = img_bgr.copy()
        for box, score in zip(bboxes, scores):
            x1 = int(box[0] * W)
            y1 = int(box[1] * H)
            x2 = int(box[2] * W)
            y2 = int(box[3] * H)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(vis, f"{score:.2f}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        out_path = str(Path(image_path).with_suffix("")) + "_detected.jpg"
        cv2.imwrite(out_path, vis)
        print(f"  可视化已保存: {out_path}")
    else:
        print("  未检测到水印")


if __name__ == "__main__":
    images = sys.argv[1:] if len(sys.argv) > 1 else [str(path) for path in DEFAULT_TEST_IMAGES]
    for img_path in images:
        test_local_image(img_path)
