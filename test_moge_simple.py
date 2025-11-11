#!/usr/bin/env python3
"""
MoGe 本地模型简单测试
====================================
只测试：加载本地模型 + 对指定图片生成深度图

使用方法：
    python test_moge_simple.py --model_path /path/to/model.pt --image data/hj_chunk/images/DJI_20241010110255_0225_V.JPG
"""

import os
import sys
import time
import argparse
import torch
import numpy as np
import cv2

# 解析命令行参数
parser = argparse.ArgumentParser(description='MoGe 本地模型测试')
parser.add_argument(
    '--model_path',
    type=str,
    required=True,
    help='本地模型路径 (.pt 文件或模型目录)'
)
parser.add_argument(
    '--image',
    type=str,
    default='data/hj_chunk/images/DJI_20241010110255_0225_V.JPG',
    help='测试图像路径'
)
parser.add_argument(
    '--output',
    type=str,
    default='test_moge_output.png',
    help='输出深度图路径'
)
parser.add_argument(
    '--device',
    type=str,
    default='cuda' if torch.cuda.is_available() else 'cpu',
    choices=['cuda', 'cpu'],
    help='计算设备'
)
args = parser.parse_args()

print("=" * 80)
print("MoGe 本地模型测试")
print("=" * 80)
print()
print("配置:")
print(f"  模型路径: {args.model_path}")
print(f"  测试图像: {args.image}")
print(f"  输出路径: {args.output}")
print(f"  设备: {args.device}")
print()

# ============================================================================
# 1. 导入 MoGe
# ============================================================================
print("[1/6] 导入 MoGe 库...")
try:
    from moge.model.v2 import MoGeModel
    print("✅ MoGe 库导入成功")
except ImportError as e:
    print(f"❌ MoGe 库导入失败: {e}")
    print("请安装: pip install git+https://github.com/microsoft/MoGe.git")
    sys.exit(1)

# ============================================================================
# 2. 检查文件
# ============================================================================
print()
print("[2/6] 检查文件...")

if not os.path.exists(args.model_path):
    print(f"❌ 模型文件不存在: {args.model_path}")
    sys.exit(1)
print(f"✅ 模型文件存在: {args.model_path}")

if not os.path.exists(args.image):
    print(f"❌ 测试图像不存在: {args.image}")
    sys.exit(1)
print(f"✅ 测试图像存在: {args.image}")

# ============================================================================
# 3. 加载模型
# ============================================================================
print()
print("[3/6] 加载模型...")
device = torch.device(args.device)

try:
    start_time = time.time()
    
    # 直接从本地路径加载模型
    print(f"   正在从本地加载模型: {args.model_path}")
    model = MoGeModel.from_pretrained(args.model_path)
    model = model.to(device).eval()
    
    load_time = time.time() - start_time
    print(f"✅ 模型加载成功（耗时 {load_time:.2f} 秒）")
    
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    print("\n提示:")
    print("  - 确保模型路径是一个完整的模型目录")
    print("  - 目录应包含: config.json, model files 等")
    print(f"  - 你提供的路径: {args.model_path}")
    print("\n完整错误堆栈:")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ============================================================================
# 4. 加载图像
# ============================================================================
print()
print("[4/6] 加载图像...")

try:
    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise ValueError(f"无法读取图像: {args.image}")
    
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    H, W = image_rgb.shape[:2]
    
    print(f"✅ 图像加载成功")
    print(f"   尺寸: {W} x {H}")
    print(f"   格式: RGB")
    
except Exception as e:
    print(f"❌ 图像加载失败: {e}")
    sys.exit(1)

# ============================================================================
# 5. 准备输入并推理
# ============================================================================
print()
print("[5/6] MoGe 深度推理...")

try:
    # 转换为 tensor (3, H, W) [0, 1]
    input_tensor = torch.tensor(
        image_rgb / 255.0,
        dtype=torch.float32,
        device=device
    ).permute(2, 0, 1)  # (H, W, 3) -> (3, H, W)
    
    print(f"   输入张量: {input_tensor.shape}")
    print(f"   值范围: [{input_tensor.min():.3f}, {input_tensor.max():.3f}]")
    
    # 推理
    start_time = time.time()
    with torch.no_grad():
        output = model.infer(input_tensor)
    infer_time = time.time() - start_time
    
    print(f"✅ 推理完成（耗时 {infer_time:.2f} 秒）")
    
    # 提取深度图
    depth = output['depth']
    if isinstance(depth, torch.Tensor):
        depth_np = depth.cpu().numpy()
    else:
        depth_np = depth
    
    # 确保是 2D
    if depth_np.ndim == 3:
        depth_np = depth_np.squeeze()
    
    print(f"   深度图形状: {depth_np.shape}")
    print(f"   深度范围: [{depth_np.min():.4f}, {depth_np.max():.4f}]")
    print(f"   深度均值: {depth_np.mean():.4f}")
    
except Exception as e:
    print(f"❌ 推理失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ============================================================================
# 6. 保存结果
# ============================================================================
print()
print("[6/6] 保存深度图...")

try:
    # 归一化到 [0, 255]
    depth_normalized = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)
    depth_vis = (depth_normalized * 255).astype(np.uint8)
    
    # 应用颜色映射
    depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
    
    # 保存
    cv2.imwrite(args.output, depth_colored)
    print(f"✅ 深度图已保存: {args.output}")
    
    # 如果需要，也保存原始深度值
    depth_raw_path = args.output.replace('.png', '_raw.npy')
    np.save(depth_raw_path, depth_np)
    print(f"✅ 原始深度已保存: {depth_raw_path}")
    
except Exception as e:
    print(f"❌ 保存失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ============================================================================
# 完成
# ============================================================================
print()
print("=" * 80)
print("测试完成！")
print("=" * 80)
print()
print("结果:")
print(f"  ✅ 彩色深度图: {args.output}")
print(f"  ✅ 原始深度值: {depth_raw_path}")
print()
print("性能:")
print(f"  模型加载时间: {load_time:.2f} 秒")
print(f"  推理时间: {infer_time:.2f} 秒")
print()
print("深度统计:")
print(f"  最小值: {depth_np.min():.4f}")
print(f"  最大值: {depth_np.max():.4f}")
print(f"  平均值: {depth_np.mean():.4f}")
print(f"  标准差: {depth_np.std():.4f}")
print()
print("=" * 80)
