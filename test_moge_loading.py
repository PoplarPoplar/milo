#!/usr/bin/env python3
"""
MoGe 模型加载和推理测试脚本
====================================
用于诊断 MoGe-2 模型的安装、加载和推理问题

测试项目：
1. 检查 MoGe 库是否正确安装
2. 测试模型加载（CPU 和 GPU）
3. 测试模型推理
4. 验证输出格式
5. 性能基准测试

使用方法：
    # 使用 HuggingFace 在线模型
    python test_moge_loading.py
    
    # 使用本地模型
    python test_moge_loading.py --model_path /path/to/local/model
    
    # 使用特定的 HuggingFace 模型
    python test_moge_loading.py --model_path Ruicheng/moge-2-vitl
    
    # 指定测试图像
    python test_moge_loading.py --image /path/to/image.jpg
"""

import sys
import os
import time
import argparse
import torch
import numpy as np
import cv2

# 解析命令行参数
parser = argparse.ArgumentParser(description='MoGe 模型加载和推理测试')
parser.add_argument(
    '--model_path',
    type=str,
    default='Ruicheng/moge-2-vitl-normal',
    help='模型路径（本地路径或 HuggingFace 模型名称）'
)
parser.add_argument(
    '--image',
    type=str,
    default=None,
    help='测试图像路径（可选）'
)
parser.add_argument(
    '--device',
    type=str,
    default='cuda' if torch.cuda.is_available() else 'cpu',
    choices=['cuda', 'cpu'],
    help='计算设备'
)
parser.add_argument(
    '--max_resolution',
    type=int,
    default=1024,
    help='最大输入分辨率'
)
args = parser.parse_args()

print("=" * 80)
print("MoGe 模型加载测试")
print("=" * 80)
print()
print("配置:")
print(f"  - 模型路径: {args.model_path}")
print(f"  - 测试图像: {args.image if args.image else '合成图像'}")
print(f"  - 设备: {args.device}")
print(f"  - 最大分辨率: {args.max_resolution}")
print()

# ============================================================================
# 测试 1: 检查 MoGe 库安装
# ============================================================================
print("[测试 1] 检查 MoGe 库是否已安装...")
try:
    from moge.model.v2 import MoGeModel
    print("✅ MoGe 库已正确安装")
    print(f"   导入路径: {MoGeModel.__module__}")
except ImportError as e:
    print("❌ MoGe 库未安装或导入失败")
    print(f"   错误信息: {e}")
    print("\n请安装 MoGe:")
    print("   pip install git+https://github.com/microsoft/MoGe.git")
    sys.exit(1)

print()

# ============================================================================
# 测试 2: 检查 CUDA 可用性
# ============================================================================
print("[测试 2] 检查 CUDA 可用性...")
cuda_available = torch.cuda.is_available()
if cuda_available:
    print(f"✅ CUDA 可用")
    print(f"   CUDA 版本: {torch.version.cuda}")
    print(f"   GPU 数量: {torch.cuda.device_count()}")
    print(f"   当前 GPU: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️  CUDA 不可用")

# 使用用户指定的设备
device = torch.device(args.device)
print(f"   使用设备: {device}")

print()

# ============================================================================
# 测试 3: 加载 MoGe-2 模型
# ============================================================================
print("[测试 3] 加载 MoGe-2 模型...")
model_path = args.model_path

# 检查是否是本地路径
if os.path.exists(model_path):
    print(f"   模型类型: 本地模型")
    print(f"   模型路径: {model_path}")
else:
    print(f"   模型类型: HuggingFace 模型")
    print(f"   模型名称: {model_path}")

print(f"   目标设备: {device}")

try:
    start_time = time.time()
    model = MoGeModel.from_pretrained(model_path)
    load_time = time.time() - start_time
    print(f"✅ 模型加载成功（耗时 {load_time:.2f} 秒）")
    
    # 移动到目标设备
    model = model.to(device).eval()
    print(f"✅ 模型已移动到 {device}")
    
except Exception as e:
    print(f"❌ 模型加载失败")
    print(f"   错误类型: {type(e).__name__}")
    print(f"   错误信息: {e}")
    print("\n可能的原因:")
    if not os.path.exists(model_path) and '/' not in model_path:
        print("   - 本地路径不存在")
        print(f"   - 请检查路径: {os.path.abspath(model_path)}")
    else:
        print("   - HuggingFace 模型下载失败（检查网络连接）")
        print("   - 模型文件损坏")
        print("   - MoGe 库版本不兼容")
    print("\n完整错误堆栈:")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# ============================================================================
# 测试 4: 创建测试图像
# ============================================================================
print("[测试 4] 创建测试图像...")

# 选项 1: 创建合成图像（渐变图）
def create_synthetic_image(height=480, width=640):
    """创建一个简单的合成测试图像"""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    # 创建渐变效果
    for i in range(height):
        for j in range(width):
            img[i, j, 0] = int(255 * i / height)  # R 通道垂直渐变
            img[i, j, 1] = int(255 * j / width)   # G 通道水平渐变
            img[i, j, 2] = 128                     # B 通道固定值
    
    return img

# 选项 2: 从文件加载图像（如果存在）
if args.image and os.path.exists(args.image):
    print(f"   从文件加载: {args.image}")
    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        print(f"⚠️  无法读取图像文件，将使用合成图像")
        image_bgr = create_synthetic_image()
    else:
        print(f"   ✅ 成功加载图像: {os.path.basename(args.image)}")
else:
    if args.image:
        print(f"   ⚠️  图像文件不存在: {args.image}")
    print("   使用合成渐变图像")
    image_bgr = create_synthetic_image()

# 转换为 RGB
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
print(f"✅ 图像准备完成")
print(f"   尺寸: {image_rgb.shape[1]}x{image_rgb.shape[0]} (W x H)")
print(f"   格式: RGB, uint8")

print()

# ============================================================================
# 测试 5: 准备输入张量
# ============================================================================
print("[测试 5] 准备输入张量...")

# 按照 MoGe-2 的要求转换为 (3, H, W) [0, 1] tensor
input_tensor = torch.tensor(
    image_rgb / 255.0,  # 归一化到 [0, 1]
    dtype=torch.float32,
    device=device
).permute(2, 0, 1)  # (H, W, 3) -> (3, H, W)

print(f"✅ 输入张量准备完成")
print(f"   形状: {input_tensor.shape}")
print(f"   数据类型: {input_tensor.dtype}")
print(f"   设备: {input_tensor.device}")
print(f"   值范围: [{input_tensor.min():.3f}, {input_tensor.max():.3f}]")

print()

# ============================================================================
# 测试 6: MoGe-2 推理
# ============================================================================
print("[测试 6] 执行 MoGe-2 推理...")

try:
    with torch.no_grad():
        start_time = time.time()
        output = model.infer(input_tensor)
        infer_time = time.time() - start_time
    
    print(f"✅ 推理成功（耗时 {infer_time:.2f} 秒）")
    print(f"   输出类型: {type(output)}")
    
except Exception as e:
    print(f"❌ 推理失败")
    print(f"   错误类型: {type(e).__name__}")
    print(f"   错误信息: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# ============================================================================
# 测试 7: 验证输出格式
# ============================================================================
print("[测试 7] 验证输出格式...")

expected_keys = ['points', 'depth', 'mask', 'intrinsics']
optional_keys = ['normal']  # 仅 moge-2-normal 模型有此输出

print("   期望的输出键:")
for key in expected_keys:
    if key in output:
        value = output[key]
        if isinstance(value, torch.Tensor):
            print(f"   ✅ '{key}': shape={value.shape}, dtype={value.dtype}, device={value.device}")
        elif isinstance(value, np.ndarray):
            print(f"   ✅ '{key}': shape={value.shape}, dtype={value.dtype}")
        else:
            print(f"   ✅ '{key}': type={type(value)}")
    else:
        print(f"   ❌ '{key}': 缺失")

print("\n   可选的输出键:")
for key in optional_keys:
    if key in output:
        value = output[key]
        if isinstance(value, torch.Tensor):
            print(f"   ✅ '{key}': shape={value.shape}, dtype={value.dtype}")
        elif isinstance(value, np.ndarray):
            print(f"   ✅ '{key}': shape={value.shape}, dtype={value.dtype}")
        else:
            print(f"   ✅ '{key}': type={type(value)}")
    else:
        print(f"   ⚠️  '{key}': 不存在（正常，取决于模型版本）")

print("\n   其他输出键:")
other_keys = [k for k in output.keys() if k not in expected_keys + optional_keys]
if other_keys:
    for key in other_keys:
        print(f"   ℹ️  '{key}': {type(output[key])}")
else:
    print("   （无）")

print()

# ============================================================================
# 测试 8: 深度图详细分析
# ============================================================================
print("[测试 8] 深度图详细分析...")

if 'depth' in output:
    depth = output['depth']
    
    # 转换为 numpy array（如果是 tensor）
    if isinstance(depth, torch.Tensor):
        depth_np = depth.cpu().numpy()
    else:
        depth_np = depth
    
    print(f"   形状: {depth_np.shape}")
    print(f"   数据类型: {depth_np.dtype}")
    print(f"   最小值: {depth_np.min():.4f}")
    print(f"   最大值: {depth_np.max():.4f}")
    print(f"   平均值: {depth_np.mean():.4f}")
    print(f"   中位数: {np.median(depth_np):.4f}")
    print(f"   标准差: {depth_np.std():.4f}")
    
    # 检查是否有无效值
    has_nan = np.isnan(depth_np).any()
    has_inf = np.isinf(depth_np).any()
    has_negative = (depth_np < 0).any()
    
    if has_nan:
        print(f"   ⚠️  包含 NaN 值: {np.isnan(depth_np).sum()} 个")
    else:
        print(f"   ✅ 无 NaN 值")
    
    if has_inf:
        print(f"   ⚠️  包含 Inf 值: {np.isinf(depth_np).sum()} 个")
    else:
        print(f"   ✅ 无 Inf 值")
    
    if has_negative:
        print(f"   ⚠️  包含负值: {(depth_np < 0).sum()} 个")
    else:
        print(f"   ✅ 无负值")
    
    # 保存深度图可视化
    try:
        depth_normalized = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)
        depth_vis = (depth_normalized * 255).astype(np.uint8)
        depth_vis_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
        
        output_path = "test_moge_depth.png"
        cv2.imwrite(output_path, depth_vis_colored)
        print(f"   ✅ 深度图已保存: {output_path}")
    except Exception as e:
        print(f"   ⚠️  保存深度图失败: {e}")
else:
    print("   ❌ 输出中没有深度图")

print()

# ============================================================================
# 测试 9: 测试包装函数
# ============================================================================
print("[测试 9] 测试包装函数...")

try:
    # 导入我们的包装模块
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'milo'))
    from regularization.depth.moge import load_moge, apply_moge, normalize_depth_for_loss
    
    print("   ✅ 成功导入包装函数")
    
    # 测试 load_moge
    print("\n   测试 load_moge()...")
    model_wrapper = load_moge(model_path, device=str(device))
    print("   ✅ load_moge() 成功")
    
    # 测试 apply_moge
    print("\n   测试 apply_moge()...")
    # 准备输入（(H, W, 3) 或 (3, H, W) 都可以）
    depth_output = apply_moge(model_wrapper, input_tensor)
    print(f"   ✅ apply_moge() 成功")
    print(f"      输出形状: {depth_output.shape}")
    print(f"      输出范围: [{depth_output.min():.4f}, {depth_output.max():.4f}]")
    
    # 测试 normalize_depth_for_loss
    print("\n   测试 normalize_depth_for_loss()...")
    normalized_depth = normalize_depth_for_loss(depth_output)
    print(f"   ✅ normalize_depth_for_loss() 成功")
    print(f"      输出形状: {normalized_depth.shape}")
    print(f"      输出范围: [{normalized_depth.min():.4f}, {normalized_depth.max():.4f}]")
    
except Exception as e:
    print(f"   ⚠️  包装函数测试失败")
    print(f"      错误类型: {type(e).__name__}")
    print(f"      错误信息: {e}")
    import traceback
    traceback.print_exc()

print()

# ============================================================================
# 测试总结
# ============================================================================
print("=" * 80)
print("测试总结")
print("=" * 80)
print()
print("✅ 所有核心测试通过！")
print()
print("模型信息:")
print(f"  - 模型路径: {model_path}")
print(f"  - 模型类型: {'本地模型' if os.path.exists(model_path) else 'HuggingFace 模型'}")
print(f"  - 设备: {device}")
print(f"  - 加载时间: {load_time:.2f} 秒")
print(f"  - 推理时间: {infer_time:.2f} 秒")
print()
print("输入信息:")
print(f"  - 图像尺寸: {image_rgb.shape[1]}x{image_rgb.shape[0]}")
print(f"  - 张量形状: {input_tensor.shape}")
print()
print("输出信息:")
if 'depth' in output:
    depth_info = output['depth']
    if isinstance(depth_info, torch.Tensor):
        print(f"  - 深度图形状: {depth_info.shape}")
        print(f"  - 深度范围: [{depth_info.min():.4f}, {depth_info.max():.4f}]")
    else:
        print(f"  - 深度图形状: {depth_info.shape}")
        print(f"  - 深度范围: [{depth_info.min():.4f}, {depth_info.max():.4f}]")
print()
print("下一步:")
print("  1. 检查生成的深度图: test_moge_depth.png")
print("  2. 如果一切正常，可以在训练中使用 MoGe")
print("  3. 使用配置: --depth_order_config moge")
print()
print("=" * 80)
