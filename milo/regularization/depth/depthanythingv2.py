"""
Depth-AnythingV2 深度估计器包装模块
====================================
功能：加载和使用 Depth-AnythingV2 模型进行单目深度估计

主要函数：
1. load_depthanything: 加载 Depth-AnythingV2 模型
2. apply_depthanything: 对单张图像应用深度估计

Depth-AnythingV2 简介：
- 单目深度估计模型，无需多视图或深度传感器
- 输出相对深度图（归一化到 [0, 1] 范围）
- 支持多种编码器尺寸：vits, vitb, vitl, vitg
- 主要用于深度顺序正则化，不在 MILo 论文中使用

注意：此模块依赖于 Depth-Anything-V2 子模块
"""
import os
import sys
import torch
import numpy as np

# 添加 Depth-Anything-V2 路径到系统路径
sys.path.append('./Depth-Anything-V2/')
from depth_anything_v2.dpt import DepthAnythingV2


def load_depthanything(
    checkpoint_dir='./Depth-Anything-V2/checkpoints/',
    encoder='vitl',  # 或 'vits', 'vitb', 'vitg'
    device='cpu',
):
    """
    加载 Depth-AnythingV2 模型
    
    Args:
        checkpoint_dir: 模型权重文件夹路径
        encoder: 编码器类型，决定模型大小和性能
            - 'vits': 小模型，速度最快，精度较低
            - 'vitb': 基础模型，速度和精度平衡
            - 'vitl': 大模型，精度较高，速度较慢（默认）
            - 'vitg': 巨大模型，精度最高，速度最慢
        device: 计算设备，'cpu' 或 'cuda'
    
    Returns:
        model: 加载好的 Depth-AnythingV2 模型
    """
    # 不同编码器的模型配置
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }

    # 创建模型实例
    model = DepthAnythingV2(**model_configs[encoder])
    
    # 加载预训练权重
    model.load_state_dict(torch.load(os.path.join(checkpoint_dir, f'depth_anything_v2_{encoder}.pth'), map_location='cpu'))
    
    # 移动到指定设备并设置为评估模式
    model = model.to(device).eval()
    
    return model


@torch.no_grad()
def apply_depthanything(
    model:DepthAnythingV2, 
    image:torch.Tensor
):
    """
    对单张图像应用 Depth-AnythingV2 深度估计
    
    Args:
        model: Depth-AnythingV2 模型实例
        image: RGB 图像张量
            - shape: (H, W, 3)
            - 格式: RGB（不是 BGR）
            - 值范围: [0, 1]（浮点数）
    
    Returns:
        disp: 视差图（disparity），即深度的倒数
            - shape: (H, W)
            - 值范围: 归一化到 [0, 1]
            
    注意：
        - 输入图像是 RGB 格式，需要转换为 BGR 供模型使用
        - 输出是视差图，需要通过 depth = 1 / (a + b * disp) 转换为深度
    """
    # 转换图像格式：RGB -> BGR，[0,1] -> [0,255]，torch -> numpy
    input_image = (image.flip(dims=(-1,)) * 255).int().cpu().numpy().astype(np.uint8)
    
    # 应用深度估计
    disp = model.infer_image(input_image)
    
    # 转换回 torch 张量
    disp = torch.tensor(disp, device=image.device)
    return disp
