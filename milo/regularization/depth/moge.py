"""
MoGe 深度估计器包装模块
====================================
功能：加载和使用 MoGe-2 模型进行单目深度估计

主要函数：
1. load_moge: 加载 MoGe 模型
2. apply_moge: 对单张图像应用深度估计

MoGe 简介：
- 单目几何估计模型（Monocular Geometry Estimation）
- 输出度量深度图（metric depth）、点云和相机内参
- 比 Depth-AnythingV2 提供更准确的度量深度
- 主要用于深度顺序正则化

注意：此模块依赖于 MoGe 库
"""
import os
import sys
import torch
import numpy as np
import cv2

# MoGe 库导入 - 使用 MoGe-2 版本
try:
    from moge.model.v2 import MoGeModel
    MOGE_AVAILABLE = True
except ImportError:
    MOGE_AVAILABLE = False
    print("[WARNING] MoGe not installed. Please install it: pip install git+https://github.com/microsoft/MoGe.git")


def load_moge(
    model_name='/home/liu/code/MoGe/Ruicheng/moge-2-vitl-normal.pt',
    device = torch.device("cuda"),
):
    """
    加载 MoGe-2 模型（支持本地 .pt 文件）
    
    Args:
        model_name: 模型路径
            - '/path/to/model.pt': 本地 .pt 权重文件
            - '/path/to/model_dir': 本地模型目录（包含 config.json 等）
            - 'Ruicheng/moge-2-vitl-normal': HuggingFace 模型名
        device: 计算设备，'cpu' 或 'cuda'
    
    Returns:
        model: 加载好的 MoGe 模型
    
    Raises:
        ImportError: 如果 MoGe 未安装
    """
    if not MOGE_AVAILABLE:
        raise ImportError(
            "MoGe is not installed. Please install it with:\n"
            "pip install git+https://github.com/microsoft/MoGe.git"
        )
    
    # 设置默认模型路径
    project_root = "/home/liu/code/MILo"
    DEFAULT_PRETRAINED_MODEL_FOR_EACH_VERSION = {
        "v1": os.path.join(project_root, "Ruicheng", "moge-vitl.pt"),
        "v2": os.path.join(project_root, "Ruicheng", "moge-2-vitl-normal.pt"),
    }
    pretrained_model_name_or_path = DEFAULT_PRETRAINED_MODEL_FOR_EACH_VERSION["v2"]
    print(f"[INFO] Loading MoGe-2 model from {pretrained_model_name_or_path}...")
    
    # 使用 MoGe 官方的加载方式，支持 .pt 文件
    try:
        model = MoGeModel.from_pretrained(pretrained_model_name_or_path)
        print(f"[INFO] Model loaded successfully from: {pretrained_model_name_or_path}")
    except Exception as e:
        print(f"[ERROR] Failed to load model from {pretrained_model_name_or_path}")
        print(f"[ERROR] Error: {e}")
        raise
    
    # 移动到指定设备并设置为评估模式
    model = model.to(device).eval()
    
    print(f"[INFO] MoGe-2 model ready on {device}.")
    return model


@torch.no_grad()
def apply_moge(
    model: 'MoGeModel', 
    image: torch.Tensor,
    max_resolution: int = 1024,
):
    """
    对单张图像应用 MoGe-2 深度估计
    
    Args:
        model: MoGe 模型实例
        image: RGB 图像张量
            - shape: (H, W, 3) 或 (3, H, W)
            - 格式: RGB（不是 BGR）
            - 值范围: [0, 1]（浮点数）
        max_resolution: 最大输入分辨率，超过此值将自动缩放
            默认 1024，可根据 GPU 内存调整
    
    Returns:
        depth: 度量深度图（metric depth）
            - shape: (H, W)
            - 值范围: 实际深度值（单位：米，MoGe-2 输出）
            
    注意：
        - MoGe-2 输出的是度量深度，不是归一化深度
        - 输出深度需要归一化才能用于深度顺序损失
        - MoGe 还可以输出点云、法线和相机内参，但此处只使用深度
        - 输出字典包含：'points', 'depth', 'mask', 'normal'(可选), 'intrinsics'
    """
    # 确保 image 是 (3, H, W) 格式
    if image.dim() == 3 and image.shape[0] == 3:
        # 已经是 (3, H, W) 格式
        input_tensor = image
        _, H, W = image.shape
    elif image.dim() == 3 and image.shape[2] == 3:
        # 从 (H, W, 3) 转换为 (3, H, W)
        input_tensor = image.permute(2, 0, 1)
        H, W, _ = image.shape
    else:
        raise ValueError(f"Unexpected image shape: {image.shape}. Expected (H, W, 3) or (3, H, W)")
    
    # 确保值范围在 [0, 1]
    input_tensor = input_tensor.clamp(0, 1)
    
    # 检查是否需要调整分辨率
    if max(H, W) > max_resolution:
        scale = max_resolution / max(H, W)
        new_H, new_W = int(H * scale), int(W * scale)
        # 使用 interpolate 调整大小
        input_tensor = torch.nn.functional.interpolate(
            input_tensor.unsqueeze(0),  # (1, 3, H, W)
            size=(new_H, new_W),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)  # (3, new_H, new_W)
        print(f"[INFO] Resizing image from ({H}, {W}) to ({new_H}, {new_W}) for MoGe inference.")
    else:
        new_H, new_W = H, W
    
    # MoGe-2 推理
    # 输入：(3, H, W) tensor，值范围 [0, 1]
    # 输出是一个字典，包含：
    # - 'points': (H, W, 3) 点云（OpenCV 坐标系：x右, y下, z前）
    # - 'depth': (H, W) 深度图（MoGe-2 输出度量尺度）
    # - 'mask': (H, W) 有效像素的二值掩码
    # - 'normal': (H, W, 3) 法线图（仅 moge-2-normal 模型）
    # - 'intrinsics': (3, 3) 归一化相机内参
    output = model.infer(input_tensor)
    
    # 提取深度图
    depth = output['depth']  # (H, W) 或 (new_H, new_W)
    
    # 确保是 torch tensor
    if isinstance(depth, np.ndarray):
        depth = torch.from_numpy(depth).to(image.device)
    elif not isinstance(depth, torch.Tensor):
        depth = torch.tensor(depth, device=image.device)
    else:
        depth = depth.to(image.device)
    
    # 确保是 2D 张量 (H, W)
    if depth.dim() == 3:
        depth = depth.squeeze(0)
    
    # 如果分辨率被调整过，需要调整回原始尺寸
    if depth.shape != (H, W):
        print(f"[INFO] Resizing depth from {depth.shape} back to ({H}, {W}).")
        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(0).unsqueeze(0),  # (1, 1, new_H, new_W)
            size=(H, W),
            mode='bilinear',
            align_corners=False
        ).squeeze(0).squeeze(0)  # (H, W)
    
    return depth


def normalize_depth_for_loss(depth: torch.Tensor) -> torch.Tensor:
    """
    归一化深度图用于深度顺序损失
    
    Args:
        depth: 原始深度图 (H, W)
    
    Returns:
        normalized_depth: 归一化深度图 (H, W)，值范围 [0, 1]
    
    注意：
        MoGe 输出的是度量深度，需要归一化后才能与 Depth-AnythingV2 的输出兼容
    """
    depth_min = depth.min()
    depth_max = depth.max()
    
    if depth_max - depth_min < 1e-8:
        # 避免除零
        return torch.zeros_like(depth)
    
    normalized_depth = (depth - depth_min) / (depth_max - depth_min)
    return normalized_depth


def depth_to_disparity(depth: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    将深度转换为视差（用于与 Depth-AnythingV2 兼容）
    
    Args:
        depth: 深度图 (H, W)
        eps: 避免除零的小常数
    
    Returns:
        disparity: 视差图 (H, W)
    
    注意：
        disparity = 1 / depth
        需要归一化后使用
    """
    disparity = 1.0 / (depth + eps)
    return disparity
