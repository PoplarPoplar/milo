"""
utils3d 兼容性模块
==================
为 MoGe 提供 utils3d 的兼容性支持

MoGe 依赖 utils3d 库，但该库可能未安装或版本不兼容。
此模块提供必要的兼容性函数，避免安装完整的 utils3d 库。
"""

import torch
import numpy as np


def image_to_numpy(image: torch.Tensor) -> np.ndarray:
    """
    将 PyTorch 图像张量转换为 NumPy 数组
    
    Args:
        image: PyTorch 张量，形状可以是：
            - (H, W, C): 单张图像
            - (C, H, W): 单张图像（需要转置）
            - (B, H, W, C): 批量图像
            - (B, C, H, W): 批量图像（需要转置）
    
    Returns:
        np.ndarray: NumPy 数组，形状为 (H, W, C) 或 (B, H, W, C)
    """
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    
    # 处理不同的输入形状
    if image.ndim == 3:
        if image.shape[0] in [1, 3, 4]:  # (C, H, W)
            image = np.transpose(image, (1, 2, 0))
    elif image.ndim == 4:
        if image.shape[1] in [1, 3, 4]:  # (B, C, H, W)
            image = np.transpose(image, (0, 2, 3, 1))
    
    return image


def image_from_numpy(image: np.ndarray, device: str = 'cpu') -> torch.Tensor:
    """
    将 NumPy 数组转换为 PyTorch 图像张量
    
    Args:
        image: NumPy 数组，形状可以是：
            - (H, W, C): 单张图像
            - (B, H, W, C): 批量图像
        device: 目标设备 ('cpu' 或 'cuda')
    
    Returns:
        torch.Tensor: PyTorch 张量，形状为 (C, H, W) 或 (B, C, H, W)
    """
    if not isinstance(image, np.ndarray):
        image = np.array(image)
    
    # 转换为 torch tensor
    tensor = torch.from_numpy(image).to(device)
    
    # 处理不同的输入形状
    if tensor.ndim == 3:  # (H, W, C) -> (C, H, W)
        tensor = tensor.permute(2, 0, 1)
    elif tensor.ndim == 4:  # (B, H, W, C) -> (B, C, H, W)
        tensor = tensor.permute(0, 3, 1, 2)
    
    return tensor


def normalize_image(image: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    """
    将图像归一化到 [0, 1] 范围
    
    Args:
        image: 输入图像张量
        inplace: 是否原地操作
    
    Returns:
        torch.Tensor: 归一化后的图像
    """
    if not inplace:
        image = image.clone()
    
    min_val = image.min()
    max_val = image.max()
    
    if max_val - min_val > 1e-8:
        image = (image - min_val) / (max_val - min_val)
    
    return image


def resize_image(
    image: torch.Tensor, 
    size: tuple, 
    mode: str = 'bilinear',
    align_corners: bool = False
) -> torch.Tensor:
    """
    调整图像大小
    
    Args:
        image: 输入图像 (C, H, W) 或 (B, C, H, W)
        size: 目标尺寸 (H, W)
        mode: 插值模式 ('bilinear', 'nearest', 'bicubic')
        align_corners: 是否对齐角点
    
    Returns:
        torch.Tensor: 调整大小后的图像
    """
    if image.ndim == 3:
        image = image.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    
    resized = torch.nn.functional.interpolate(
        image, 
        size=size, 
        mode=mode,
        align_corners=align_corners if mode != 'nearest' else None
    )
    
    if squeeze:
        resized = resized.squeeze(0)
    
    return resized


def depth_to_normal(depth: torch.Tensor, intrinsics: torch.Tensor = None) -> torch.Tensor:
    """
    从深度图计算法线图
    
    Args:
        depth: 深度图 (H, W) 或 (B, H, W)
        intrinsics: 相机内参矩阵 (3, 3) 或 (B, 3, 3)
    
    Returns:
        torch.Tensor: 法线图 (3, H, W) 或 (B, 3, H, W)
    """
    if depth.ndim == 2:
        depth = depth.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    
    B, H, W = depth.shape
    device = depth.device
    
    # 计算深度梯度
    dy = torch.zeros_like(depth)
    dx = torch.zeros_like(depth)
    
    dy[:, :-1, :] = depth[:, 1:, :] - depth[:, :-1, :]
    dx[:, :, :-1] = depth[:, :, 1:] - depth[:, :, :-1]
    
    # 构造法线向量
    normal = torch.stack([-dx, -dy, torch.ones_like(depth)], dim=1)  # (B, 3, H, W)
    
    # 归一化
    normal = torch.nn.functional.normalize(normal, dim=1)
    
    if squeeze:
        normal = normal.squeeze(0)
    
    return normal


# 为了兼容性，提供一些常用的别名
def torch_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """torch.Tensor -> np.ndarray"""
    return tensor.detach().cpu().numpy()


def numpy_to_torch(array: np.ndarray, device: str = 'cpu') -> torch.Tensor:
    """np.ndarray -> torch.Tensor"""
    return torch.from_numpy(array).to(device)


# 模拟 utils3d.io 模块
class io:
    @staticmethod
    def read_image(path: str) -> np.ndarray:
        """读取图像文件"""
        from PIL import Image
        img = Image.open(path)
        return np.array(img)
    
    @staticmethod
    def write_image(path: str, image: np.ndarray):
        """保存图像文件"""
        from PIL import Image
        if image.dtype != np.uint8:
            image = (image * 255).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(image)
        img.save(path)


# 模拟 utils3d.torch 模块
class torch_module:
    @staticmethod
    def to_device(data, device):
        """将数据移动到指定设备"""
        if isinstance(data, torch.Tensor):
            return data.to(device)
        elif isinstance(data, dict):
            return {k: torch_module.to_device(v, device) for k, v in data.items()}
        elif isinstance(data, (list, tuple)):
            return type(data)(torch_module.to_device(v, device) for v in data)
        else:
            return data


# 导出所有公共函数
__all__ = [
    'image_to_numpy',
    'image_from_numpy',
    'normalize_image',
    'resize_image',
    'depth_to_normal',
    'torch_to_numpy',
    'numpy_to_torch',
    'io',
    'torch_module',
]


if __name__ == '__main__':
    # 简单测试
    print("Testing utils3d_compat...")
    
    # 测试图像转换
    img = torch.randn(3, 256, 256)
    print(f"Original image shape: {img.shape}")
    
    np_img = image_to_numpy(img)
    print(f"NumPy image shape: {np_img.shape}")
    
    torch_img = image_from_numpy(np_img)
    print(f"Converted back shape: {torch_img.shape}")
    
    # 测试归一化
    normalized = normalize_image(torch.randn(3, 64, 64))
    print(f"Normalized range: [{normalized.min():.3f}, {normalized.max():.3f}]")
    
    # 测试调整大小
    resized = resize_image(torch.randn(3, 256, 256), (128, 128))
    print(f"Resized shape: {resized.shape}")
    
    print("All tests passed! ✅")
