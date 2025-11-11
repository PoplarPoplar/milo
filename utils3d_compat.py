"""
utils3d 兼容性补丁
临时解决方案：为旧版本 utils3d (0.1.x) 添加缺失的 pt 模块功能
"""
import torch

def intrinsics_from_focal_center(fx, fy, cx, cy):
    """
    从焦距和主点构建相机内参矩阵
    
    Args:
        fx: x 方向焦距
        fy: y 方向焦距  
        cx: x 方向主点
        cy: y 方向主点
    
    Returns:
        intrinsics: 3x3 内参矩阵
    """
    # 确保都是 tensor
    if not isinstance(fx, torch.Tensor):
        fx = torch.tensor(fx)
    if not isinstance(fy, torch.Tensor):
        fy = torch.tensor(fy)
    if not isinstance(cx, torch.Tensor):
        cx = torch.tensor(cx)
    if not isinstance(cy, torch.Tensor):
        cy = torch.tensor(cy)
    
    # 构建内参矩阵
    device = fx.device
    dtype = fx.dtype
    
    intrinsics = torch.tensor([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], device=device, dtype=dtype)
    
    return intrinsics


# 创建一个伪造的 pt 模块
class PTModule:
    intrinsics_from_focal_center = staticmethod(intrinsics_from_focal_center)

# 猴子补丁：给 utils3d 添加 pt 模块
import utils3d
if not hasattr(utils3d, 'pt'):
    utils3d.pt = PTModule()
    print("[INFO] Applied utils3d compatibility patch")
