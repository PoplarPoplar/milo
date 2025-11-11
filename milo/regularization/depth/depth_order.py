"""
深度顺序正则化损失计算模块
==================================
功能：计算深度顺序损失，鼓励渲染深度与先验深度（如 Depth-AnythingV2 或 MoGe）保持相同的相对顺序

主要函数：
1. depth_order_weight_schedule: 根据训练迭代次数调整深度顺序损失的权重
2. compute_depth_order_loss: 计算深度顺序损失

核心思想：
- 不要求先验深度绝对准确，只要求相对深度顺序一致
- 对每个像素，随机选择附近像素进行深度顺序比较
- 如果渲染深度和先验深度的相对顺序不一致，则施加惩罚

注意：此正则化不在 MILo 论文中使用，是额外的实现
"""
import torch


def depth_order_weight_schedule(iteration:int, schedule:str="default"):
    """
    深度顺序损失权重调度器
    根据训练迭代次数返回深度顺序损失的权重系数
    
    Args:
        iteration: 当前训练迭代次数
        schedule: 调度策略
            - "default": 默认策略，随训练逐渐降低权重
            - "strong": 强策略，始终保持高权重
            - "weak": 弱策略，较低权重
            - "none": 不使用深度顺序损失
    
    Returns:
        lambda_depth_order: 深度顺序损失的权重系数
    """
    if schedule == "default":
        lambda_depth_order = 0.
        if iteration > 3_000:
            lambda_depth_order = 1.
        if iteration > 7_000:
            lambda_depth_order = 0.1
        if iteration > 15_000:
            lambda_depth_order = 0.01
        if iteration > 20_000:
            lambda_depth_order = 0.001
        if iteration > 25_000:
            lambda_depth_order = 0.0001
    
    elif schedule == "strong":
        lambda_depth_order = 1.
        
    elif schedule == "weak":
        lambda_depth_order = 0.
        if iteration > 3_000:
            lambda_depth_order = 0.1
            
    elif schedule == "none":
        lambda_depth_order = 0.
        
    else:
        raise ValueError(f"Invalid schedule: {schedule}")
    
    return lambda_depth_order


def compute_depth_order_loss(
    depth:torch.Tensor, 
    prior_depth:torch.Tensor, 
    scene_extent:float=1., 
    max_pixel_shift_ratio:float=0.05,
    normalize_loss:bool=True,
    log_space:bool=False,
    log_scale:float=20.,
    reduction:str="mean",
    debug:bool=False,
):
    """
    计算深度顺序损失
    鼓励像素的相对深度顺序与先验深度一致
    
    核心思想：
    - 对每个像素，随机选择附近的像素进行比较
    - 如果渲染深度和先验深度的相对顺序不一致（一个前一个后），则施加惩罚
    - 不要求先验深度绝对准确，只要求相对深度顺序一致
    
    Args:
        depth: 渲染深度图，shape 为 (H, W), (H, W, 1) 或 (1, H, W)
        prior_depth: 先验深度图（如 Depth-AnythingV2 或 MoGe 输出），shape 与 depth 相同
        scene_extent: 场景范围，用于归一化损失，使损失对场景尺度不变
        max_pixel_shift_ratio: 最大像素偏移比例，默认 0.05（即图像大小的 5%）
        normalize_loss: 是否归一化损失
        log_space: 是否在对数空间计算损失
        log_scale: 对数空间的缩放因子
        reduction: 损失的归约方式，可选 "mean", "sum" 或 "none"
        debug: 是否返回调试信息
    
    Returns:
        torch.Tensor: 标量张量（如果 reduction 不是 "none"）
            如果 reduction 是 "none"，返回与 depth 形状相同的张量，包含逐像素的深度顺序损失
    """
    # 获取图像尺寸
    height, width = depth.squeeze().shape
    
    # 生成所有像素坐标 (H*W, 2)
    pixel_coords = torch.stack(torch.meshgrid(
        torch.linspace(0, height - 1, height, dtype=torch.long, device=depth.device),
        torch.linspace(0, width - 1, width, dtype=torch.long, device=depth.device),
        indexing='ij'
    ), dim=-1).view(-1, 2)

    # ========== 生成随机像素偏移 ==========
    # TODO: 改进采样以避免 (0, 0) 偏移
    max_pixel_shift = max(round(max_pixel_shift_ratio * max(height, width)), 1)
    pixel_shifts = torch.randint(-max_pixel_shift, max_pixel_shift + 1, pixel_coords.shape, device=depth.device)

    # ========== 计算偏移后的像素坐标 ==========
    # 应用偏移并限制在图像边界内
    shifted_pixel_coords = (pixel_coords + pixel_shifts).clamp(
        min=torch.tensor([0, 0], device=depth.device), 
        max=torch.tensor([height - 1, width - 1], device=depth.device)
    )

    # ========== 获取偏移位置的深度值 ==========
    shifted_depth = depth.squeeze()[
        shifted_pixel_coords[:, 0], 
        shifted_pixel_coords[:, 1]
    ].reshape(depth.shape)
    shifted_prior_depth = prior_depth.squeeze()[
        shifted_pixel_coords[:, 0], 
        shifted_pixel_coords[:, 1]
    ].reshape(depth.shape)

    # ========== 计算逐像素深度顺序损失 ==========
    # diff: 渲染深度的差值（当前像素 - 偏移像素）
    # prior_diff: 先验深度的差值（当前像素 - 偏移像素）
    diff = (depth - shifted_depth) / scene_extent
    prior_diff = (prior_depth - shifted_prior_depth) / scene_extent
    
    # 归一化先验深度差值，使损失对先验深度的尺度不变
    if normalize_loss:
        prior_diff = prior_diff / prior_diff.detach().abs().clamp(min=1e-8)
    
    # 计算损失：当 diff 和 prior_diff 符号不同时（深度顺序不一致），损失为正
    # - (diff * prior_diff) 确保符号相同时损失为负，符号不同时损失为正
    # .clamp(max=0) 只保留正的损失（深度顺序不一致的情况）
    depth_order_loss = - (diff * prior_diff).clamp(max=0)
    
    # 可选：在对数空间计算损失
    if log_space:
        depth_order_loss = torch.log(1. + log_scale * depth_order_loss)
    
    # ========== 归约损失 ==========
    if reduction == "mean":
        depth_order_loss = depth_order_loss.mean()
    elif reduction == "sum":
        depth_order_loss = depth_order_loss.sum()
    elif reduction == "none":
        pass
    else:
        raise ValueError(f"Invalid reduction: {reduction}")
    
    # 调试模式：返回额外的中间结果
    if debug:
        return {
            "depth_order_loss": depth_order_loss,
            "diff": diff,
            "prior_diff": prior_diff,
            "shifted_depth": shifted_depth,
            "shifted_prior_depth": shifted_prior_depth,
        }
    return depth_order_loss