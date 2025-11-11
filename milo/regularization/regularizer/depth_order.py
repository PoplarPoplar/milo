"""
深度顺序正则化器模块
================================================================================
功能：集成深度顺序正则化到训练流程

模块层级结构：
regularization/
├── depth/                          # 深度相关工具（底层）
│   ├── depth_order.py             # 核心损失计算函数
│   └── depthanythingv2.py         # 深度估计模型加载
└── regularizer/                    # 正则化器（高层）
    ├── depth_order.py             # 深度顺序正则化器（本文件）
    └── mesh.py                     # Mesh-In-the-Loop 正则化器

主要函数：
1. initialize_depth_order_supervision: 初始化深度顺序监督，为所有训练图像生成深度先验
2. compute_depth_order_regularization: 在训练过程中计算深度顺序正则化损失

关键区别：
- depth/depth_order.py: 提供损失计算的数学逻辑（通用函数）
- regularizer/depth_order.py: 管理训练流程中的正则化（包括初始化、权重调度等）

工作流程：
1. 训练开始前：调用 initialize_depth_order_supervision 生成所有图像的深度先验
2. 训练循环中：调用 compute_depth_order_regularization 计算当前视角的深度损失

注意：此正则化不在 MILo 论文中使用，是额外的实现
"""
import torch
import gc
from tqdm import tqdm
# from utils.graphics_utils import depth_double_to_normal
from regularization.depth.depth_order import compute_depth_order_loss
# from scene import Scene, GaussianModel
# from scene.cameras import Camera


def initialize_depth_order_supervision(
    scene, 
    config:dict, 
    device='cuda'
):
    """
    初始化深度顺序监督
    使用 Depth-AnythingV2 为所有训练图像预先计算深度先验
    
    Args:
        scene: 场景对象，包含训练相机
        config: 深度顺序监督配置字典
            - depthanythingv2_checkpoint_dir: DAv2 模型权重路径
            - depthanythingv2_encoder: 编码器类型（'vits', 'vitb', 'vitl', 'vitg'）
        device: 计算设备
    
    Returns:
        depth_priors: 深度先验列表，每个元素是一个深度图 (1, H, W)
            存储在 CPU 上以节省 GPU 内存
    
    工作流程：
        1. 加载 Depth-AnythingV2 模型
        2. 遍历所有训练图像
        3. 为每张图像生成深度先验（视差 -> 深度）
        4. 将深度先验存储到 CPU
        5. 释放模型占用的 GPU 内存
    """
    print("[INFO] Depth-order supervision enabled (Depth-AnythingV2).")
    print("[INFO] Building depth priors from input RGB images...")
    viewpoint_stack = scene.getTrainCameras().copy()
    
    # 动态导入 Depth-AnythingV2（避免未安装时导入失败）
    try:
        from regularization.depth.depthanythingv2 import load_depthanything, apply_depthanything
    except ImportError:
        print("[ERROR] DepthAnythingV2 not found. Please ensure it's installed.")
        raise

    # 加载 Depth-AnythingV2 模型
    dav2 = load_depthanything(
        checkpoint_dir=config["depthanythingv2_checkpoint_dir"],
        encoder=config["depthanythingv2_encoder"],
        device=device
    )
    dav2.eval()
    
    # 为所有训练图像生成深度先验
    depth_priors = []
    with torch.no_grad():
        for i_image in tqdm(range(len(viewpoint_stack)), desc="Building depth priors (DAv2)"):
            # 获取原始图像 (H, W, C)
            gt_image = viewpoint_stack[i_image].original_image.permute(1, 2, 0)
            
            # 应用 Depth-AnythingV2，得到视差图
            supervision_disparity = apply_depthanything(dav2, image=gt_image)
            
            # 归一化视差到 [0, 1]
            supervision_disparity = (
                (supervision_disparity - supervision_disparity.min()) 
                / (supervision_disparity.max() - supervision_disparity.min())
            )
            
            # 转换视差为深度：depth = 1 / (0.1 + 0.9 * disparity)
            # 这样确保深度在合理范围内，避免无穷大
            supervision_depth = 1. / (0.1 + 0.9 * supervision_disparity)
            
            # ✅ 存储到 CPU 以节省 GPU 内存（使用 float16 进一步节省内存）
            depth_priors.append(
                supervision_depth.squeeze().unsqueeze(0).half().to('cpu')  # (1, H, W) in FP16
            )
            
            # ✅ 每处理几张图就清理一次显存
            if (i_image + 1) % 10 == 0:
                torch.cuda.empty_cache()

    # 清理 GPU 内存
    del dav2
    gc.collect()
    torch.cuda.empty_cache()
    print("[INFO] Depth priors built (Depth-AnythingV2).")
    return depth_priors


def initialize_depth_order_supervision_moge(
    scene, 
    config:dict, 
    device='cuda'
):
    """
    初始化深度顺序监督（使用 MoGe）
    使用 MoGe 为所有训练图像预先计算深度先验
    
    Args:
        scene: 场景对象，包含训练相机
        config: 深度顺序监督配置字典
            - moge_model_name: MoGe 模型名称或路径（默认 'microsoft/MoGe'）
            - moge_max_resolution: 最大输入分辨率（默认 1024）
        device: 计算设备
    
    Returns:
        depth_priors: 深度先验列表，每个元素是一个深度图 (1, H, W)
            存储在 CPU 上以节省 GPU 内存
    
    工作流程：
        1. 加载 MoGe 模型
        2. 遍历所有训练图像
        3. 为每张图像生成度量深度
        4. 归一化深度并转换为与 DAv2 兼容的格式
        5. 将深度先验存储到 CPU
        6. 释放模型占用的 GPU 内存
    """
    print("[INFO] Depth-order supervision enabled (MoGe).")
    print("[INFO] Building depth priors from input RGB images...")
    viewpoint_stack = scene.getTrainCameras().copy()
    
    # 动态导入 MoGe（避免未安装时导入失败）
    try:
        from regularization.depth.moge import load_moge, apply_moge, normalize_depth_for_loss
    except ImportError:
        print("[ERROR] MoGe not found. Please install it: pip install git+https://github.com/microsoft/MoGe.git")
        raise

    # 加载 MoGe 模型
    model_name = config.get("moge_model_name", "microsoft/MoGe")
    max_resolution = config.get("moge_max_resolution", 1024)
    
    moge_model = load_moge(
        model_name=model_name,
        device=device
    )
    moge_model.eval()
    
    # 为所有训练图像生成深度先验
    depth_priors = []
    with torch.no_grad():
        for i_image in tqdm(range(len(viewpoint_stack)), desc="Building depth priors (MoGe)"):
            # 获取原始图像 (H, W, C)
            gt_image = viewpoint_stack[i_image].original_image.permute(1, 2, 0)
            
            # 应用 MoGe，得到度量深度图
            metric_depth = apply_moge(
                moge_model, 
                image=gt_image,
                max_resolution=max_resolution
            )
            
            # 归一化深度到 [0, 1]
            normalized_depth = normalize_depth_for_loss(metric_depth)
            
            # 转换为与 Depth-AnythingV2 兼容的格式
            # MoGe 输出的是深度，而 DAv2 输出的是视差
            # 为了兼容，我们将归一化深度转换为"伪视差"
            supervision_disparity = normalized_depth
            
            # 转换为深度格式（与 DAv2 保持一致）
            supervision_depth = 1. / (0.1 + 0.9 * supervision_disparity)
            
            # ✅ 存储到 CPU 以节省 GPU 内存（使用 float16 进一步节省内存）
            depth_priors.append(
                supervision_depth.squeeze().unsqueeze(0).half().to('cpu')  # (1, H, W) in FP16
            )
            
            # ✅ 每处理几张图就清理一次显存
            if (i_image + 1) % 10 == 0:
                torch.cuda.empty_cache()

    # 清理 GPU 内存
    del moge_model
    gc.collect()
    torch.cuda.empty_cache()
    print("[INFO] Depth priors built (MoGe).")
    return depth_priors
    dav2.eval()
    
    # 为所有训练图像生成深度先验
    depth_priors = []
    with torch.no_grad():
        for i_image in tqdm(range(len(viewpoint_stack)), desc="Building depth priors"):
            # 获取原始图像 (H, W, C)
            gt_image = viewpoint_stack[i_image].original_image.permute(1, 2, 0)
            
            # 应用 Depth-AnythingV2，得到视差图
            supervision_disparity = apply_depthanything(dav2, image=gt_image)
            
            # 归一化视差到 [0, 1]
            supervision_disparity = (
                (supervision_disparity - supervision_disparity.min()) 
                / (supervision_disparity.max() - supervision_disparity.min())
            )
            
            # 转换视差为深度：depth = 1 / (0.1 + 0.9 * disparity)
            # 这样确保深度在合理范围内，避免无穷大
            supervision_depth = 1. / (0.1 + 0.9 * supervision_disparity)
            
            # 存储到 CPU 以节省 GPU 内存
            depth_priors.append(supervision_depth.squeeze().unsqueeze(0).to('cpu'))  # (1, H, W)

    # 清理 GPU 内存
    del dav2
    gc.collect()
    torch.cuda.empty_cache()
    print("[INFO] Depth priors built.")
    return depth_priors


def compute_depth_order_regularization(
    iteration: int,
    rendered_depth: torch.Tensor,
    depth_priors: list,
    viewpoint_idx: int,
    gaussians,
    config: dict,
):
    """
    计算深度顺序正则化损失
    
    Args:
        iteration: 当前训练迭代次数
        rendered_depth: 渲染的深度图，shape 为 (1, H, W)
        depth_priors: 预先计算的深度先验列表
        viewpoint_idx: 当前视角相机的索引
        gaussians: 高斯模型对象（用于获取 spatial_lr_scale）
        config: 深度顺序监督配置字典
            - weight_initial_value: 初始权重值
            - weight_update_iters: 权重更新的迭代次数列表
            - weight_update_values: 对应的新权重值列表
            - max_pixel_shift_ratio: 最大像素偏移比例
            - normalize_loss: 是否归一化损失
            - log_space: 是否在对数空间计算损失
            - log_scale: 对数空间的缩放因子
            - reduction: 损失归约方式
    
    Returns:
        depth_prior_loss: 深度先验损失（标量张量）
        rendered_depth: 使用的渲染深度图
        supervision_depth: 使用的监督深度图
        lambda_depth_order: 应用的权重系数
    
    工作流程：
        1. 根据迭代次数确定当前权重
        2. 如果权重为 0，直接返回零损失
        3. 调整监督深度图尺寸以匹配渲染深度图
        4. 计算深度顺序损失
        5. 应用权重并返回
    """
    # ========== 根据迭代次数确定权重 ==========
    lambda_depth_order = config["weight_initial_value"]
    for i_depth_order_update_iter, depth_order_update_iter in enumerate(config["weight_update_iters"]):
        if iteration == depth_order_update_iter:
            print(f"[INFO] Updating depth order regularization weight to {config['weight_update_values'][i_depth_order_update_iter]} at iteration {iteration}.")
        if iteration >= depth_order_update_iter:
            lambda_depth_order = config["weight_update_values"][i_depth_order_update_iter]

    # ========== 如果权重为 0，返回零损失 ==========
    if lambda_depth_order <= 0:
        zero_loss = torch.tensor(0.0, device=gaussians.get_xyz.device)
        zero_depth = None
        zero_supervision = None
        return zero_loss, zero_depth, zero_supervision, lambda_depth_order
    
    # ========== 调整监督深度图尺寸 ==========
    # 在训练初期，分辨率可能会逐渐提高（resolution warmup）
    # 因此需要调整监督深度图尺寸以匹配渲染深度图
    # ✅ 将 FP16 的深度图转回 FP32 并移到 GPU
    supervision_depth: torch.Tensor = depth_priors[viewpoint_idx].float().to(rendered_depth.device)
    _, sup_H, sup_W = supervision_depth.shape
    _, H, W = rendered_depth.shape
    if sup_H != H or sup_W != W:
        supervision_depth = torch.nn.functional.interpolate(
            supervision_depth.view(1, 1, sup_H, sup_W),  # (1, 1, sup_H, sup_W)
            (H, W), 
            mode="bilinear", 
            align_corners=True
        ).view(rendered_depth.shape)
        
    # ========== 计算深度顺序损失 ==========
    depth_prior_loss: torch.Tensor = lambda_depth_order * compute_depth_order_loss(
        depth=rendered_depth.squeeze(),
        prior_depth=supervision_depth.squeeze(),
        scene_extent=gaussians.spatial_lr_scale,  # 场景范围，用于归一化
        max_pixel_shift_ratio=config["max_pixel_shift_ratio"],
        normalize_loss=config["normalize_loss"],
        log_space=config["log_space"],
        log_scale=config["log_scale"],
        reduction=config["reduction"],
        debug=False,
    )

    return depth_prior_loss, rendered_depth, supervision_depth, lambda_depth_order


# def get_depth_order_normals_for_logging(viewpoint_cam, supervision_depth):
#     """从监督深度计算法线，用于日志记录"""
#     if supervision_depth.sum() == 0: # 处理 lambda_depth_order 为 0 的情况
#          return torch.zeros((3, viewpoint_cam.image_height, viewpoint_cam.image_width), device=supervision_depth.device)
#     # 确保 supervision_depth 在正确的设备上并具有通道维度
#     supervision_depth_dev = supervision_depth.to(viewpoint_cam.R.device)
#     if supervision_depth_dev.dim() == 2:
#         supervision_depth_dev = supervision_depth_dev.unsqueeze(0)

#     # depth_double_to_normal 期望输入 (1, H, W)
#     supervision_normal = depth_double_to_normal(
#         viewpoint_cam,
#         supervision_depth_dev,
#         supervision_depth_dev # 使用相同深度作为 expected 和 median
#     )[0] # 获取第一个法线图（expected == median）
#     return supervision_normal