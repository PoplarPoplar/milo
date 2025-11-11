# =============================================================================
# MILo: Mesh-In-the-Loop Gaussian Splatting 训练脚本
# =============================================================================
# 这个脚本实现了 MILo 的核心训练流程，包括：
# 1. 3D Gaussian Splatting 优化
# 2. Mesh-In-the-Loop 正则化（可微分网格提取和渲染）
# 3. 深度顺序正则化（可选，使用 DepthAnythingV2）
# 4. 各种密集化和简化策略
# =============================================================================

import os
import sys
import gc
import yaml
from functools import partial

# 设置路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # milo/ 目录
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))  # MILo/ 根目录
SUBMODULES_DIR = os.path.join(ROOT_DIR, 'submodules')  # 子模块目录
sys.path.append(ROOT_DIR)
sys.path.append(SUBMODULES_DIR)
sys.path.append(os.path.join(SUBMODULES_DIR, 'Depth-Anything-V2'))

import torch
from random import randint
from utils.loss_utils import l1_loss, L1_loss_appearance  # 损失函数
from fused_ssim import fused_ssim  # SSIM 损失

from gaussian_renderer import network_gui  # 可视化工具
from gaussian_renderer import render_imp, render_simp, render_depth, render_full  # 渲染函数
import sys
from scene import Scene, GaussianModel  # 场景和高斯模型
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm  # 进度条
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, read_config

# 尝试导入 wandb（用于实验跟踪）
try:
    import wandb
    WANDB_FOUND = True
except ImportError:
    WANDB_FOUND = False

import numpy as np
import time

from utils.geometry_utils import depth_to_normal  # 深度到法线转换
from utils.log_utils import log_training_progress  # 日志记录

# 深度顺序正则化（使用学习的先验，如 DepthAnythingV2 或 MoGe）
from regularization.regularizer.depth_order import (
    initialize_depth_order_supervision,
    initialize_depth_order_supervision_moge,  # 新增 MoGe 初始化函数
    compute_depth_order_regularization,
)

# Mesh-In-the-Loop 正则化（核心创新）
from regularization.regularizer.mesh import (
    initialize_mesh_regularization,  # 初始化网格正则化
    compute_mesh_regularization,      # 计算网格损失
    reset_mesh_state_at_next_iteration,  # 重置网格状态
)

def training(
    dataset, opt, pipe, 
    testing_iterations, saving_iterations, 
    checkpoint_iterations, checkpoint, 
    debug_from, args, 
    depth_order_config, mesh_config,
    log_interval,
):
    """
    MILo 主训练函数
    
    参数:
        dataset: 数据集参数（ModelParams）
        opt: 优化参数（OptimizationParams）
        pipe: 渲染管线参数（PipelineParams）
        testing_iterations: 执行测试的迭代次数列表
        saving_iterations: 保存模型的迭代次数列表
        checkpoint_iterations: 保存检查点的迭代次数列表
        checkpoint: 预训练检查点路径（可选）
        debug_from: 开始调试的迭代次数
        args: 其他参数
        depth_order_config: 深度顺序正则化配置
        mesh_config: 网格正则化配置
        log_interval: 日志记录间隔
    """
    # ========== 准备日志记录器 ==========
    run = prepare_output_and_logger(dataset, args)
    
    # ========== 初始化场景和高斯模型 ==========
    first_iter = 0  # 起始迭代次数
    use_mip_filter = not args.disable_mip_filter  # 是否使用 3D Mip 滤波器
    
    # 创建高斯模型
    gaussians = GaussianModel(
        sh_degree=0,  # 球谐函数阶数（0 表示只使用常数颜色）
        use_mip_filter=use_mip_filter,  # 3D Mip 滤波（来自 Mip-Splatting）
        learn_occupancy=args.mesh_regularization,  # 是否学习 SDF/占用率
        use_appearance_network=args.decoupled_appearance,  # 是否使用外观网络
    )
    
    # 加载场景（COLMAP 或 Blender 格式）
    scene = Scene(dataset, gaussians, resolution_scales=[1, 2])  # 支持多分辨率
    
    # 设置优化器
    gaussians.training_setup(opt)
    
    # 打印配置信息
    print(f"[INFO] Using 3D Mip Filter: {gaussians.use_mip_filter}")
    print(f"[INFO] Using learnable SDF: {gaussians.learn_occupancy}")
    if args.dense_gaussians:
        print("[INFO] Using dense Gaussians.")
    
    # 如果有检查点，从检查点恢复
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        if args.mesh_regularization:
            if first_iter > mesh_config["start_iter"]:
                mesh_config["start_iter"] = first_iter + 1
    
    # 设置背景颜色
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # ========== 初始化裁剪统计 ==========
    mask_blur = torch.zeros(gaussians._xyz.shape[0], device='cuda')
    gaussians.init_culling(len(scene.getTrainCameras()))
    
    # ========== 初始化 3D Mip 滤波器 ==========
    if use_mip_filter:
        gaussians.compute_3D_filter(
            cameras=scene.getTrainCameras_warn_up(
                first_iter + 1, args.warn_until_iter, scale=1.0, scale2=2.0
            ).copy()
        )

    # ========== 初始化训练变量 ==========
    iter_start = torch.cuda.Event(enable_timing=True)  # 计时器
    iter_end = torch.cuda.Event(enable_timing=True)
    viewpoint_stack = None  # 相机视角栈
    postfix_dict = {}  # 进度条显示信息
    ema_loss_for_log = 0.0  # 指数移动平均损失
    ema_depth_normal_loss_for_log = 0.0  # 深度-法线一致性损失
    
    # ========== 准备 Mesh-In-the-Loop 正则化 ==========
    if args.mesh_regularization:
        print("[INFO] Using mesh regularization.")
        mesh_renderer, mesh_state = initialize_mesh_regularization(
            scene=scene,
            config=mesh_config,
        )
    ema_mesh_depth_loss_for_log = 0.0  # 网格深度损失
    ema_mesh_normal_loss_for_log = 0.0  # 网格法线损失
    ema_occupied_centers_loss_for_log = 0.0  # 占用中心损失
    ema_occupancy_labels_loss_for_log = 0.0  # 占用标签损失
    
    # ========== 准备深度顺序正则化 ==========   
    if args.depth_order:
        print("[INFO] Using depth order regularization.")
        print(f"        > Using expected depth with depth_ratio {depth_order_config['depth_ratio']} for depth order regularization.")
        
        # 根据配置选择深度估计器
        depth_estimator_type = depth_order_config.get('depth_estimator', 'moge')  # 默认使用 DAv2
        
        if depth_estimator_type == 'moge':
            # 使用 MoGe 深度估计器
            print("[INFO] Using MoGe depth estimator for depth order supervision.")
            depth_priors = initialize_depth_order_supervision_moge(
                scene=scene,
                config=depth_order_config,
                device='cuda',
            )
        else:
            # 使用 Depth-AnythingV2 深度估计器（默认）
            print("[INFO] Using Depth-AnythingV2 depth estimator for depth order supervision.")
            depth_priors = initialize_depth_order_supervision(
                scene=scene,
                config=depth_order_config,
                device='cuda',
            )
    ema_depth_order_loss_for_log = 0.0  # 深度顺序损失
        
    # ========== 打印可优化参数组信息 ==========
    print(f"[INFO] Found {len(gaussians.optimizer.param_groups)} optimizable param groups:")
    n_total_params = 0
    for param in gaussians.optimizer.param_groups:
        name = param['name']
        n_params = len(param['params'])
        print(f"\n========== {name} ==========")
        print(f"Total number of param groups: {n_params}")
        for param_i in param['params']:
            print(f"   > Shape {param_i.shape}")
            n_total_params = n_total_params + param_i.numel()
    if gaussians.learn_occupancy:
        print(f"\n========== base_occupancy ==========")
        print(f"   > Not learnable")
        print(f"   > Shape {gaussians._base_occupancy.shape}")
    print(f"\nTotal number of optimizable parameters: {n_total_params}\n")
    
    # ========== 开始优化循环 ==========
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    for iteration in range(first_iter, opt.iterations + 1):   

        # 网络 GUI 连接（可选的实时可视化）
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render_imp(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()
        gaussians.update_learning_rate(iteration)  # 更新学习率

        # ========== 更新球谐函数阶数 ==========
        # 每 1000 次迭代增加一次球谐阶数（用于更复杂的颜色表示）
        if iteration % 1000 == 0 and iteration > args.simp_iteration1:
            gaussians.oneupSHdegree()

        # ========== 选择随机视角 ==========
        if not viewpoint_stack:
            # 重新填充视角栈
            viewpoint_stack = scene.getTrainCameras_warn_up(
                iteration, args.warn_until_iter, scale=1.0, scale2=2.0
            ).copy()
            viewpoint_idx_stack = list(range(len(viewpoint_stack)))

        # 随机选择一个视角
        _random_view_idx = randint(0, len(viewpoint_stack) - 1)
        viewpoint_idx = viewpoint_idx_stack.pop(_random_view_idx)
        viewpoint_cam = viewpoint_stack.pop(_random_view_idx)

        # ========== 渲染场景 ==========
        if (iteration - 1) == debug_from:
            pipe.debug = True
        
        # 检查哪些正则化已激活
        reg_kick_on = iteration >= args.regularization_from_iter  # 深度-法线一致性
        mesh_kick_on = args.mesh_regularization and (iteration >= mesh_config["start_iter"])  # Mesh-In-the-Loop
        depth_order_kick_on = args.depth_order  # 深度顺序正则化
        
        # 如果深度-法线正则化或 Mesh-In-the-Loop 正则化已激活，
        # 使用兼容深度和法线渲染的光栅化器（RaDe-GS 或 GOF）
        if reg_kick_on or mesh_kick_on:
            render_pkg = render(
                viewpoint_cam, gaussians, pipe, background,
                require_coord=False,  # 不需要坐标
                require_depth=True,   # 需要深度图
            )
            
        # 否则，如果深度顺序正则化已激活，使用 Mini-Splatting2 光栅化器
        # 但渲染深度图。这个光栅化器对密集化和简化是必要的
        elif depth_order_kick_on:
            render_pkg = render_full(
                viewpoint_cam, gaussians, pipe, background, 
                culling=gaussians._culling[:, viewpoint_cam.uid],
                compute_expected_normals=False,
                compute_expected_depth=True,
                compute_accurate_median_depth_gradient=True,
            )
            
        # 如果没有正则化激活，使用默认的 Mini-Splatting2 光栅化器
        else:
            render_pkg = render_imp(
                viewpoint_cam, gaussians, pipe, background, 
                culling=gaussians._culling[:, viewpoint_cam.uid],
            )

        # ========== 计算损失 ==========
        # 提取渲染结果
        image, viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["render"],            # 渲染的图像
            render_pkg["viewspace_points"],  # 视图空间点
            render_pkg["visibility_filter"], # 可见性过滤器
            render_pkg["radii"]              # 高斯半径
        )
        gt_image = viewpoint_cam.original_image.cuda()  # 真实图像

        # 渲染损失（L1 + SSIM）
        if args.decoupled_appearance:
            # 使用外观网络的 L1 损失（处理曝光变化）
            Ll1 = L1_loss_appearance(image, gt_image, gaussians, viewpoint_cam.uid)
        else:
            # 标准 L1 损失
            Ll1 = l1_loss(image, gt_image)
        
        # SSIM 损失（结构相似性）
        ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        
        # 组合损失：(1-λ)*L1 + λ*(1-SSIM)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        
        # ========== 深度-法线一致性正则化 ==========
        # 来自 2DGS, GOF, RaDe-GS 等方法
        if reg_kick_on:
            # 从深度图计算法线
            rendered_depth_to_normals: torch.Tensor = depth_to_normal(
                viewpoint_cam, 
                render_pkg["median_depth"],    # 中值深度  1, H, W
                render_pkg["expected_depth"],  # 期望深度  1, H, W
            )  # 输出: 3, H, W 或 2, 3, H, W
            
            # 渲染的法线
            rendered_normals: torch.Tensor = render_pkg["normal"]  # 3, H, W
            
            if rendered_depth_to_normals.ndim == 4:
                # 如果形状是 2, 3, H, W（使用中值和期望深度）
                reg_depth_ratio = 0.6
                # 计算法线误差：1 - cos(θ) where θ 是法线夹角
                normal_error_map = 1. - (rendered_normals[None] * rendered_depth_to_normals).sum(dim=1)  # 2, H, W
                depth_normal_loss = args.lambda_depth_normal * (
                    (1. - reg_depth_ratio) * normal_error_map[0].mean()  # 中值深度的法线
                    + reg_depth_ratio * normal_error_map[1].mean()        # 期望深度的法线
                )
            else:
                # 如果形状是 3, H, W（只使用一种深度）
                depth_normal_loss = args.lambda_depth_normal * (1 - (rendered_normals * rendered_depth_to_normals).sum(dim=0)).mean()
            
            loss = loss + depth_normal_loss
            
        # ========== 深度顺序正则化 ==========
        # > 此损失依赖于 DepthAnythingV2，在 MILo 论文中未使用
        # > 在论文中，MILo 不依赖任何学习的先验
        if depth_order_kick_on:
            # 计算用于深度顺序的深度图（混合期望深度和中值深度）
            if depth_order_config["depth_ratio"] < 1.:
                depth_for_depth_order = (
                    (1. - depth_order_config["depth_ratio"]) * render_pkg["expected_depth"]
                    + depth_order_config["depth_ratio"] * render_pkg["median_depth"]
                )
            else:
                depth_for_depth_order = render_pkg["median_depth"]
            
            # 计算深度顺序损失
            depth_prior_loss, _, do_supervision_depth, lambda_depth_order = compute_depth_order_regularization(
                iteration=iteration,
                rendered_depth=depth_for_depth_order,
                depth_priors=depth_priors,
                viewpoint_idx=viewpoint_idx,
                gaussians=gaussians,
                config=depth_order_config,
            )
                
            loss = loss + depth_prior_loss
            depth_order_kick_on = lambda_depth_order > 0
        
        # ========== Mesh-In-the-Loop 正则化（核心创新）==========
        if mesh_kick_on:
            # 如果需要，分离高斯渲染的梯度
            if args.detach_gaussian_rendering:
                detached_render_pkg = {
                    "render": render_pkg["render"].detach(),
                    "median_depth": render_pkg["median_depth"].detach(),
                    "expected_depth": render_pkg["expected_depth"].detach(),
                    "normal": render_pkg["normal"].detach(),
                }
            
            # 计算网格正则化损失
            # 这包括：
            # 1. 从高斯参数可微分地提取网格
            # 2. 渲染网格的深度和法线
            # 3. 将网格渲染与高斯渲染进行比较
            mesh_regularization_pkg = compute_mesh_regularization(
                iteration=iteration,
                render_pkg=detached_render_pkg if args.detach_gaussian_rendering else render_pkg,
                viewpoint_cam=viewpoint_cam,
                viewpoint_idx=viewpoint_idx,
                gaussians=gaussians,
                scene=scene,
                pipe=pipe,
                background=background,
                kernel_size=0.0,
                config=mesh_config,
                mesh_renderer=mesh_renderer,
                mesh_state=mesh_state,
                render_func=partial(render, require_coord=False, require_depth=True),
                weight_adjustment=100. / opt.iterations,
                args=args,
                integrate_func=integrate,
            )
            
            # 提取网格正则化的各个损失项
            mesh_loss = mesh_regularization_pkg["mesh_loss"]  # 总网格损失
            mesh_depth_loss = mesh_regularization_pkg["mesh_depth_loss"]  # 深度一致性损失
            mesh_normal_loss = mesh_regularization_pkg["mesh_normal_loss"]  # 法线一致性损失
            occupied_centers_loss = mesh_regularization_pkg["occupied_centers_loss"]  # 占用中心损失
            occupancy_labels_loss = mesh_regularization_pkg["occupancy_labels_loss"]  # 占用标签损失
            mesh_state = mesh_regularization_pkg["updated_state"]  # 更新的网格状态
            mesh_render_pkg = mesh_regularization_pkg["mesh_render_pkg"]  # 网格渲染结果
            
            loss = loss + mesh_loss  # 将网格损失加到总损失
        
        # ========== 反向传播 ==========
        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # ========== 记录训练进度 ==========
            (
                postfix_dict,
                ema_loss_for_log, 
                ema_depth_normal_loss_for_log, 
                ema_mesh_depth_loss_for_log, ema_mesh_normal_loss_for_log, 
                ema_occupied_centers_loss_for_log, ema_occupancy_labels_loss_for_log, 
                ema_depth_order_loss_for_log
            ) = log_training_progress(
                args, iteration, log_interval, progress_bar, run,
                scene, gaussians, pipe, opt, background,
                viewpoint_idx, viewpoint_cam, render_pkg, 
                mesh_render_pkg if mesh_kick_on else None, 
                do_supervision_depth if depth_order_kick_on else None,
                reg_kick_on, mesh_kick_on, depth_order_kick_on,
                loss, depth_normal_loss if reg_kick_on else None, 
                mesh_depth_loss if mesh_kick_on else None, mesh_normal_loss if mesh_kick_on else None, 
                occupied_centers_loss if mesh_kick_on else None, occupancy_labels_loss if mesh_kick_on else None, 
                depth_prior_loss if depth_order_kick_on else None,
                mesh_config if mesh_kick_on else None, 
                postfix_dict, ema_loss_for_log, ema_depth_normal_loss_for_log, ema_mesh_depth_loss_for_log, 
                ema_mesh_normal_loss_for_log, ema_occupied_centers_loss_for_log, ema_occupancy_labels_loss_for_log,
                ema_depth_order_loss_for_log, testing_iterations, saving_iterations, render_imp,
            )

            # ========== 密集化（Densification）==========
            # 受 Mini-Splatting2 启发
            gaussians_have_changed = False
            if iteration < opt.densify_until_iter:
                # 跟踪图像空间中的最大半径，用于修剪
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], 
                    radii[visibility_filter]
                )

                # 累积密集化统计信息
                if gaussians._culling[:, viewpoint_cam.uid].sum() == 0:
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                else:
                    # 裁剪后归一化 xy 梯度
                    gaussians.add_densification_stats_culling(
                        viewspace_point_tensor, visibility_filter, gaussians.factor_culling
                    )

                # 计算模糊区域掩码（面积过大的高斯）
                area_max = render_pkg["area_max"]
                mask_blur = torch.logical_or(
                    mask_blur, 
                    area_max > (image.shape[1] * image.shape[2] / 5000)
                )

                # 执行密集化和修剪
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0 and iteration != args.depth_reinit_iter:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune_mask(
                        opt.densify_grad_threshold,  # 梯度阈值
                        0.005,  # 不透明度阈值
                        scene.cameras_extent,  # 场景范围
                        size_threshold,  # 尺寸阈值
                        mask_blur  # 模糊掩码
                    )
                    mask_blur = torch.zeros(gaussians._xyz.shape[0], device='cuda')
                    gaussians_have_changed = True
                    
                    # 重新计算 3D Mip 滤波器
                    if use_mip_filter:
                        gaussians.compute_3D_filter(
                            cameras=scene.getTrainCameras_warn_up(
                                iteration, args.warn_until_iter, scale=1.0, scale2=2.0
                            ).copy()
                        )
                
                # ========== 深度重新初始化 ==========
                if iteration == args.depth_reinit_iter:
                    num_depth = gaussians._xyz.shape[0] * args.num_depth_factor

                    # 保留交集的点云重建（早期阶段获得更好的点云，不影响渲染质量）
                    gaussians.interesction_preserving(scene, render_simp, iteration, args, pipe, background)
                    if use_mip_filter:
                        gaussians.compute_3D_filter(
                            cameras=scene.getTrainCameras_warn_up(
                                iteration, args.warn_until_iter, scale=1.0, scale2=2.0
                            ).copy()
                        )
                        
                    # 使用深度信息重新初始化高斯点云
                    pts, rgb = gaussians.depth_reinit(scene, render_depth, iteration, num_depth, args, pipe, background)

                    # 用新的点云重新初始化高斯模型
                    gaussians.reinitial_pts(pts, rgb)

                    # 重新设置优化器
                    gaussians.training_setup(opt)
                    gaussians.init_culling(len(scene.getTrainCameras()))
                    mask_blur = torch.zeros(gaussians._xyz.shape[0], device='cuda')
                    torch.cuda.empty_cache()
                    gaussians_have_changed = True
                    if use_mip_filter:
                        gaussians.compute_3D_filter(
                            cameras=scene.getTrainCameras_warn_up(
                                iteration, args.warn_until_iter, scale=1.0, scale2=2.0
                            ).copy()
                        )

                # ========== 激进克隆（Aggressive Clone）==========
                # 通过裁剪和克隆来简化高斯点云
                if iteration >= args.aggressive_clone_from_iter and iteration % args.aggressive_clone_interval == 0 and iteration!=args.depth_reinit_iter:
                    gaussians.culling_with_clone(scene, render_simp, iteration, args, pipe, background)
                    torch.cuda.empty_cache()
                    mask_blur = torch.zeros(gaussians._xyz.shape[0], device='cuda')
                    gaussians_have_changed = True
                    if use_mip_filter:
                        gaussians.compute_3D_filter(
                            cameras=scene.getTrainCameras_warn_up(
                                iteration, args.warn_until_iter, scale=1.0, scale2=2.0
                            ).copy()
                        )

            # ========== 修剪和简化（Pruning and Simplification）==========
            # 第一次简化：在 simp_iteration1 时执行
            if iteration == args.simp_iteration1:
                if args.dense_gaussians:
                    # 密集高斯模式：使用重要性修剪
                    gaussians.culling_with_importance_pruning(scene, render_simp, iteration, args, pipe, background)
                else:
                    # 稀疏高斯模式：使用交集采样
                    gaussians.culling_with_interesction_sampling(scene, render_simp, iteration, args, pipe, background)
                
                # 扩展球谐系数到最大阶数
                gaussians.max_sh_degree=dataset.sh_degree
                gaussians.extend_features_rest()

                # 重新设置优化器
                gaussians.training_setup(opt)
                torch.cuda.empty_cache()
                gaussians_have_changed = True
                if use_mip_filter:
                        gaussians.compute_3D_filter(
                            cameras=scene.getTrainCameras_warn_up(
                                iteration, args.warn_until_iter, scale=1.0, scale2=2.0
                            ).copy()
                        )
            
            # 第二次简化：在 simp_iteration2 时执行
            if iteration == args.simp_iteration2:
                if args.dense_gaussians:
                    # 密集高斯模式：使用重要性修剪
                    gaussians.culling_with_importance_pruning(scene, render_simp, iteration, args, pipe, background)
                else:
                    # 稀疏高斯模式：使用交集保留
                    gaussians.culling_with_interesction_preserving(scene, render_simp, iteration, args, pipe, background)
                torch.cuda.empty_cache()
                gaussians_have_changed = True
                if use_mip_filter:
                        gaussians.compute_3D_filter(
                            cameras=scene.getTrainCameras_warn_up(
                                iteration, args.warn_until_iter, scale=1.0, scale2=2.0
                            ).copy()
                        )

            # 在第二次简化和最后迭代的中间点重新初始化裁剪
            if iteration == (args.simp_iteration2+opt.iterations)//2:
                gaussians.init_culling(len(scene.getTrainCameras()))

            # ========== 重置网格状态（如果高斯点云发生变化）==========
            if mesh_kick_on and gaussians_have_changed:
                mesh_state = reset_mesh_state_at_next_iteration(mesh_state)
                
            # ========== 更新 3D Mip 滤波器 ==========
            if use_mip_filter and (
                (iteration == args.warn_until_iter)
                or (iteration % args.update_mip_filter_every == 0)
            ):
                gaussians.compute_3D_filter(cameras=scene.getTrainCameras_warn_up(iteration, args.warn_until_iter, scale=1.0, scale2=2.0).copy())

            # ========== 优化器步骤 ==========
            if iteration < opt.iterations:
                if gaussians.use_appearance_network:
                    # 使用外观网络时的优化步骤
                    gaussians.optimizer.step()
                else:
                    # 标准优化步骤，只更新可见的高斯
                    visible = radii>0
                    gaussians.optimizer.step(visible, radii.shape[0])
                gaussians.optimizer.zero_grad(set_to_none = True)

            # ========== 保存检查点 ==========
            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")  
                
        # 定期清理 GPU 缓存
        if iteration % 100 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    # 打印最终的高斯点数量
    print('Num of Gaussians: %d'%(gaussians._xyz.shape[0]))
    
    # 结束 WandB 运行
    if WANDB_FOUND:
        run.finish()
    
    return 


def prepare_output_and_logger(dataset, args):
    """准备输出目录和日志记录器"""
    # 如果没有指定模型路径，自动生成一个
    if not dataset.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        dataset.model_path = os.path.join("./output/", unique_str[0:10])
        
    # 创建输出文件夹
    print("Output folder: {}".format(dataset.model_path))
    os.makedirs(dataset.model_path, exist_ok = True)
    with open(os.path.join(dataset.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(dataset))))

    # 创建 WandB 运行（Weights & Biases 实验跟踪）
    global WANDB_FOUND
    WANDB_FOUND = (
        WANDB_FOUND
        and (args.wandb_project is not None)
        and (args.wandb_entity is not None)
    )
    if WANDB_FOUND:
        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=args,
        )
    else:
        run=None
        print("[INFO] WandB not found, skipping logging.")
    return run


if __name__ == "__main__":
    # ========== 设置命令行参数解析器 ==========
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)  # 模型参数
    op = OptimizationParams(parser)  # 优化参数
    pp = PipelineParams(parser)  # 流水线参数
    
    # ========== 通用参数 ==========
    parser.add_argument('--ip', type=str, default="127.0.0.1")  # GUI 服务器 IP
    parser.add_argument('--port', type=int, default=-1)  # GUI 服务器端口
    parser.add_argument('--debug_from', type=int, default=-1)  # 从哪个迭代开始调试
    parser.add_argument('--detect_anomaly', action='store_true', default=False)  # 检测异常值
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])  # 测试迭代次数列表
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])  # 保存迭代次数列表
    parser.add_argument("--quiet", action="store_true")  # 静默模式
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[8000])  # 检查点迭代次数
    parser.add_argument("--start_checkpoint", type=str, default = None)  # 起始检查点路径
    
    # ========== 光栅化技术 ==========
    parser.add_argument("--rasterizer", type=str, default="radegs", choices=["radegs", "gof"])
    # radegs: RaDe-GS 渲染器（默认）
    # gof: Gaussian Opacity Fields 渲染器
    
    # ========== Mesh-In-the-Loop 正则化（MILo 核心创新）==========
    parser.add_argument("--no_mesh_regularization", action="store_true")  # 禁用网格正则化
    parser.add_argument("--mesh_config", type=str, default="default")  # 网格配置文件
    # 高斯管理
    parser.add_argument("--dense_gaussians", action="store_true")  # 使用密集高斯模式
    parser.add_argument("--detach_gaussian_rendering", action="store_true")  # 分离高斯渲染（不计算梯度）

    # ========== 密集化和简化（受 Mini-Splatting2 启发）==========
    # 用于修剪、密集化和高斯枢轴选择
    parser.add_argument("--imp_metric", required=True, type=str, choices=["outdoor", "indoor"])  # 重要性度量（室内/室外场景）
    parser.add_argument("--config_path", type=str, default="./milo/configs/fast")  # 训练配置路径
    
    # 激进克隆（Aggressive Cloning）
    parser.add_argument("--aggressive_clone_from_iter", type=int, default = 500)  # 从哪个迭代开始激进克隆
    parser.add_argument("--aggressive_clone_interval", type=int, default = 250)  # 激进克隆间隔
    
    # 深度重新初始化（Depth Reinitialization）
    parser.add_argument("--warn_until_iter", type=int, default = 3_000)  # 预热迭代次数
    parser.add_argument("--depth_reinit_iter", type=int, default=2_000)  # 深度重新初始化的迭代次数
    parser.add_argument("--num_depth_factor", type=float, default=1)  # 深度点数量因子
    
    # 简化（Simplification）
    parser.add_argument("--simp_iteration1", type=int, default = 3_000)  # 第一次简化迭代
    parser.add_argument("--simp_iteration2", type=int, default = 8_000)  # 第二次简化迭代
    parser.add_argument("--sampling_factor", type=float, default = 0.6)  # 采样因子
    
    # ========== 深度-法线一致性正则化（受 2DGS, GOF, RaDe-GS 启发）==========
    parser.add_argument("--regularization_from_iter", type=int, default = 3_000)  # 从哪个迭代开始正则化
    parser.add_argument("--lambda_depth_normal", type=float, default = 0.05)  # 深度-法线损失权重
    
    # ========== 深度顺序正则化（学习先验，不在论文中）==========
    # 此损失依赖于 Depth-AnythingV2，不在 MILo 论文中使用
    # 在论文中，MILo 不依赖任何学习先验
    parser.add_argument("--depth_order", action="store_true")  # 启用深度顺序正则化
    parser.add_argument("--depth_order_config", type=str, default="default")  # 深度顺序配置
    
    # ========== 3D Mip 滤波器（受 Mip-Splatting 启发）==========
    parser.add_argument("--disable_mip_filter", action="store_true", default=False)  # 禁用 Mip 滤波器
    parser.add_argument("--update_mip_filter_every", type=int, default=100)  # Mip 滤波器更新频率

    # ========== 外观网络（曝光感知损失,受 GOF 启发）==========
    parser.add_argument("--decoupled_appearance", action="store_true")  # 使用解耦外观网络处理曝光变化

    # ========== 日志记录 ==========
    parser.add_argument("--log_interval", type=int, default=None)  # 日志记录间隔
    parser.add_argument("--wandb_project", type=str, default=None)  # WandB 项目名称
    parser.add_argument("--wandb_entity", type=str, default=None)  # WandB 实体名称
    
    # ========== 解析命令行参数 ==========
    args = parser.parse_args(sys.argv[1:])

    # 从配置文件读取参数
    args = read_config(parser)
    args.save_iterations.append(args.iterations)
    if not -1 in args.test_iterations:
        args.test_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    args.mesh_regularization = not args.no_mesh_regularization
    
    # 如果没有指定端口，随机选择一个
    if args.port == -1:
        args.port = np.random.randint(5000, 9000)
        print(f"Using random port: {args.port}")
    
    # ========== 加载深度顺序正则化配置（不在 MILo 论文中使用）==========
    if args.depth_order:
        # 获取深度顺序配置文件
        depth_order_config_file = os.path.join(BASE_DIR, "configs", "depth_order", f"{args.depth_order_config}.yaml")
        with open(depth_order_config_file, "r") as f:
            depth_order_config = yaml.safe_load(f)
    else:
        depth_order_config = None
        
    # ========== 加载 Mesh-In-the-Loop 正则化配置 ==========
    if args.mesh_regularization:
        # 获取网格正则化配置文件
        mesh_config_file = os.path.join(BASE_DIR, "configs", "mesh", f"{args.mesh_config}.yaml")
        with open(mesh_config_file, "r") as f:
            mesh_config = yaml.safe_load(f)
        print(f"[INFO] Using mesh regularization with config: {args.mesh_config}")
    else:
        mesh_config = None
    
    # 打印重要性度量信息
    print(f"[INFO] Using importance metric: {args.imp_metric}.")
    
    # 打印高斯渲染分离信息
    if args.detach_gaussian_rendering:
        print(f"[INFO] Detaching Gaussian rendering for mesh regularization.")
    
    # ========== 导入渲染函数 ==========
    print(f"[INFO] Using {args.rasterizer} as rasterizer.")
    if args.rasterizer == "radegs":
        # 使用 RaDe-GS 渲染器
        from gaussian_renderer.radegs import render_radegs as render
        from gaussian_renderer.radegs import integrate_radegs as integrate
    elif args.rasterizer == "gof":
        # 使用 GOF（Gaussian Opacity Fields）渲染器
        from gaussian_renderer.gof import render_gof as render
        from gaussian_renderer.gof import integrate_gof as integrate
        
    # ========== 初始化系统状态（随机数生成器）==========
    safe_state(args.quiet)

    # ========== 启动 GUI 服务器，配置并运行训练 ==========
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    torch.cuda.synchronize()
    time_start=time.time()
    
    # 开始训练
    training(
        lp.extract(args), op.extract(args), pp.extract(args), 
        args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from, args,
        depth_order_config,
        mesh_config,
        args.log_interval,
    )

    torch.cuda.synchronize()
    time_end=time.time()
    time_total=time_end-time_start
    print('time: %fs'%(time_total))

    # 保存训练时间
    time_txt_path=os.path.join(args.model_path, r'time.txt')
    with open(time_txt_path, 'w') as f:  
        f.write(str(time_total)) 

    # 完成
    print("\nTraining complete.")
