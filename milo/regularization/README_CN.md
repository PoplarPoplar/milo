# MILo 正则化模块详解

## 📁 目录结构

```
regularization/
├── depth/                          # 深度相关工具（底层实现）
│   ├── depth_order.py             # 深度顺序损失计算
│   └── depthanythingv2.py         # Depth-AnythingV2 模型加载
│
├── regularizer/                    # 正则化器（高层集成）
│   ├── depth_order.py             # 深度顺序正则化器
│   └── mesh.py                     # Mesh-In-the-Loop 正则化器
│
└── sdf/                            # SDF（Signed Distance Function）相关
    ├── depth_fusion.py            # 深度融合计算 SDF
    ├── integration.py             # 高斯积分计算 SDF
    └── learnable.py               # 可学习 SDF 初始化与优化
```

---

## 🎯 核心概念

### 1. 两层架构设计

MILo 的正则化采用**两层架构**：

- **底层（`depth/`, `sdf/`）**：提供通用的数学函数和模型
- **高层（`regularizer/`）**：管理训练流程中的正则化逻辑

这种设计使得：
- 底层函数可复用（如 `compute_depth_order_loss` 可用于不同场景）
- 高层正则化器处理训练相关的逻辑（初始化、权重调度、状态管理等）

---

## 📂 各子目录详解

### `depth/` - 深度相关工具

#### `depth_order.py`
**作用**：计算深度顺序损失的核心数学逻辑

**主要函数**：
1. `depth_order_weight_schedule(iteration, schedule)`
   - 根据训练迭代次数返回权重系数
   - 支持多种调度策略：default, strong, weak, none

2. `compute_depth_order_loss(depth, prior_depth, ...)`
   - 计算深度顺序损失
   - **核心思想**：对每个像素，随机选择附近像素，比较相对深度顺序
   - 不要求先验深度绝对准确，只要求相对顺序一致

**使用场景**：
- 用于深度顺序正则化（非论文方法，额外实现）
- 鼓励渲染深度与单目估计深度保持相对顺序一致

---

#### `depthanythingv2.py`
**作用**：加载和使用 Depth-AnythingV2 单目深度估计模型

**主要函数**：
1. `load_depthanything(checkpoint_dir, encoder, device)`
   - 加载 DAv2 模型
   - 支持 4 种编码器：vits（小）, vitb（基础）, vitl（大）, vitg（巨大）

2. `apply_depthanything(model, image)`
   - 对单张 RGB 图像应用深度估计
   - 返回归一化的视差图

**注意事项**：
- 输入是 RGB 格式，值范围 [0, 1]
- 输出是视差（disparity），需转换为深度：`depth = 1 / (a + b * disp)`

---

#### `moge.py` ⭐ **新增**
**作用**：加载和使用 MoGe 单目几何估计模型

**主要函数**：
1. `load_moge(model_name, device)`
   - 加载 MoGe 模型
   - 支持从 HuggingFace 或本地路径加载

2. `apply_moge(model, image, max_resolution)`
   - 对单张 RGB 图像应用深度估计
   - 返回度量深度图（metric depth）

3. `normalize_depth_for_loss(depth)`
   - 归一化深度图用于损失计算

**优势**：
- 输出度量深度（实际距离），不是相对深度
- 比 Depth-AnythingV2 更准确
- 还可输出点云和相机内参

**注意事项**：
- 需要安装：`pip install git+https://github.com/microsoft/MoGe.git`
- 输出需要归一化才能与 DAv2 兼容使用

---

### `regularizer/` - 正则化器

#### `depth_order.py`
**作用**：将深度顺序正则化集成到训练流程

**主要函数**：
1. `initialize_depth_order_supervision(scene, config, device)`
   - **训练前调用一次**（使用 Depth-AnythingV2）
   - 为所有训练图像预计算深度先验
   - 将先验存储到 CPU 以节省 GPU 内存

2. `initialize_depth_order_supervision_moge(scene, config, device)` ⭐ **新增**
   - **训练前调用一次**（使用 MoGe）
   - 为所有训练图像预计算深度先验
   - 支持度量深度估计

3. `compute_depth_order_regularization(iteration, rendered_depth, ...)`
   - **每个训练步骤调用**
   - 根据迭代次数调整权重
   - 计算当前视角的深度顺序损失

**工作流程**：
```
训练开始 → initialize_depth_order_supervision() 或
           initialize_depth_order_supervision_moge()
         ↓ (生成所有图像的深度先验)
训练循环 → compute_depth_order_regularization()
         ↓ (每步计算损失)
训练结束
```

---

#### `mesh.py` ⭐ **MILo 核心创新**
**作用**：Mesh-In-the-Loop 正则化器（论文核心方法）

**主要函数**：
1. `initialize_mesh_regularization(scene, config)`
   - 初始化网格渲染器
   - 初始化网格状态字典

2. `compute_mesh_regularization(iteration, render_pkg, viewpoint_cam, ...)`
   - **MILo 的核心函数**，计算网格正则化损失
   - 包含完整的 Mesh-In-the-Loop 流程

**Mesh-In-the-Loop 完整流程**：

```
1. Voronoi 采样
   ├─ 从高斯点云中采样 Voronoi 点
   ├─ 可选：根据不透明度/表面采样进行降采样
   └─ 输出：voronoi_points (N_voronoi, 3)

2. Delaunay 四面体化
   ├─ 对 Voronoi 点进行 Delaunay 三角化
   ├─ 使用 C++ 扩展加速
   └─ 输出：delaunay_tets (N_tets, 4)

3. SDF 计算
   ├─ 为每个 Voronoi 点计算 SDF 值
   ├─ 方法1: integration（高斯不透明度积分）
   ├─ 方法2: depth_fusion（深度融合）
   └─ 输出：current_voronoi_sdf (N_voronoi,)

4. Marching Tetrahedra
   ├─ 提取等值面（isosurface）
   ├─ 生成网格顶点和面
   └─ 输出：verts, faces

5. 网格渲染
   ├─ 渲染网格深度图
   ├─ 渲染网格法线图
   └─ 输出：mesh_depth, mesh_normal

6. 损失计算
   ├─ mesh_depth_loss: 网格深度与高斯深度一致性
   ├─ mesh_normal_loss: 网格法线与高斯法线一致性
   ├─ occupied_centers_loss: 强制高斯中心在表面附近
   └─ occupancy_labels_loss: 占用标签一致性
```

**损失项详解**：

| 损失项 | 作用 | 计算方式 |
|--------|------|---------|
| **mesh_depth_loss** | 确保网格深度与高斯深度一致 | 比较网格渲染深度与高斯渲染深度 |
| **mesh_normal_loss** | 确保网格法线与高斯法线一致 | 比较网格法线与从深度计算的法线 |
| **occupied_centers_loss** | 强制高斯中心在表面附近 | 鼓励表面高斯的 SDF 值接近 isosurface |
| **occupancy_labels_loss** | 引导 SDF 学习正确的占用关系 | 二元交叉熵损失 |

**状态管理**：

`mesh_state` 字典存储：
- `delaunay_tets`: Delaunay 四面体
- `delaunay_xyz_idx`: 采样的高斯点索引
- `voronoi_occupancy_labels`: 占用标签
- `reset_delaunay_samples`: 是否重置 Delaunay 采样
- `reset_sdf_values`: 是否重置 SDF 值

---

### `sdf/` - SDF 计算

#### `integration.py`
**作用**：通过高斯不透明度积分计算 SDF

**主要函数**：
1. `evaluate_sdf_values(points, views, gaussians, ...)`
   - 对给定点计算 SDF 值
   - 方法：积分高斯的不透明度贡献

2. `evaluate_cull_sdf_values(...)`
   - 带遮挡剔除的 SDF 计算
   - 更精确，但计算量更大

**核心思想**：
- 对每个点，从多个视角积分高斯的不透明度
- 不透明度高 → 点在物体内部 → SDF < 0
- 不透明度低 → 点在物体外部 → SDF > 0

---

#### `depth_fusion.py`
**作用**：通过深度融合计算 SDF（类似 TSDF）

**主要类**：
`AdaptiveTSDF`: 自适应 TSDF 体积

**主要函数**：
1. `evaluate_sdf_values(points, views, ...)`
   - 通过深度融合计算 SDF
   - 使用渲染深度图进行融合

2. `evaluate_mesh_occupancy(points, views, mesh, ...)`
   - 计算网格的占用关系
   - 用于生成占用标签

3. `evaluate_mesh_colors(...)`
   - 为网格顶点着色
   - 用于网格导出

**核心思想**：
- 类似传统 TSDF（Truncated Signed Distance Function）
- 从多个视角的深度图融合 SDF
- 支持截断距离（truncation margin）

---

#### `learnable.py`
**作用**：可学习 SDF 的初始化和优化

**主要函数**：
1. `compute_initial_sdf_with_binary_search(...)`
   - 使用二分搜索初始化 SDF
   - 提高初始 SDF 的准确性

2. `refine_intersections_with_binary_search(...)`
   - 细化等值面交点
   - 使用二分搜索逼近精确交点

3. `linearize_sdf_values(...)`
   - 线性化 SDF 值
   - 使 SDF 在等值面附近更线性

4. `convert_sdf_to_occupancy(sdf)` / `convert_occupancy_to_sdf(occupancy)`
   - 在 SDF 和占用度之间转换
   - `sdf ∈ [-1, 1]` ↔ `occupancy ∈ [0.005, 0.995]`

**核心思想**：
- SDF 是可学习的（存储为高斯的属性）
- 初始化很重要：使用二分搜索 + 线性化
- 训练过程中可选择性重置 SDF（EMA 更新）

---

## 🔄 两个正则化器的对比

| 特性 | 深度顺序正则化 | Mesh-In-the-Loop 正则化 |
|------|---------------|----------------------|
| **论文中使用** | ❌ 否（额外实现） | ✅ 是（核心创新） |
| **依赖** | Depth-AnythingV2 | 仅高斯点云 |
| **计算量** | 较小 | 较大 |
| **作用** | 引导相对深度顺序 | 提取高质量网格 |
| **何时使用** | 可选，场景几何复杂时 | 必选，MILo 的核心 |
| **初始化** | 预计算深度先验 | 初始化网格渲染器 |
| **训练中** | 计算顺序损失 | 完整的网格提取和损失计算 |

---

## 💡 使用建议

### 深度顺序正则化
- **何时启用**：场景几何复杂，需要额外的深度引导
- **调度策略**：
  - `default`: 适合大多数场景，逐渐降低权重
  - `strong`: 场景几何不明确时
  - `weak`: 场景已有良好初始化时
  - `none`: 不使用

### Mesh-In-the-Loop 正则化
- **必须启用**：这是 MILo 的核心
- **关键参数**：
  - `start_iter`: 何时开始网格正则化（建议 3000）
  - `delaunay_reset_interval`: Delaunay 重置间隔
  - `sdf_reset_interval`: SDF 重置间隔
  - `n_max_points_in_delaunay`: 最大 Delaunay 点数（控制计算量）

---

## 🎓 学习路径

1. **入门**：
   - 先理解 `depth/depth_order.py`（最简单的损失计算）
   - 再看 `regularizer/depth_order.py`（如何集成到训练）

2. **进阶**：
   - 学习 `sdf/integration.py`（SDF 计算基础）
   - 理解 `sdf/learnable.py`（可学习 SDF）

3. **核心**：
   - 深入 `regularizer/mesh.py`（MILo 核心）
   - 理解完整的 Mesh-In-the-Loop 流程

---

## 📊 代码调用关系

```
train.py (训练主循环)
    │
    ├─→ initialize_depth_order_supervision()      # 训练前
    │      └─→ load_depthanything()
    │      └─→ apply_depthanything()
    │
    ├─→ initialize_mesh_regularization()          # 训练前
    │
    └─→ training_loop:
           │
           ├─→ compute_depth_order_regularization()  # 每步
           │      └─→ compute_depth_order_loss()
           │
           └─→ compute_mesh_regularization()         # 每步（核心）
                  ├─→ get_tetra_points()
                  ├─→ triangulate()
                  ├─→ evaluate_cull_sdf_values() 或
                  │   evaluate_sdf_values()
                  ├─→ marching_tetrahedra()
                  ├─→ mesh_renderer()
                  └─→ 计算各项损失
```

---

## 🚀 总结

1. **两层架构**：底层提供数学函数，高层管理训练流程
2. **两个正则化器**：
   - 深度顺序：可选，辅助引导
   - Mesh-In-the-Loop：必选，核心创新
3. **三种 SDF 计算**：
   - Integration: 高斯不透明度积分
   - Depth Fusion: 深度图融合
   - Learnable: 可学习 + 优化
4. **完整流程**：Voronoi 采样 → Delaunay → SDF → Marching Tetrahedra → 渲染 → 损失

希望这份文档能帮助你理解 MILo 的正则化模块！🎉
