# 训练过程监控指南

## 问题分析：为什么加了 MoGe 会出现 scaling 负值问题？

### 根本原因

**实际上这个问题很可能与 MoGe 没有直接关系**，而是 Gaussian Splatting 训练过程中的数值稳定性问题。但 MoGe 可能是**触发因素**：

#### 1. **深度尺度差异**
```
Depth-AnythingV2:
  - 输出: 相对深度（视差图）
  - 范围: 归一化到 [0, 1]
  - 类型: 相对深度，无单位

MoGe:
  - 输出: 度量深度（实际距离）
  - 范围: 实际米数（可能 1-100米或更大）
  - 类型: 绝对深度，单位为米
```

**影响**: 如果深度正则化权重不变，MoGe 的大数值深度会产生更大的 loss，导致更大的梯度。

#### 2. **梯度累积效应**
```python
# gaussian_model.py 中的密集化条件
selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
```

如果深度 loss 过大 → 梯度过大 → 更多点被选中密集化 → scaling 参数被频繁修改 → 数值不稳定

#### 3. **Scaling 参数的数学特性**
```python
# scaling 使用 exp 激活
self.scaling_activation = torch.exp

# 问题：
# 1. exp 函数理论上不会产生负值
# 2. 但 _scaling (log空间) 如果变成 -inf，exp(-inf) = 0
# 3. 如果梯度爆炸，_scaling 可能变成极端值
```

### 排查步骤

#### 步骤 1: 比较深度输出范围

在 `train.py` 中初始化深度后添加：

```python
# 在 train.py 的深度初始化之后
if depth_order_config.get('depth_estimator', 'dav2') == 'moge':
    depth_priors = initialize_depth_order_supervision_moge(...)
else:
    depth_priors = initialize_depth_order_supervision(...)

# 添加诊断代码
print("\n=== 深度先验统计 ===")
for idx, (depth, _) in enumerate(depth_priors):
    depth_min = depth.min().item()
    depth_max = depth.max().item()
    depth_mean = depth.mean().item()
    print(f"Image {idx}: 深度范围 [{depth_min:.4f}, {depth_max:.4f}], 平均 {depth_mean:.4f}")
    
    if depth_max > 100:
        print(f"  ⚠️  警告: 深度值很大，可能需要调整正则化权重")
print()
```

#### 步骤 2: 监控训练过程

在训练循环中添加健康检查：

```python
# 在 train.py 开头导入
import sys
sys.path.append('/home/liu/code/MILo')
from debug_scaling_issue import check_gaussian_model_health

# 在训练循环中（例如在 iteration % 100 == 0 时）
if iteration % 100 == 0:
    stats = check_gaussian_model_health(gaussians, iteration, verbose=True)
    
    # 如果检测到问题，记录并可选择性停止
    if stats['scaling_has_nan'] or stats['scaling_has_inf']:
        print(f"\n❌ 在迭代 {iteration} 检测到数值问题！")
        print("建议检查:")
        print("  1. 深度正则化权重是否过大")
        print("  2. 学习率是否合适")
        print("  3. 深度值范围是否正常")
```

#### 步骤 3: 添加梯度裁剪

在 `train.py` 的优化器步骤后添加：

```python
# 在 loss.backward() 之后，optimizer.step() 之前
loss.backward()

# 添加梯度裁剪，防止梯度爆炸
torch.nn.utils.clip_grad_norm_(gaussians.parameters(), max_norm=1.0)

gaussians.optimizer.step()
```

#### 步骤 4: 调整深度正则化权重

如果确认是深度值过大导致，修改配置文件：

```yaml
# milo/configs/depth_order/moge.yaml
depth_estimator: "moge"

# 调整权重（原来可能是 0.01，改为更小）
depth_order_weight: 0.001  # 或 0.0001

# 或者在深度归一化时缩放
depth_scale: 0.01  # 将深度值缩小 100 倍
```

#### 步骤 5: 检查深度归一化

查看 `milo/regularization/depth/moge.py`:

```python
def normalize_depth_for_loss(depth, min_depth=0.01, max_depth=100.0):
    """
    归一化深度图以用于 loss 计算
    
    建议：根据场景调整 max_depth
    - 室内场景: max_depth=10.0
    - 室外近距离: max_depth=50.0  
    - 室外远距离: max_depth=200.0
    """
    depth = torch.clamp(depth, min=min_depth, max=max_depth)
    depth_normalized = (depth - min_depth) / (max_depth - min_depth)
    return depth_normalized
```

### 推荐的诊断流程

```bash
# 1. 运行诊断脚本查看对比
python debug_scaling_issue.py --compare --suggestions

# 2. 修改 train.py 添加监控（见上面的代码）

# 3. 使用较小的数据集测试
python milo/train.py \
    -s data/gongan_chunk \
    -m output/test_moge_debug \
    --imp_metric outdoor \
    --rasterizer radegs \
    --eval -r 8 \
    --depth_order \
    --checkpoint_iterations 1000 2000

# 4. 观察日志输出，特别关注：
#    - 深度值范围
#    - scaling 参数统计
#    - 是否出现 NaN/Inf 警告

# 5. 如果在某个迭代出现问题，查看该迭代前后的 loss 变化
```

### 可能的修复方案

#### 方案 A: 调整正则化权重（最简单）

```yaml
# milo/configs/depth_order/moge.yaml
depth_order_weight: 0.0001  # 降低 10-100 倍
```

#### 方案 B: 添加深度缩放

在 `milo/regularization/depth/moge.py` 的 `apply_moge()` 中：

```python
def apply_moge(model, image, max_resolution=1024):
    """应用 MoGe 模型进行深度估计"""
    # ... 现有代码 ...
    
    output = model.infer(image, resolution_level=resolution_level, apply_mask=True)
    depth = output['depth']
    
    # 添加: 缩放深度值到合理范围
    depth_scale = 0.1  # 可配置
    depth = depth * depth_scale
    
    return output
```

#### 方案 C: 改进归一化策略

```python
def normalize_depth_for_loss(depth, percentile_range=(1, 99)):
    """
    使用百分位数进行自适应归一化
    """
    min_depth = torch.quantile(depth, percentile_range[0] / 100.0)
    max_depth = torch.quantile(depth, percentile_range[1] / 100.0)
    
    depth_normalized = (depth - min_depth) / (max_depth - min_depth + 1e-6)
    depth_normalized = torch.clamp(depth_normalized, 0.0, 1.0)
    
    return depth_normalized
```

#### 方案 D: 添加数值保护（已实现）

我们已经在所有 `torch.normal` 调用处添加了保护：

```python
stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
# 1) 把 NaN/Inf 替换为合理值
stds = torch.nan_to_num(stds, nan=1e-6, posinf=1e6, neginf=1e-6)
# 2) 确保最小是非常小的正数（避免 0）
stds = torch.clamp(stds, min=1e-6)
```

### 关键指标监控

训练时重点观察：

1. **Depth Loss**: 是否异常大（>10）
2. **Scaling Range**: 是否包含极端值（<1e-6 或 >1e6）
3. **Gradient Norm**: 是否突然爆炸（>100）
4. **密集化频率**: 是否过于频繁

### 实验对比建议

进行对照实验：

```bash
# 实验 1: 使用 DAv2（基线）
python milo/train.py -s data/test --depth_order \
    -m output/baseline_dav2 \
    --checkpoint_iterations 1000 2000

# 实验 2: 使用 MoGe 原始权重
python milo/train.py -s data/test --depth_order \
    -m output/test_moge_original \
    --checkpoint_iterations 1000 2000

# 实验 3: 使用 MoGe 降低权重
# 先修改 configs/depth_order/moge.yaml 降低权重
python milo/train.py -s data/test --depth_order \
    -m output/test_moge_reduced \
    --checkpoint_iterations 1000 2000

# 对比三个实验的：
# - 深度 loss 数值
# - scaling 参数分布
# - 是否出现数值问题
```

## 总结

**问题根源**: 不是 MoGe 本身有问题，而是：
1. MoGe 输出的度量深度值范围与 DAv2 不同
2. 如果正则化权重不变，会导致更大的梯度
3. 大梯度 + 密集化操作 → 数值不稳定

**解决思路**:
1. ✅ 添加数值保护（已完成）
2. 🔍 监控训练过程（使用 debug_scaling_issue.py）
3. ⚙️ 调整超参数（降低深度正则化权重）
4. 🧪 对比实验验证

**建议优先级**:
1. 先用监控脚本确认问题出现的时机
2. 对比 MoGe 和 DAv2 的深度输出范围
3. 调整正则化权重后重新训练
4. 如果问题持续，考虑添加梯度裁剪
