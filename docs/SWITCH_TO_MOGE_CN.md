# 如何将深度估计从 Depth-AnythingV2 切换到 MoGe

## 📋 快速指南

### 前提条件

1. **安装 MoGe**:
```bash
# 激活 milo 环境
conda activate milo

# 安装 MoGe
pip install git+https://github.com/microsoft/MoGe.git

# 验证安装
python -c "from moge.model import MoGeModel; print('MoGe installed successfully!')"
```

---

## 🎯 三种使用方式

### **方式 1：使用配置文件（推荐）**

#### 步骤 1：创建或修改配置文件

创建新的配置文件 `milo/configs/depth_order/moge.yaml`:

```yaml
# 使用 MoGe 深度估计器
depth_estimator: "moge"

# MoGe 配置
moge_model_name: "microsoft/MoGe"  # 或本地路径
moge_max_resolution: 1024

# 其他参数保持不变
depth_ratio: 0.0
weight_initial_value: 0.0
weight_update_iters: [3000, 7000, 15000, 20000, 25000]
weight_update_values: [1.0, 0.1, 0.01, 0.001, 0.0001]
max_pixel_shift_ratio: 0.05
normalize_loss: true
log_space: false
log_scale: 20.0
reduction: "mean"
```

#### 步骤 2：训练时指定配置

```bash
python train.py \
    -s /path/to/dataset \
    -m /path/to/output \
    --rasterizer radegs \
    --eval \
    --depth_order \
    --depth_order_config moge  # 使用 moge.yaml 配置
```

---

### **方式 2：修改现有配置文件**

编辑现有配置文件（如 `milo/configs/depth_order/default.yaml`）:

```yaml
# 将这一行：
depth_estimator: "dav2"

# 改为：
depth_estimator: "moge"

# 添加 MoGe 配置：
moge_model_name: "microsoft/MoGe"
moge_max_resolution: 1024
```

---

### **方式 3：使用命令行参数（需要修改代码）**

如果想通过命令行直接指定，需要在 `train.py` 中添加参数：

```python
# 在 train.py 的参数解析部分添加
parser.add_argument(
    "--depth_estimator", 
    type=str, 
    default="dav2",
    choices=["dav2", "moge"],
    help="Depth estimator type"
)
parser.add_argument(
    "--moge_model", 
    type=str, 
    default="microsoft/MoGe",
    help="MoGe model name or path"
)
```

---

## 🔧 完整训练示例

### **使用 Depth-AnythingV2（默认）**

```bash
python train.py \
    -s ./data/hj_chunk \
    -m ./output/hj_chunk_dav2 \
    --imp_metric outdoor \
    --rasterizer radegs \
    --eval \
    --depth_order \
    --depth_order_config default \
    -r 2
```

### **使用 MoGe**

```bash
python train.py \
    -s ./data/hj_chunk \
    -m ./output/hj_chunk_moge \
    --imp_metric outdoor \
    --rasterizer radegs \
    --eval \
    --depth_order \
    --depth_order_config moge \
    -r 2
```

---

## 📊 两种深度估计器对比

| 特性 | Depth-AnythingV2 | MoGe |
|------|-----------------|------|
| **深度类型** | 相对深度（归一化） | 度量深度（实际距离） |
| **精度** | 好 | 更好 |
| **速度** | 较快 | 中等 |
| **内存占用** | 较小 | 较大 |
| **输出** | 视差图 | 深度图 + 点云 + 内参 |
| **安装** | 已内置在 submodules | 需要额外安装 |
| **模型大小** | vitl: ~1GB | ~2GB |
| **适用场景** | 快速训练，相对深度足够 | 需要高精度深度 |

---

## ⚙️ 高级配置

### **调整 MoGe 分辨率**

如果 GPU 内存不足，降低最大分辨率：

```yaml
# moge.yaml
moge_max_resolution: 768  # 或 512
```

### **使用本地 MoGe 模型**

如果已下载 MoGe 模型到本地：

```yaml
# moge.yaml
moge_model_name: "/path/to/local/moge/checkpoint"
```

### **混合使用两种深度估计器**

虽然不推荐，但理论上可以训练两次：

```bash
# 第一次：使用 DAv2
python train.py ... --depth_order_config default

# 第二次：使用 MoGe
python train.py ... --depth_order_config moge
```

---

## 🐛 故障排除

### **问题 1：MoGe 导入失败**

**错误信息**：
```
ImportError: No module named 'moge'
```

**解决方法**：
```bash
pip install git+https://github.com/microsoft/MoGe.git
```

### **问题 2：GPU 内存不足**

**错误信息**：
```
CUDA out of memory
```

**解决方法**：
1. 降低 `moge_max_resolution`:
   ```yaml
   moge_max_resolution: 512  # 从 1024 降到 512
   ```

2. 或者使用 CPU 推理（慢）：
   修改 `train.py` 中的 device 参数：
   ```python
   depth_priors = initialize_depth_order_supervision_moge(
       scene=scene,
       config=depth_order_config,
       device='cpu',  # 改为 cpu
   )
   ```

### **问题 3：MoGe 推理太慢**

**解决方法**：
1. 降低分辨率（见上）
2. 考虑使用 Depth-AnythingV2（更快）
3. 预先计算所有深度图并保存（修改初始化函数）

---

## 📝 代码修改总结

你的理解完全正确！我们做了以下修改：

### **1. 新增文件**

```
milo/regularization/depth/moge.py                    # MoGe 包装器
milo/configs/depth_order/moge.yaml                   # MoGe 配置文件
```

### **2. 修改文件**

```
milo/regularization/regularizer/depth_order.py       # 添加 initialize_depth_order_supervision_moge()
milo/train.py                                        # 添加模型选择逻辑
```

### **3. 修改点**

#### `regularizer/depth_order.py`:
- ✅ 添加 `initialize_depth_order_supervision_moge()` 函数
- ✅ 保留原有的 `initialize_depth_order_supervision()` 函数

#### `train.py`:
- ✅ 导入新函数：`initialize_depth_order_supervision_moge`
- ✅ 添加模型选择逻辑：
  ```python
  depth_estimator_type = depth_order_config.get('depth_estimator', 'dav2')
  if depth_estimator_type == 'moge':
      depth_priors = initialize_depth_order_supervision_moge(...)
  else:
      depth_priors = initialize_depth_order_supervision(...)
  ```

---

## 🎓 最佳实践

1. **首次使用**：先用 Depth-AnythingV2 快速验证流程
2. **追求精度**：再切换到 MoGe 提升深度质量
3. **内存优化**：根据 GPU 内存调整 `moge_max_resolution`
4. **保存先验**：如果数据集固定，可以预先计算并保存深度先验

---

## ✅ 验证安装

运行以下脚本验证一切正常：

```python
# test_moge.py
import torch
from regularization.depth.moge import load_moge, apply_moge
from PIL import Image
import numpy as np

# 加载模型
model = load_moge(model_name='microsoft/MoGe', device='cuda')

# 测试图像
test_image = torch.rand(512, 512, 3)  # 随机图像

# 推理
depth = apply_moge(model, test_image, max_resolution=512)

print(f"✅ MoGe 测试成功！")
print(f"   输入尺寸: {test_image.shape}")
print(f"   输出尺寸: {depth.shape}")
print(f"   深度范围: [{depth.min():.2f}, {depth.max():.2f}]")
```

运行：
```bash
python test_moge.py
```

---

## 🚀 总结

你的方案完全正确！只需要：

1. ✅ 创建 `milo/regularization/depth/moge.py`（已完成）
2. ✅ 在 `regularizer/depth_order.py` 添加 `initialize_depth_order_supervision_moge()`（已完成）
3. ✅ 修改 `train.py` 添加模型选择逻辑（已完成）
4. ✅ 创建配置文件 `configs/depth_order/moge.yaml`（已完成）

现在你可以通过修改配置文件中的 `depth_estimator: "moge"` 来轻松切换深度估计器！🎉
