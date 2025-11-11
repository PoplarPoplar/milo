# MoGe 模型测试指南

## 📋 测试文件说明

`test_moge_loading.py` 是一个专门用于测试 MoGe 模型加载和推理的脚本。

## 🚀 使用方法

### 1. 基本测试（使用合成图像）

```bash
# 测试本地模型
python test_moge_loading.py --model_path /path/to/moge-2-vitl-normal.pt

# 测试 HuggingFace 模型
python test_moge_loading.py --model_path Ruicheng/moge-2-vitl-normal

# 指定设备
python test_moge_loading.py --model_path /path/to/model.pt --device cuda
```

### 2. 使用真实图像测试

```bash
python test_moge_loading.py \
    --model_path /path/to/model.pt \
    --image_path /path/to/test_image.jpg
```

### 3. 保存测试结果

```bash
python test_moge_loading.py \
    --model_path /path/to/model.pt \
    --save_output \
    --output_dir ./test_results
```

### 4. 完整测试

```bash
python test_moge_loading.py \
    --model_path /path/to/moge-2-vitl-normal.pt \
    --device cuda \
    --image_path /path/to/image.jpg \
    --save_output \
    --output_dir ./moge_test_output
```

## 📊 测试内容

脚本会执行以下 3 个测试：

1. **TEST 1: 模型加载测试**
   - 验证模型文件是否存在
   - 验证 MoGe 库是否正确安装
   - 验证模型是否能成功加载到指定设备

2. **TEST 2: 模型推理测试**
   - 测试图像预处理
   - 测试模型前向推理
   - 验证输出深度图的形状和数值范围

3. **TEST 3: 深度归一化测试**
   - 测试深度图归一化功能
   - 验证归一化后的值范围 [0, 1]

## 📈 输出示例

```
============================================================
MoGe 模型加载测试
============================================================
Model path: /path/to/moge-2-vitl-normal.pt
Device: cuda
Image path: Synthetic test image
Save output: True

============================================================
TEST 1: 模型加载测试
============================================================
[INFO] Loading MoGe-2 model from /path/to/model.pt...
[INFO] Loading model from local path: /path/to/model.pt
[INFO] MoGe-2 model loaded successfully on cuda.
[PASS] ✅ 模型加载成功

============================================================
TEST 2: 模型推理测试
============================================================
[TEST] Using synthetic test image
[INFO] Input image shape: torch.Size([3, 512, 512])
[TEST] Running inference...
[PASS] ✅ 推理成功
[INFO] Depth shape: torch.Size([512, 512])
[INFO] Depth range: [0.123, 5.678]

============================================================
TEST 3: 深度归一化测试
============================================================
[PASS] ✅ 归一化成功
[INFO] Normalized depth range: [0.000, 1.000]
[PASS] ✅ 归一化范围验证通过

============================================================
测试总结
============================================================
✅ 模型加载: 成功
✅ 模型推理: 成功
✅ 深度归一化: 成功
✅ 结果已保存到: ./test_output

[SUMMARY] ✅ 所有测试通过！
```

## 🔧 故障排除

### 问题 1: 找不到模型文件

```
[FAIL] ❌ 模型加载失败: Model file not found
```

**解决方法**：
- 检查模型路径是否正确
- 确保 `.pt` 文件存在
- 使用绝对路径而非相对路径

### 问题 2: MoGe 未安装

```
[WARNING] MoGe not installed. Please install it...
```

**解决方法**：
```bash
pip install git+https://github.com/microsoft/MoGe.git
```

### 问题 3: CUDA 内存不足

```
RuntimeError: CUDA out of memory
```

**解决方法**：
- 使用 CPU：`--device cpu`
- 降低分辨率（修改代码中的 `max_resolution`）

### 问题 4: 导入错误

```
ImportError: cannot import name 'MoGeModel'
```

**解决方法**：
- 确保 MoGe 库版本正确
- 尝试重新安装：`pip uninstall moge && pip install git+https://github.com/microsoft/MoGe.git`

## 📁 输出文件

测试脚本会在 `--output_dir` 指定的目录下生成：

- `depth_raw.png` - 原始深度图可视化（Turbo 色彩映射）
- `depth_normalized.png` - 归一化深度图可视化

## 💡 提示

1. **首次运行**：建议先用合成图像测试，确保模型加载正常
2. **本地模型**：建议使用绝对路径，避免路径问题
3. **GPU 测试**：如果有 CUDA，建议使用 `--device cuda` 加速
4. **保存结果**：使用 `--save_output` 可以直观查看深度估计效果

## 🎯 快速诊断命令

```bash
# 最简单的测试（合成图像 + 默认参数）
python test_moge_loading.py --model_path /path/to/model.pt

# 完整诊断（真实图像 + 保存结果）
python test_moge_loading.py \
    --model_path /path/to/model.pt \
    --image_path data/test.jpg \
    --save_output \
    --output_dir debug_output
```
