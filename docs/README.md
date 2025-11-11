# MILo 项目文档目录

本目录包含 MILo 项目的所有优化和配置文档。

---

## 📚 文档列表

### 🚀 性能优化

#### 1. [MT_OPTIMIZATION_SUMMARY.md](./MT_OPTIMIZATION_SUMMARY.md)
**Marching Tetrahedra 算法优化 - 详细说明文档**

- **优化日期**: 2025-11-11
- **性能提升**: MT 模块 6倍加速，整体训练 1.8倍加速
- **内容**:
  - 完整的优化原理解释
  - 所有修改位置的详细说明（12 处修改）
  - 性能分析和显存影响
  - 验证方法和故障排查
  - 使用说明和技术细节

**推荐阅读**: ⭐⭐⭐⭐⭐ (必读，了解优化原理和实施细节)

---

#### 2. [MT_OPTIMIZATION_QUICK_GUIDE.md](./MT_OPTIMIZATION_QUICK_GUIDE.md)
**Marching Tetrahedra 算法优化 - 快速查找指南**

- **优化日期**: 2025-11-11
- **内容**:
  - 简洁的修改位置表格
  - 核心代码片段
  - 快速验证清单
  - 关键搜索关键字

**推荐阅读**: ⭐⭐⭐⭐ (快速查找修改位置，适合代码审查)

---

#### 3. [MT_OPTIMIZATION_COMPARISON.md](./MT_OPTIMIZATION_COMPARISON.md)
**Marching Tetrahedra 算法优化 - 修改对照表**

- **优化日期**: 2025-11-11
- **内容**:
  - 修改前后的代码逐行对比
  - 完整的验证检查清单
  - 代码完整性测试方法
  - 性能对比测试方法

**推荐阅读**: ⭐⭐⭐⭐ (检查修改是否正确，验证实施)

---

### 🔧 配置与集成

#### 3. [MOGE_INTEGRATION_SUMMARY_CN.md](./MOGE_INTEGRATION_SUMMARY_CN.md)
**MoGe 深度估计器集成总结**

- **集成日期**: 2025-11-07
- **内容**:
  - MoGe vs Depth-AnythingV2 对比
  - 集成步骤和配置说明
  - 参数调优建议
  - 常见问题解决

**推荐阅读**: ⭐⭐⭐⭐ (使用 MoGe 深度监督的必读)

---

#### 4. [SWITCH_TO_MOGE_CN.md](./SWITCH_TO_MOGE_CN.md)
**切换到 MoGe 的快速指南**

- **更新日期**: 2025-11-07
- **内容**:
  - 快速切换步骤
  - 配置文件修改
  - 运行示例

**推荐阅读**: ⭐⭐⭐ (快速入门)

---

### 📊 监控与调试

#### 5. [MONITORING_TRAINING.md](./MONITORING_TRAINING.md)
**训练监控和调试指南**

- **更新日期**: 2025-11-07
- **内容**:
  - 训练过程监控方法
  - 显存使用分析
  - 性能瓶颈诊断
  - 常见问题排查

**推荐阅读**: ⭐⭐⭐⭐ (训练调试必备)

---

## 🗂️ 文档分类索引

### 按主题分类

#### 性能优化
- [MT_OPTIMIZATION_SUMMARY.md](./MT_OPTIMIZATION_SUMMARY.md) - MT 算法优化详解
- [MT_OPTIMIZATION_QUICK_GUIDE.md](./MT_OPTIMIZATION_QUICK_GUIDE.md) - MT 优化快速查找
- [MT_OPTIMIZATION_COMPARISON.md](./MT_OPTIMIZATION_COMPARISON.md) - MT 优化对照表

#### 深度监督
- [MOGE_INTEGRATION_SUMMARY_CN.md](./MOGE_INTEGRATION_SUMMARY_CN.md) - MoGe 集成总结
- [SWITCH_TO_MOGE_CN.md](./SWITCH_TO_MOGE_CN.md) - MoGe 快速指南

#### 训练调试
- [MONITORING_TRAINING.md](./MONITORING_TRAINING.md) - 训练监控指南

---

### 按日期排序

| 日期 | 文档 | 主题 |
|------|------|------|
| 2025-11-11 | MT_OPTIMIZATION_SUMMARY.md | MT 算法优化 |
| 2025-11-11 | MT_OPTIMIZATION_QUICK_GUIDE.md | MT 快速指南 |
| 2025-11-11 | MT_OPTIMIZATION_COMPARISON.md | MT 优化验证 |
| 2025-11-07 | MOGE_INTEGRATION_SUMMARY_CN.md | MoGe 集成 |
| 2025-11-07 | SWITCH_TO_MOGE_CN.md | MoGe 快速指南 |
| 2025-11-07 | MONITORING_TRAINING.md | 训练监控 |

---

## 🚀 快速开始

### 新用户推荐阅读顺序

1. **了解深度监督**: 
   - 先读 [SWITCH_TO_MOGE_CN.md](./SWITCH_TO_MOGE_CN.md)
   - 再读 [MOGE_INTEGRATION_SUMMARY_CN.md](./MOGE_INTEGRATION_SUMMARY_CN.md)

2. **了解性能优化**:
   - 读 [MT_OPTIMIZATION_SUMMARY.md](./MT_OPTIMIZATION_SUMMARY.md)

3. **训练调试**:
   - 读 [MONITORING_TRAINING.md](./MONITORING_TRAINING.md)

### 遇到问题时

| 问题类型 | 查看文档 |
|---------|---------|
| 训练太慢 | MT_OPTIMIZATION_SUMMARY.md |
| 显存不足 | MONITORING_TRAINING.md |
| 深度监督效果差 | MOGE_INTEGRATION_SUMMARY_CN.md |
| 修改代码验证 | MT_OPTIMIZATION_COMPARISON.md |

---

## 📝 文档贡献

如需添加新文档或更新现有文档，请遵循以下规范：

### 文档命名规范
- 英文大写加下划线: `FEATURE_NAME_SUMMARY.md`
- 中文版本添加 `_CN` 后缀: `FEATURE_NAME_SUMMARY_CN.md`
- 日期格式: YYYY-MM-DD

### 文档结构建议
1. 标题和概述
2. 修改/集成内容
3. 使用说明
4. 验证方法
5. 故障排查
6. 技术细节

---

## 🔗 相关链接

- **项目根目录**: `/home/liu/code/MILo`
- **代码目录**: `/home/liu/code/MILo/milo`
- **配置文件**: `/home/liu/code/MILo/milo/configs`
- **训练脚本**: `/home/liu/code/MILo/milo/train.py`

---

## 📊 优化效果总结

### MT 算法优化 (2025-11-11)
- **MT 模块**: 60ms → 10ms (**6倍加速**)
- **整体 Mesh Loop**: 120ms → 66ms (**1.8倍加速**)
- **显存增加**: ~150MB (<1%)

### MoGe 集成 (2025-11-07)
- **深度质量**: 度量深度 vs 相对深度
- **泛化能力**: 24 个数据集训练，更强
- **配置优化**: 显存友好的推荐配置

---

**最后更新**: 2025-11-11  
**维护者**: MILo 优化团队
