# MT 算法优化 - 快速查找指南

## 🔍 快速定位修改位置

所有修改都有标记：`# ============================================================================`

### 方法 1: 搜索关键字
在 VSCode 中按 `Ctrl+Shift+F`，搜索：
- `MT 算法优化`
- `2025-11-11`
- `delaunay_edges`
- `tet_edge_ids`

---

## 📂 修改文件列表

### 文件 1: `/milo/utils/tetmesh.py` (6 处修改)

| # | 位置 | 搜索关键字 | 说明 |
|---|------|-----------|------|
| 1 | 开头 | `compute_tet_edge_mapping` | 新增函数：计算边映射 |
| 2 | `_unbatched_marching_tetrahedra` 签名 | `edge_vertices=None` | 添加可选参数 |
| 3 | `valid_tets` 之后 | `if edge_vertices is None` | 核心优化逻辑 |
| 4 | `marching_tetrahedra` 签名 | `def marching_tetrahedra(` | 添加可选参数 |
| 5 | `list_of_outputs` | `edge_vertices, tet_edge_ids` | 传递缓存 |

### 文件 2: `/milo/regularization/regularizer/mesh.py` (6 处修改)

| # | 位置 | 搜索关键字 | 说明 |
|---|------|-----------|------|
| 1 | `initialize_mesh_regularization` | `"delaunay_edges": None` | 初始化缓存字段 |
| 2 | `compute_mesh_regularization` 开头 | `delaunay_edges = mesh_state.get` | 读取缓存 |
| 3 | `cpp.triangulate` 之后 | `compute_tet_edge_mapping` | 计算边映射 |
| 4 | `marching_tetrahedra(` 调用 | `edge_vertices=delaunay_edges` | 传递缓存 |
| 5 | state 更新 | `mesh_state["delaunay_edges"]` | 保存缓存 |
| 6 | `reset_mesh_state` | `"delaunay_edges": None` | 清空缓存 |

---

## 🎯 核心代码片段

### 新增函数 (tetmesh.py)
```python
def compute_tet_edge_mapping(tets):
    # 计算边映射关系
    # 返回：edge_vertices, tet_edge_ids
```

### 优化逻辑 (tetmesh.py)
```python
if edge_vertices is None or tet_edge_ids is None:
    # 第一次：使用 torch.unique (慢)
    unique_edges, idx_map = torch.unique(...)
else:
    # 后续：直接索引 (快)
    unique_edges = edge_vertices.to(device)
    idx_map = tet_edge_ids.to(device)[valid_tets].reshape(-1)
```

### 调用方式 (mesh.py)
```python
# 计算边映射
from utils.tetmesh import compute_tet_edge_mapping
delaunay_edges, delaunay_edge_ids = compute_tet_edge_mapping(delaunay_tets)

# 使用缓存
verts_list, scale_list, faces_list, _ = marching_tetrahedra(
    vertices=voronoi_points[None],
    tets=delaunay_tets,
    sdf=current_voronoi_sdf.reshape(1, -1),
    scales=voronoi_scale[None],
    edge_vertices=delaunay_edges,      # ← 传递缓存
    tet_edge_ids=delaunay_edge_ids,   # ← 传递缓存
)
```

---

## ✅ 验证清单

- [ ] `tetmesh.py` 有 `compute_tet_edge_mapping` 函数
- [ ] `_unbatched_marching_tetrahedra` 有 `edge_vertices` 参数
- [ ] `marching_tetrahedra` 有 `edge_vertices` 参数
- [ ] `mesh_state` 有 `delaunay_edges` 和 `delaunay_edge_ids` 字段
- [ ] `mesh.py` 中 import 了 `compute_tet_edge_mapping`
- [ ] `marching_tetrahedra` 调用时传递了缓存参数
- [ ] `reset_mesh_state` 清空了缓存字段

---

## 📊 预期结果

### 性能提升
- MT 模块: 60ms → 10ms (**6x**)
- Mesh Loop: 120ms → 66ms (**1.8x**)

### 日志输出
首次计算 Delaunay 时会看到：
```
[INFO] Recomputing Delaunay tetrahedralization for XXXXX points...
[INFO] Computing edge mapping for MT optimization (one-time cost)...
[INFO] Edge mapping computed: XXXXX unique edges, memory usage: ~XX.XX MB
```

### 显存影响
额外占用约 150MB（500k 高斯场景），<1% 总显存

---

## 🔧 测试命令

```bash
# 运行训练，观察性能
python milo/train.py \
  -s data/hj_chunk \
  -m output/test_mt_optimization \
  --mesh_regularization \
  --eval
```

查看日志中的 MT 计时和显存使用情况。

---

## 📝 回滚方法

如需回滚，删除所有标记为 `MT 算法优化` 的代码块，恢复原始实现：

1. `tetmesh.py`: 删除 `compute_tet_edge_mapping` 函数
2. `tetmesh.py`: 移除 `edge_vertices` 和 `tet_edge_ids` 参数
3. `mesh.py`: 删除 `delaunay_edges` 和 `delaunay_edge_ids` 相关代码

---

**优化完成！✅**
