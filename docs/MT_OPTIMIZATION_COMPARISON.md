# MT 算法优化 - 修改对照表

本文档提供修改前后的代码对比，方便检查修改是否正确。

---

## 文件 1: `/milo/utils/tetmesh.py`

### 修改 1: 导出列表
```python
# ❌ 修改前:
__all__ = ['marching_tetrahedra']

# ✅ 修改后:
__all__ = ['marching_tetrahedra', 'compute_tet_edge_mapping']
```

---

### 修改 2: 新增函数（在 `__all__` 和 `triangle_table` 之间插入）
```python
# ✅ 修改后（新增完整函数）:
def compute_tet_edge_mapping(tets):
    """
    计算四面体的边映射关系（一次性计算，可缓存复用）
    
    优化原理：
    - Marching Tetrahedra 每次需要找到四面体的所有边并去重（torch.unique 很慢）
    - 当 Delaunay 拓扑固定时，边的拓扑关系是不变的
    - 预计算边映射关系后，后续迭代可直接索引，跳过昂贵的 torch.unique 操作
    
    Args:
        tets (torch.Tensor): 四面体顶点索引，形状 (N_tets, 4)
    
    Returns:
        edge_vertices (torch.Tensor): 全局唯一边列表，形状 (N_edges, 2)
        tet_edge_ids (torch.Tensor): 每个四面体的6条边对应的全局边ID，形状 (N_tets, 6)
    """
    device = tets.device
    N_tets = tets.shape[0]
    
    base_tet_edges = torch.tensor([0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3], dtype=torch.long, device=device)
    all_edges = tets[:, base_tet_edges].reshape(-1, 2)
    order = (all_edges[:, 0] > all_edges[:, 1]).bool()
    all_edges[order] = all_edges[order][:, [1, 0]]
    edge_vertices, tet_edge_ids = torch.unique(all_edges, dim=0, return_inverse=True)
    tet_edge_ids = tet_edge_ids.reshape(N_tets, 6)
    
    return edge_vertices.long(), tet_edge_ids
```

---

### 修改 3: 函数签名
```python
# ❌ 修改前:
def _unbatched_marching_tetrahedra(vertices, tets, sdf, scales):

# ✅ 修改后:
def _unbatched_marching_tetrahedra(vertices, tets, sdf, scales, edge_vertices=None, tet_edge_ids=None):
```

---

### 修改 4: 核心优化逻辑
```python
# ❌ 修改前:
valid_tets = (occ_sum > 0) & (occ_sum < 4)

# find all vertices
all_edges = tets[valid_tets][:, base_tet_edges.to(device)].reshape(-1, 2)

order = (all_edges[:, 0] > all_edges[:, 1]).bool()
all_edges[order] = all_edges[order][:, [1, 0]]

unique_edges, idx_map = torch.unique(all_edges, dim=0, return_inverse=True)

unique_edges = unique_edges.long()
mask_edges = occ_n[unique_edges.reshape(-1)].reshape(-1, 2).sum(-1) == 1
```

```python
# ✅ 修改后:
valid_tets = (occ_sum > 0) & (occ_sum < 4)

# MT 优化：使用缓存的边映射关系，跳过昂贵的 torch.unique 操作
if edge_vertices is None or tet_edge_ids is None:
    # 第一次调用或未提供缓存：使用原始方法
    all_edges = tets[valid_tets][:, base_tet_edges.to(device)].reshape(-1, 2)
    order = (all_edges[:, 0] > all_edges[:, 1]).bool()
    all_edges[order] = all_edges[order][:, [1, 0]]
    unique_edges, idx_map = torch.unique(all_edges, dim=0, return_inverse=True)
    unique_edges = unique_edges.long()
else:
    # 后续调用：直接使用缓存的边映射（核心优化！）
    unique_edges = edge_vertices.to(device)
    idx_map = tet_edge_ids.to(device)[valid_tets].reshape(-1)

mask_edges = occ_n[unique_edges.reshape(-1)].reshape(-1, 2).sum(-1) == 1
```

---

### 修改 5: marching_tetrahedra 函数签名
```python
# ❌ 修改前:
def marching_tetrahedra(vertices, tets, sdf, scales):

# ✅ 修改后:
def marching_tetrahedra(vertices, tets, sdf, scales, edge_vertices=None, tet_edge_ids=None):
```

---

### 修改 6: marching_tetrahedra 函数体
```python
# ❌ 修改前:
list_of_outputs = [_unbatched_marching_tetrahedra(vertices[b], tets, sdf[b], scales[b]) for b in range(vertices.shape[0])]
return list(zip(*list_of_outputs))

# ✅ 修改后:
list_of_outputs = [
    _unbatched_marching_tetrahedra(
        vertices[b], tets, sdf[b], scales[b],
        edge_vertices, tet_edge_ids  # 传递缓存参数
    ) 
    for b in range(vertices.shape[0])
]
return list(zip(*list_of_outputs))
```

---

## 文件 2: `/milo/regularization/regularizer/mesh.py`

### 修改 1: mesh_state 初始化
```python
# ❌ 修改前:
mesh_state = {
    "delaunay_tets": None,
    "voronoi_occupancy_labels": None,
    "delaunay_xyz_idx": None,
    "surface_delaunay_xyz_idx": None,
    "reset_delaunay_samples": True,
    "reset_sdf_values": True,
}

# ✅ 修改后:
mesh_state = {
    "delaunay_tets": None,
    "delaunay_edges": None,         # MT 优化：缓存全局唯一边列表
    "delaunay_edge_ids": None,      # MT 优化：缓存四面体边映射
    "voronoi_occupancy_labels": None,
    "delaunay_xyz_idx": None,
    "surface_delaunay_xyz_idx": None,
    "reset_delaunay_samples": True,
    "reset_sdf_values": True,
}
```

---

### 修改 2: 读取 state
```python
# ❌ 修改前:
delaunay_tets = mesh_state["delaunay_tets"]
reset_delaunay_samples = mesh_state["reset_delaunay_samples"]

# ✅ 修改后:
delaunay_tets = mesh_state["delaunay_tets"]

# MT 优化：从 mesh_state 读取边映射缓存
delaunay_edges = mesh_state.get("delaunay_edges", None)
delaunay_edge_ids = mesh_state.get("delaunay_edge_ids", None)

reset_delaunay_samples = mesh_state["reset_delaunay_samples"]
```

---

### 修改 3: 计算边映射
```python
# ❌ 修改前:
if delaunay_tets is None:
    print(f"[INFO] Recomputing Delaunay tetrahedralization for {voronoi_points.shape[0]} points...")
    with torch.no_grad():
        delaunay_tets = cpp.triangulate(voronoi_points.detach()).cuda().long()
    torch.cuda.empty_cache()

# ✅ 修改后:
if delaunay_tets is None:
    print(f"[INFO] Recomputing Delaunay tetrahedralization for {voronoi_points.shape[0]} points...")
    with torch.no_grad():
        delaunay_tets = cpp.triangulate(voronoi_points.detach()).cuda().long()
        
        # MT 优化：计算并缓存边映射关系
        from utils.tetmesh import compute_tet_edge_mapping
        print(f"[INFO] Computing edge mapping for MT optimization (one-time cost)...")
        delaunay_edges, delaunay_edge_ids = compute_tet_edge_mapping(delaunay_tets)
        print(f"[INFO] Edge mapping computed: {delaunay_edges.shape[0]} unique edges, "
              f"memory usage: ~{(delaunay_edges.numel() + delaunay_edge_ids.numel()) * 4 / 1024**2:.2f} MB")
        
    torch.cuda.empty_cache()
```

---

### 修改 4: 调用 marching_tetrahedra
```python
# ❌ 修改前:
verts_list, scale_list, faces_list, _ = marching_tetrahedra(
    vertices=voronoi_points[None],
    tets=delaunay_tets,
    sdf=current_voronoi_sdf.reshape(1, -1),
    scales=voronoi_scale[None]
)

# ✅ 修改后:
verts_list, scale_list, faces_list, _ = marching_tetrahedra(
    vertices=voronoi_points[None],
    tets=delaunay_tets,
    sdf=current_voronoi_sdf.reshape(1, -1),
    scales=voronoi_scale[None],
    edge_vertices=delaunay_edges,      # MT 优化：传递缓存的边列表
    tet_edge_ids=delaunay_edge_ids,   # MT 优化：传递缓存的边映射
)
```

---

### 修改 5: 保存 state
```python
# ❌ 修改前:
mesh_state["delaunay_tets"] = delaunay_tets
mesh_state["reset_delaunay_samples"] = reset_delaunay_samples

# ✅ 修改后:
mesh_state["delaunay_tets"] = delaunay_tets

# MT 优化：保存边映射缓存到 mesh_state
mesh_state["delaunay_edges"] = delaunay_edges
mesh_state["delaunay_edge_ids"] = delaunay_edge_ids

mesh_state["reset_delaunay_samples"] = reset_delaunay_samples
```

---

### 修改 6: 重置函数
```python
# ❌ 修改前:
def reset_mesh_state_at_next_iteration(mesh_state):
    mesh_state["reset_delaunay_samples"] = True
    mesh_state["reset_sdf_values"] = True
    mesh_state["delaunay_tets"] = None
    return mesh_state

# ✅ 修改后:
def reset_mesh_state_at_next_iteration(mesh_state):
    mesh_state["reset_delaunay_samples"] = True
    mesh_state["reset_sdf_values"] = True
    mesh_state["delaunay_tets"] = None
    
    # MT 优化：清空边映射缓存
    mesh_state["delaunay_edges"] = None
    mesh_state["delaunay_edge_ids"] = None
    
    return mesh_state
```

---

## 验证检查点

### ✅ tetmesh.py
- [ ] `__all__` 包含 `'compute_tet_edge_mapping'`
- [ ] 有完整的 `compute_tet_edge_mapping()` 函数定义
- [ ] `_unbatched_marching_tetrahedra` 有 `edge_vertices` 和 `tet_edge_ids` 参数
- [ ] 边提取逻辑有 `if edge_vertices is None` 判断
- [ ] `marching_tetrahedra` 有新参数并传递给内部函数

### ✅ mesh.py
- [ ] `mesh_state` 初始化包含 `delaunay_edges` 和 `delaunay_edge_ids`
- [ ] 读取 state 时使用 `mesh_state.get("delaunay_edges", None)`
- [ ] Delaunay 计算后调用 `compute_tet_edge_mapping()`
- [ ] `marching_tetrahedra()` 调用传递了 `edge_vertices` 和 `tet_edge_ids`
- [ ] state 更新保存了边映射
- [ ] `reset_mesh_state_at_next_iteration` 清空了边映射

---

## 代码完整性测试

运行以下命令检查语法错误：
```bash
cd /home/liu/code/MILo
python -m py_compile milo/utils/tetmesh.py
python -m py_compile milo/regularization/regularizer/mesh.py
```

如果没有输出，说明语法正确 ✅

---

## 功能测试

```bash
# 最小化测试：只运行 1000 次迭代
python milo/train.py \
  -s data/hj_chunk \
  -m output/test_mt \
  --mesh_regularization \
  --iterations 1000 \
  --eval
```

观察日志输出：
1. 应该看到 "Computing edge mapping" 消息（首次）
2. 后续迭代不应该重复出现该消息
3. 训练应该正常进行，无错误

---

## 性能对比测试

### 方法 1: 手动计时
在 `mesh.py` 中添加：
```python
import time
start = time.time()
verts_list, scale_list, faces_list, _ = marching_tetrahedra(...)
print(f"[MT TIME] {(time.time() - start) * 1000:.2f}ms")
```

### 方法 2: 使用 profiler
```python
import torch.profiler
with torch.profiler.profile() as prof:
    verts_list, scale_list, faces_list, _ = marching_tetrahedra(...)
print(prof.key_averages().table(sort_by="cpu_time_total"))
```

---

**检查完成后即可开始训练！🚀**
