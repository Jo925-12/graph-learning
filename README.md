# graph-learning：Cora 引文网络节点分类入门实验

基于 PyTorch / PyTorch Geometric，在 Cora 引文网络上从零复现并对比四种方法：**多数类 → 标签传播 → MLP → 两层 GCN**，再做消融实验与表示可视化。

## 环境与安装

- Python 3.12
- 依赖见 `requirements.txt`（torch 为 CPU 版）

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

> 数据说明：`Planetoid(root="data", name="Cora")` 首次运行会自动下载 Cora。
> 若无法访问 GitHub，可手动把 8 个原始文件放进 `data/Cora/raw/`：
> `ind.cora.x / tx / allx / y / ty / ally / graph / test.index`（可从 jsDelivr 的 `kimiyoung/planetoid` 镜像获取）。

## 文件说明

| 文件 | 阶段 | 内容 |
|---|---|---|
| `data_check.py` | A | 加载 Cora，检查 `x / edge_index / y / mask` 的形状与划分 |
| `label_prop.py` | B | 多数类基线 + 标签传播（只用边，无参数） |
| `mlp.py` | B | MLP 基线（只用特征 x，PyTorch 训练循环） |
| `gcn.py` | C | 两层 GCN，5 个随机种子，报告均值 ± 标准差 |
| `ablation.py` | D | 消融：边的三种状态、层数 1–4 的影响 |
| `visualize.py` | D | MLP vs GCN 隐层表示的 t-SNE 对比图 |
| `figures/` | — | 生成的图片 |
| `report.md` | — | 实验报告 |

## 运行

在 `graph-learning` 目录下依次执行：

```powershell
.\.venv\Scripts\python.exe data_check.py
.\.venv\Scripts\python.exe label_prop.py
.\.venv\Scripts\python.exe mlp.py
.\.venv\Scripts\python.exe gcn.py
.\.venv\Scripts\python.exe ablation.py
.\.venv\Scripts\python.exe visualize.py
```

## 主要结果（Cora，test accuracy）

| 方法 | 用到的信息 | test acc |
|---|---|---|
| 多数类 | 无 | 0.130 |
| MLP | 只用特征 x | 0.538 |
| 标签传播 | 只用边 | 0.731 |
| **GCN（5 种子）** | 特征 + 边 | **0.801 ± 0.007** |

**消融实验（5 种子）**

- 边的作用：原始边 0.801 → 打乱边 0.270 → 只有自环 0.532（≈ MLP）
- 层数：1 层 0.746、**2 层 0.801**、3 层 0.794、4 层 0.779

![t-SNE: MLP vs GCN](figures/tsne_mlp_vs_gcn.png)

详细方法、结果与分析见 [report.md](report.md)。
