r"""
阶段 B · 标签传播基线：只利用引用结构，不使用节点特征、不训练任何参数

运行方式（在 graph-learning 文件夹下）：
    .\.venv\Scripts\python.exe label_prop.py
"""

import numpy as np
import scipy.sparse as sp  # 导入稀疏矩阵模块
from torch_geometric.datasets import Planetoid

# 1. 加载 Cora
dataset = Planetoid(root="data", name="Cora")
data = dataset[0]

n = data.num_nodes  # 节点数
y = data.y.numpy()  # 节点标签
print("节点数:", n)
print("节点标签:", y)
train_mask = data.train_mask.numpy()  # 训练集节点掩码
print("训练集节点掩码:", train_mask)
test_mask = data.test_mask.numpy()  # 测试集节点掩码
print("测试集节点掩码:", test_mask)
num_classes = dataset.num_classes  # 类别数
print("类别数:", num_classes)

# 2. 从 edge_index 构造归一化邻接矩阵 A_hat = D^(-1/2) (A + I) D^(-1/2)
row = data.edge_index[0].numpy()
col = data.edge_index[1].numpy()
print(row)
print(col)
print("边数:", len(row))
adj = sp.coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n))  # 邻接矩阵 A（稀疏存储）
#print(adj)
adj = adj + sp.eye(n)                                                # A + I：给每个节点加上自环
#print(adj)
deg = np.asarray(adj.sum(axis=1)).flatten()                          # 每个节点的度（含自环）
print(deg)
d_inv_sqrt = np.power(deg, -0.5)  # 归一化因子 D^(-1/2)
print(d_inv_sqrt)
D = sp.diags(d_inv_sqrt)  # 归一化矩阵 D^(-1/2)
print(D)
A_hat = D @ adj @ D                                                  # 对称归一化

# 3. 初始化标签矩阵 Y：训练节点放 one-hot，其他节点全 0（未知）
Y = np.zeros((n, num_classes))
Y[train_mask, y[train_mask]] = 1.0  # 训练节点放 one-hot，其他节点全 0（未知）


# 4. 传播 50 轮：每轮把邻居的标签分数加权求和，再把训练节点钉回原值
for _ in range(50):
    Y = A_hat @ Y
    Y[train_mask] = 0
    Y[train_mask, y[train_mask]] = 1.0

# 5. 每个节点取分数最高的类别作为预测，在测试集上评估
pred = Y.argmax(axis=1)
lp_acc = (pred[test_mask] == y[test_mask]).mean()

# 6. 多数类基线：永远猜训练集里最多的类别（训练集 7 类各 20 个，会猜第 0 类）
majority = np.bincount(y[train_mask]).argmax()
maj_acc = (y[test_mask] == majority).mean()

print("多数类基线 test acc:", round(float(maj_acc), 3))
print("标签传播   test acc:", round(float(lp_acc), 3))
