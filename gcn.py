r"""
阶段 C · GCN 节点分类：把"邻居聚合"和"特征变换"合在一层里

运行方式（在 graph-learning 文件夹下）：
    .\.venv\Scripts\python.exe gcn.py
"""

import statistics
import torch
import torch.nn as nn
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv

# 1. 加载 Cora
dataset = Planetoid(root="data", name="Cora")
data = dataset[0]


# 2. 定义模型：两层 GCN（和 mlp.py 几乎一样，只是把 Linear 换成 GCNConv）
class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)      # 第一层：1433 → 16
        self.conv2 = GCNConv(hidden_dim, out_dim)     # 第二层：16 → 7
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)                 # 聚合 1 跳邻居特征 + 线性变换
        h = torch.relu(h)
        h = self.dropout(h)
        h = self.conv2(h, edge_index)                 # 再聚合 1 跳（合计 2 跳）+ 线性变换
        return h                                      # 2708 × 7 的类别分数


# 3. 用同一个种子训练一次，返回验证集/测试集准确率
def train_once(seed):
    torch.manual_seed(seed)
    model = GCN(dataset.num_features, 16, dataset.num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    best_val = 0.0
    best_test = 0.0
    for epoch in range(200):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        # 每一轮都看看验证集表现，用"验证集最好"的那一轮的结果
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            pred = out.argmax(dim=1)
            val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
            test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
        if val_acc > best_val:
            best_val = val_acc
            best_test = test_acc
    return best_val, best_test


# 4. 换 5 个随机种子各训练一次，看平均值和波动
val_list, test_list = [], []
for seed in range(5):
    v, t = train_once(seed)
    val_list.append(v)
    test_list.append(t)
    print(f"seed {seed} | best val acc {v:.3f} | test acc {t:.3f}")

print("GCN 5 次平均: val acc = %.3f ± %.3f | test acc = %.3f ± %.3f" % (
    statistics.mean(val_list), statistics.stdev(val_list),
    statistics.mean(test_list), statistics.stdev(test_list)))
