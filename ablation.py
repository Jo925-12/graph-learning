r"""
阶段 D · 消融实验：GCN 的提升到底来自哪里？
  实验 1：边的三种状态 —— 原始边 / 打乱边 / 只剩自环（≈ 退化回"只看自己"）
  实验 2：层数 1~4 —— 越深越好吗？（过平滑）

运行方式（在 graph-learning 文件夹下）：
    .\.venv\Scripts\python.exe ablation.py
"""

import statistics
import torch
import torch.nn as nn
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv

# 1. 加载 Cora
dataset = Planetoid(root="data", name="Cora")
data = dataset[0]
n = data.num_nodes


# 2. 可指定层数的 GCN
class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.convs = nn.ModuleList(GCNConv(dims[i], dims[i + 1]) for i in range(num_layers))
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:        # 最后一层之后不再接 ReLU / Dropout
                x = torch.relu(x)
                x = self.dropout(x)
        return x


# 3. 训练一次，返回"验证集最好那轮"的测试准确率
def train_once(seed, edge_index, num_layers):
    torch.manual_seed(seed)
    model = GCN(data.num_features, 16, dataset.num_classes, num_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    best_val, best_test = 0.0, 0.0
    for epoch in range(200):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(data.x, edge_index).argmax(dim=1)
            val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
            test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
        if val_acc > best_val:
            best_val, best_test = val_acc, test_acc
    return best_test


def run_multi(edge_index, num_layers, seeds=range(5)):
    """同一设置下换 5 个随机种子，返回 test acc 的均值和标准差"""
    tests = [train_once(s, edge_index, num_layers) for s in seeds]
    return statistics.mean(tests), statistics.stdev(tests)


# ---------- 实验 1：边的作用 ----------
torch.manual_seed(0)
perm = torch.randperm(n)
shuffled_edges = perm[data.edge_index]                                  # 把边两端的节点编号整体打乱
self_edges = torch.stack([torch.arange(n), torch.arange(n)])            # 每个节点只连自己

print("实验 1：边的作用（2 层 GCN，5 个种子）")
for name, ei in [("原始边", data.edge_index), ("打乱边", shuffled_edges), ("只有自环", self_edges)]:
    mean, std = run_multi(ei, 2)
    print(f"  {name:6s} test acc = {mean:.3f} ± {std:.3f}")

# ---------- 实验 2：层数 ----------
print("实验 2：层数的影响（原始边，5 个种子）")
for L in [1, 2, 3, 4]:
    mean, std = run_multi(data.edge_index, L)
    print(f"  {L} 层  test acc = {mean:.3f} ± {std:.3f}")
