r"""
阶段 D · 可视化：MLP 和 GCN 学到的 16 维隐层表示，用 t-SNE 压到 2 维看类别分得开不开

运行方式（在 graph-learning 文件夹下）：
    .\.venv\Scripts\python.exe visualize.py
"""

import matplotlib
matplotlib.use("Agg")        # 不弹窗口，直接存图片
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv

# 1. 加载 Cora
dataset = Planetoid(root="data", name="Cora")
data = dataset[0]
y = data.y.numpy()


# 2. 两个模型：前向都返回"最后一层隐藏表示"（16 维）
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, edge_index=None):
        h = self.dropout(torch.relu(self.lin1(x)))
        self.hidden = h.detach()          # 把这个 16 维隐层表示存下来，供 t-SNE 用
        return self.lin2(h)


class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, edge_index):
        h = self.dropout(torch.relu(self.conv1(x, edge_index)))
        self.hidden = h.detach()
        return self.conv2(h, edge_index)


# 3. 训练与评估（和前面脚本同样的五步）
def train_model(model, seed=0):
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(200):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.edge_index).argmax(dim=1)
        test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
    return model.hidden.numpy(), test_acc


mlp = MLP(dataset.num_features, 16, dataset.num_classes)
gcn = GCN(dataset.num_features, 16, dataset.num_classes)
h_mlp, acc_mlp = train_model(mlp, seed=0)
h_gcn, acc_gcn = train_model(gcn, seed=0)
print(f"MLP test acc = {acc_mlp:.3f} | GCN test acc = {acc_gcn:.3f}")

# 4. t-SNE：把 16 维压成 2 维，按真实类别上色
z_mlp = TSNE(n_components=2, random_state=0, init="pca").fit_transform(h_mlp)
z_gcn = TSNE(n_components=2, random_state=0, init="pca").fit_transform(h_gcn)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(z_mlp[:, 0], z_mlp[:, 1], c=y, s=6, cmap="tab10")
axes[0].set_title(f"MLP hidden (test acc {acc_mlp:.3f})")
axes[1].scatter(z_gcn[:, 0], z_gcn[:, 1], c=y, s=6, cmap="tab10")
axes[1].set_title(f"GCN hidden (test acc {acc_gcn:.3f})")
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.savefig("figures/tsne_mlp_vs_gcn.png", dpi=150)
print("已保存图片: figures/tsne_mlp_vs_gcn.png")
