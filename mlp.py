r"""
阶段 B · MLP 基线：只用节点特征 x 做分类，完全不看引用边

运行方式（在 graph-learning 文件夹下）：
    .\.venv\Scripts\python.exe mlp.py
"""

import torch
import torch.nn as nn  # 导入神经网络模块
from torch_geometric.datasets import Planetoid

torch.manual_seed(0)   # 固定随机种子，保证结果可复现

# 1. 加载 Cora
dataset = Planetoid(root="data", name="Cora")
data = dataset[0]
x, y = data.x, data.y
train_mask, val_mask, test_mask = data.train_mask, data.val_mask, data.test_mask


# 2. 定义模型：两层全连接网络（输入 1433 维 → 隐藏 16 维 → 输出 7 类）
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):    # 初始化模型
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        h = self.lin1(x)
        h = torch.relu(h)
        h = self.dropout(h)
        return self.lin2(h)


model = MLP(in_dim=data.num_features, hidden_dim=16, out_dim=dataset.num_classes)

# 3. 损失函数与优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

# 4. 训练循环
for epoch in range(200):
    model.train()
    optimizer.zero_grad()                               # ① 清空上一步的梯度
    out = model(x)                                      # ② 前向：所有节点都算一遍输出
    loss = criterion(out[train_mask], y[train_mask])    # ③ 只在训练节点上算 loss
    loss.backward()                                     # ④ 反向传播：算每个参数的梯度
    optimizer.step()                                    # ⑤ 更新参数

    if epoch % 20 == 0 or epoch == 199:
        model.eval()                                    # 评估模式：关闭 dropout
        with torch.no_grad():                           # 评估时不需要计算梯度
            out = model(x)
            pred = out.argmax(dim=1)
            val_acc = (pred[val_mask] == y[val_mask]).float().mean().item()
            test_acc = (pred[test_mask] == y[test_mask]).float().mean().item()
        print(f"epoch {epoch:3d} | loss {loss.item():.3f} | val acc {val_acc:.3f} | test acc {test_acc:.3f}")
