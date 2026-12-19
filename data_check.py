r"""
阶段 A · 数据检查：加载 Cora 引文网络，看清每个张量的形状

运行方式（在 graph-learning 文件夹下打开 PowerShell）：
    .\.venv\Scripts\python.exe data_check.py
"""
# 加载 Cora 引文网络
from torch_geometric.datasets import Planetoid
import torch  # 导入 torch 库，用于统计节点标签的类别数

# 第一次运行会自动下载 Cora 到 ./data 目录
dataset = Planetoid(root="data", name="Cora")
# 取第一个图
data = dataset[0]

print("数据集:", dataset)
print("图的数量:", len(dataset))  
print("节点特征 x 的形状:", data.x.shape)                  # [节点数, 特征维数]  节点特征是节点的论文特征，每个特征维数为 1433
print("边索引 edge_index 的形状:", data.edge_index.shape)  # [2, 边数(有向存了两遍)]
print("节点标签 y 的形状:", data.y.shape)
print("类别数:", dataset.num_classes)
print("训练/验证/测试节点数:", int(data.train_mask.sum()), int(data.val_mask.sum()), int(data.test_mask.sum()))
print("前 5 条边:", data.edge_index[:, :5].tolist())
# 节点0是第一个节点，也是训练集的第一个节点，它的特征指的是节点0的论文特征，也就是 data.x[0] 这个向量
# 它的特征维数为 1433，每个特征值都是节点0的论文特征的某个维度的值
print("节点 0 的特征里有多少个非零:", int((data.x[0] > 0).sum()))  #这篇论文一共命中了几个关键词
print("节点 0 的标签:", int(data.y[0]))  #这篇论文属于哪个研究类别
print("节点 0 是否在训练集:", bool(data.train_mask[0]))

print("数据类型:", data.x.dtype, data.edge_index.dtype, data.y.dtype)
print("训练集占比:", round(int(data.train_mask.sum()) / data.num_nodes, 3))
print("训练集与测试集重叠节点数:", int((data.train_mask & data.test_mask).sum()))
print("训练集每类节点数:", torch.bincount(data.y[data.train_mask]))
