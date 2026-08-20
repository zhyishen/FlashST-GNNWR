# FlashST-GNNWR

在 GNNWR（浙大 GIS 实验室）基础上，把 **FlashST**（ICML 2024, *"FlashST: Prompt-Enhanced Spatio-Temporal Transfer Learning"*）的**空间编码模块**缝进 SWNN 位置。

**只缝了一个模块，其他的一切都没动。**

## 缝的是什么

从 FlashST 仓库 `model/PromptNet.py` 中拆出的**空间编码三件套**：

| 缝入组件 | FlashST 原位置 | 作用 |
|---|---|---|
| LaplacianPE1 / LaplacianPE2 | PromptNet.py L59-61, L104-108 | 拉普拉斯位置编码：把图结构编码成节点嵌入 |
| GCN 消息传递层 | PromptNet.py L7-19 | `act(nadj @ fc1(h)) + h`，邻居节点互相传递信息 |
| MLP 编码块 | PromptNet.py L22-35, L76-81 | 带残差连接的 MLP，穿插在两层 GCN 之间 |

**没缝的部分**：FlashST 的 prompt 机制、时间嵌入（time_in_day/day_in_week）、跨城市迁移框架——这些跟 GNNWR 的任务无关。

## 缝到哪儿

GNNWR 原代码中 `SWNN` 的位置（`models.py` L140 构造处、`forward(data)` 调用处）。
`FlashSTSWNN` 的构造函数前六个位置参数和 `forward(x)` 接口与原 `SWNN` **完全一致**，所以是一次 1:1 替换，models.py 其余约 1000 行逻辑一行未改。

## 相对原 SWNN 改变了什么

原 SWNN：把距离矩阵的每一行**各自独立**地过一个 MLP，样本之间互不通信。

FlashSTSWNN：

```
距离矩阵 [B, N_ref]
   │
   ├─(1) Linear 嵌入距离画像 ──────────► [B, embed_dim]
   │
   ├─(2) 从距离画像构建 batch 内 kNN 图（余弦相似度）
   │        └─ 对称归一化邻接矩阵 nadj + 拉普拉斯特征向量 lpls
   │
   ├─(3) LaplacianPE1 → LeakyReLU → LaplacianPE2 ──► [B, node_dim]
   │        └─ 与 (1) 拼接 ──► [B, embed_dim + node_dim]
   │
   ├─(4) gcn1 → MLP×n → gcn2 → MLP×n     ◄── FlashST 的交替结构
   │
   └─(5) Linear 输出头 ──► [B, outsize]   （GNNWR 权重空间，接口不变）
```

核心区别就一句话：**原来每个样本独立算权重，现在空间关系相似的样本会通过图卷积互相影响彼此的权重。**

## 文件改动清单（相对原版 GNNWR）

| 文件 | 改动 |
|---|---|
| `src/gnnwr/networks.py` | **文末追加** `FlashSTGCNLayer`、`FlashSTMLP`、`FlashSTSWNN` 三个类（原有类零修改） |
| `src/gnnwr/models.py` | **仅 2 处**：L14 import 加 `FlashSTSWNN`；L140 `SWNN(...)` → `FlashSTSWNN(...)` |
| 其他所有文件 | **零改动**（datasets.py / utils.py / __init__.py / demo / tests / data 均为原版拷贝） |

用 `git diff` 的概念说，全部改动 = networks.py 追加约 250 行 + models.py 改 2 行。

## 新增超参数

`FlashSTSWNN` 在兼容 SWNN 原签名的基础上新增（都有默认值，不传也能跑）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `embed_dim` | 32 | 距离画像嵌入维度 |
| `node_dim` | 16 | 拉普拉斯位置编码维度 |
| `k_neighbors` | 8 | batch 内 kNN 图的 k |
| `num_layers` | 2 | GCN 之间/之后的 MLP 块数 |

注意：`dense_layer` 参数保留只为签名兼容，**不生效**（网络结构由上面四个参数控制）。

## 使用方式

跟原版 GNNWR 完全一样，只是 import 路径指向本仓库：

```python
import sys
sys.path.insert(0, 'src')          # 指向本仓库的 src

import pandas as pd
from gnnwr.datasets import init_dataset_split
from gnnwr import GNNWR            # 内部已经用 FlashSTSWNN 替换了 SWNN

data = pd.read_csv('data/simulated_data.csv')

train_data = data.sample(frac=0.6, random_state=1)
rest = data.drop(train_data.index)
valid_data = rest.sample(frac=0.5, random_state=1)
test_data = rest.drop(valid_data.index)

train_set, valid_set, test_set = init_dataset_split(
    train_data, valid_data, test_data,
    x_column=['x1', 'x2'], y_column=['y'],
    spatial_column=['u', 'v'], id_column=['id'], batch_size=64)

model = GNNWR(train_set, valid_set, test_set,
              dense_layers=[], start_lr=0.1,
              model_name='FlashST_GNNWR', use_gpu=False)

model.run(max_epoch=100, early_stop=20)
print(model.result_data)      # 每个样本的局部回归系数
```

想要**消融对照**（论文里必备）：把 `models.py` L140 的 `FlashSTSWNN` 改回 `SWNN` 就是无图结构的 baseline，其他不用动。

## 已验证

- 模块单测：batch=1/3/32/64 形状正确、28/28 参数梯度回传、无 NaN
- 端到端：用 `data/simulated_data.csv` 跑通完整 训练→验证→保存→加载→出系数 流程

## 已知注意事项

1. **图是按 batch 内建的**：每个 batch 根据样本距离画像的余弦相似度现建 kNN 图。batch_size 太小（<k+1）时退化为无图路径。GNNWR 默认 batch=32 够用，跑 372 湖泊建议 64 以上。
2. **特征分解开销**：每个 forward 对 [B,B] 拉普拉斯矩阵做 `eigh`，B=64 时可忽略；若以后上万样本需改成预计算固定图。
3. **梯度不穿过图结构**：图和位置编码在 `no_grad` 下计算（与 FlashST 把 lpls 预计算在模型外的做法一致），梯度只走 GCN/MLP/PE 的权重。
4. GTNNWR（时空版）**没有**替换，仍是原版 STPNN+SWNN 结构。要给 GTNNWR 也缝的话，改 `models.py` L1016/L1021 两处 `SWNN` 即可，方法相同。
