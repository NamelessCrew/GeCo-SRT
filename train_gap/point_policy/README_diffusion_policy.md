# Diffusion Policy with Action Chunking

基于点云的Diffusion Policy实现，支持Action Chunking功能。

## 🚀 主要特性

- **Diffusion Policy**: 使用扩散模型作为策略网络，提供更稳定的训练和更好的性能
- **Action Chunking**: 每次预测未来多个时间步的动作序列，提高长期规划能力
- **点云处理**: 集成PointNet2进行点云特征提取
- **状态融合**: 支持机器人状态信息与点云信息的融合
- **模块化设计**: 清晰的代码结构，易于修改和扩展

## 📁 文件结构

```
├── config.py                    # 配置文件，管理所有超参数
├── policy_model.py             # 主要模型定义（PolicyModel + Diffusion）
├── diffusion.py                # Diffusion UNet实现
├── dataloader.py               # 数据加载器（支持action chunking）
├── test_train.py               # 训练脚本
├── example_usage.py            # 使用示例
└── README_diffusion_policy.md  # 本文档
```

## 🔧 关键改进

### 1. 从MLP Policy到Diffusion Policy

**之前 (MLP Policy)**:
```python
# 简单的MLP直接预测单个动作
action = mlp(concat(pointcloud_features, state))  # 输出: (B, action_dim)
```

**现在 (Diffusion Policy)**:
```python
# 使用扩散模型预测动作序列
action_sequence = diffusion_policy(pointcloud_features, state)  # 输出: (B, horizon, action_dim)
```

### 2. Action Chunking支持

- **Horizon**: 10个时间步（可配置）
- **输出**: 预测未来10个动作而不是单个动作
- **优势**: 更好的长期规划，减少累积误差

### 3. 模块化配置

所有超参数都在`config.py`中集中管理：
- 模型参数（动作维度、时间步等）
- 训练参数（学习率、批量大小等）
- 数据参数（点云点数、相机设置等）

## 🚀 快速开始

### 1. 训练模型

```bash
python test_train.py
```

训练脚本会：
- 使用action chunking数据加载器
- 训练diffusion policy模型
- 每10个epoch进行验证
- 保存最佳模型到`diffusion_policy_ckpts/`

### 2. 测试模型

训练完成后，脚本会自动运行测试，或者单独运行：

```bash
python test_train.py  # 包含训练、测试和推理演示
```

### 3. 使用示例

```bash
python example_usage.py
```

查看详细的使用示例，包括：
- 单次推理
- 批量推理
- 模型架构信息
- Action chunking概念解释

## 📊 模型架构

```
输入:
├── 点云: (B, 1024, 3)  # xyz坐标
└── 状态: (B, 6)        # 机器人状态

处理流程:
├── PointNet2 → 点云特征 (B, 1024)
├── StateEncoder → 状态特征 (B, 128)  
├── 特征融合 → 全局条件 (B, 1152)
└── Diffusion UNet → 动作序列 (B, 10, 4)

输出:
└── 动作序列: (B, horizon, action_dim)
```

## ⚙️ 配置说明

在`config.py`中可以调整以下参数：

### 模型参数
- `ACTION_DIM = 4`: 动作维度
- `HORIZON = 10`: action chunking序列长度
- `NUM_TRAIN_TIMESTEPS = 100`: diffusion训练步数

### 训练参数
- `BATCH_SIZE = 64`: 批量大小
- `LEARNING_RATE = 1e-4`: 学习率
- `NUM_EPOCHS = 50`: 训练轮数

### 数据参数
- `TARGET_POINTS = 1024`: 点云采样点数
- `NORMALIZE_ACTIONS = True`: 是否归一化动作

## 🔄 Action Chunking工作原理

### 传统方法
```
时间步 t: 观测 → 模型 → 动作_t
时间步 t+1: 观测 → 模型 → 动作_t+1
...
```

### Action Chunking
```
时间步 t: 观测 → 模型 → [动作_t, 动作_t+1, ..., 动作_t+9]
执行动作_t
时间步 t+1: 观测 → 模型 → [动作_t+1, 动作_t+2, ..., 动作_t+10]
执行动作_t+1
...
```

### 优势
1. **长期规划**: 模型考虑未来多个时间步
2. **一致性**: 预测的动作序列更连贯
3. **效率**: 减少推理频率（可选择每N步重新预测）

## 📈 训练监控

训练过程中会输出以下信息：
- 训练损失（每50个batch）
- 验证损失（每10个epoch）
- 学习率变化
- 模型保存状态

```
Epoch [1/50]:
  训练损失: 0.125436
  学习率: 1.00e-04
------------------------------------------------------------
Epoch [10/50]:
  训练损失: 0.089234
  验证损失: 0.092156
  学习率: 1.00e-04
  新的最佳模型已保存！验证损失: 0.092156
```

## 🎯 使用训练好的模型

```python
from policy_model import PolicyModel
from config import config
import torch

# 加载模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checkpoint = torch.load('diffusion_policy_ckpts/best_diffusion_policy.pth')
model = PolicyModel(action_dim=4, horizon=10)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

# 推理
with torch.no_grad():
    pointcloud = torch.randn(1, 1024, 3).to(device)  # 示例点云
    state = torch.randn(1, 6).to(device)  # 示例状态
    
    # 预测动作序列
    action_sequence = model.forward(pointcloud, state)  # (1, 10, 4)
    
    # 执行第一个动作
    next_action = action_sequence[0, 0].cpu().numpy()
```

## 🔍 调试和可视化

### 检查数据加载
```python
from dataloader import create_chunking_dataloader
from config import config

dataloader = create_chunking_dataloader(
    h5_file_path=config.H5_FILE_PATH,
    horizon=config.HORIZON,
    batch_size=4
)

for batch in dataloader:
    print(f"点云形状: {batch['pointcloud'].shape}")
    print(f"动作序列形状: {batch['actions'].shape}")  # (4, 10, 4)
    print(f"状态形状: {batch['state'].shape}")
    break
```

### 检查模型输出
```python
# 计算diffusion loss
loss = model.loss(pointcloud, state, target_actions)
print(f"训练损失: {loss.item()}")

# 生成动作
predicted_actions = model.forward(pointcloud, state)
print(f"预测动作序列: {predicted_actions.shape}")
```

## 📝 注意事项

1. **内存使用**: Action chunking会增加内存使用，适当调整batch size
2. **训练时间**: Diffusion模型训练时间较长，建议使用GPU
3. **数据准备**: 确保h5数据文件包含足够长的轨迹用于action chunking
4. **超参数调优**: 根据具体任务调整horizon、learning rate等参数

## 🤝 扩展建议

1. **历史信息**: 添加历史观测作为条件信息
2. **多模态**: 融合其他传感器数据（RGB图像、力传感器等）
3. **自适应horizon**: 根据任务复杂度动态调整预测长度
4. **在线学习**: 添加在线微调能力

## 📚 相关论文

- [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137)
- [PointNet++: Deep Hierarchical Feature Learning on Point Sets](https://arxiv.org/abs/1706.02413)
- [Action Chunking with Transformers](https://arxiv.org/abs/2304.13705)

---

## 💡 常见问题

**Q: 如何调整action chunking的长度？**
A: 修改`config.py`中的`HORIZON`参数，同时确保数据集中的轨迹长度足够。

**Q: 训练很慢怎么办？**
A: 1) 使用GPU 2) 减少batch size 3) 减少diffusion timesteps 4) 使用预训练的PointNet2

**Q: 如何添加新的传感器输入？**
A: 修改`PolicyModel.encode_global_condition`方法，添加新的编码器并融合特征。

**Q: 推理时只执行第一个动作还是执行整个序列？**
A: 通常执行第一个动作，然后在下一时间步重新预测。也可以执行多个动作后再重新预测。 