#!/usr/bin/env python3
"""
Diffusion Policy使用示例
展示如何加载和使用训练好的diffusion policy模型进行推理
"""

import torch
import numpy as np
import os
from policy_model import PolicyModel
from config import config

def load_trained_model(model_path=None):
    """加载训练好的模型"""
    if model_path is None:
        model_path = os.path.join(config.SAVE_DIR, config.BEST_MODEL_NAME)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not os.path.exists(model_path):
        print(f"错误：模型文件 {model_path} 不存在！")
        print("请先运行训练脚本 test_train.py 来训练模型")
        return None
    
    # 加载检查点
    checkpoint = torch.load(model_path, map_location=device)
    horizon = checkpoint.get('horizon', config.HORIZON)
    action_dim = checkpoint.get('action_dim', config.ACTION_DIM)
    
    # 创建模型
    model = PolicyModel(action_dim=action_dim, horizon=horizon)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ 模型加载成功!")
    print(f"  - 设备: {device}")
    print(f"  - Action dimension: {action_dim}")
    print(f"  - Action horizon: {horizon}")
    print(f"  - 训练epoch: {checkpoint['epoch']+1}")
    print(f"  - 验证损失: {checkpoint['val_loss']:.6f}")
    
    return model, device, horizon, action_dim

def generate_sample_input(device, num_points=1024, state_dim=6):
    """生成示例输入数据"""
    batch_size = 1
    
    # 生成示例点云 (B, N, 3)
    # 这里可以替换为真实的点云数据
    pointcloud = torch.randn(batch_size, num_points, 3).to(device)
    
    # 生成示例状态 (B, state_dim)
    # 这里可以替换为真实的机器人状态
    state = torch.randn(batch_size, state_dim).to(device)
    
    return pointcloud, state

def single_inference_example():
    """单次推理示例"""
    print("=" * 50)
    print("单次推理示例")
    print("=" * 50)
    
    # 加载模型
    result = load_trained_model()
    if result is None:
        return
    
    model, device, horizon, action_dim = result
    
    # 生成示例输入
    pointcloud, state = generate_sample_input(device)
    
    print(f"\n输入数据:")
    print(f"  - 点云形状: {pointcloud.shape}")
    print(f"  - 状态形状: {state.shape}")
    
    # 进行推理
    with torch.no_grad():
        start_time = torch.cuda.Event(enable_timing=True)
        end_time = torch.cuda.Event(enable_timing=True)
        
        start_time.record()
        predicted_actions = model.forward(pointcloud, state)
        end_time.record()
        
        torch.cuda.synchronize()
        inference_time = start_time.elapsed_time(end_time)
    
    print(f"\n推理结果:")
    print(f"  - 预测动作形状: {predicted_actions.shape}")
    print(f"  - 推理时间: {inference_time:.2f} ms")
    
    # 显示预测的动作序列
    actions_np = predicted_actions[0].cpu().numpy()
    print(f"\n预测的动作序列:")
    for t in range(min(horizon, 5)):  # 只显示前5个时间步
        print(f"  t={t}: {actions_np[t]}")
    if horizon > 5:
        print(f"  ... (还有 {horizon-5} 个时间步)")

def batch_inference_example():
    """批量推理示例"""
    print("\n" + "=" * 50)
    print("批量推理示例")
    print("=" * 50)
    
    # 加载模型
    result = load_trained_model()
    if result is None:
        return
    
    model, device, horizon, action_dim = result
    
    # 生成批量输入
    batch_size = 8
    num_points = config.TARGET_POINTS
    state_dim = config.STATE_DIM
    
    pointcloud_batch = torch.randn(batch_size, num_points, 3).to(device)
    state_batch = torch.randn(batch_size, state_dim).to(device)
    
    print(f"批量输入数据:")
    print(f"  - 批量大小: {batch_size}")
    print(f"  - 点云形状: {pointcloud_batch.shape}")
    print(f"  - 状态形状: {state_batch.shape}")
    
    # 批量推理
    with torch.no_grad():
        start_time = torch.cuda.Event(enable_timing=True)
        end_time = torch.cuda.Event(enable_timing=True)
        
        start_time.record()
        predicted_actions_batch = model.forward(pointcloud_batch, state_batch)
        end_time.record()
        
        torch.cuda.synchronize()
        inference_time = start_time.elapsed_time(end_time)
    
    print(f"\n批量推理结果:")
    print(f"  - 预测动作形状: {predicted_actions_batch.shape}")
    print(f"  - 总推理时间: {inference_time:.2f} ms")
    print(f"  - 平均每个样本: {inference_time/batch_size:.2f} ms")
    
    # 显示第一个样本的结果
    print(f"\n第一个样本的动作序列:")
    actions_np = predicted_actions_batch[0].cpu().numpy()
    for t in range(min(horizon, 3)):  # 只显示前3个时间步
        print(f"  t={t}: {actions_np[t]}")

def action_chunking_explanation():
    """解释action chunking的概念"""
    print("\n" + "=" * 50)
    print("Action Chunking 概念解释")
    print("=" * 50)
    
    print(f"""
Action Chunking是一种策略学习技术，核心思想是：

1. 【传统方法】: 每次只预测一个动作
   输入: 当前观测 → 输出: 下一个动作
   
2. 【Action Chunking】: 每次预测一个动作序列
   输入: 当前观测 → 输出: 未来{config.HORIZON}个动作

优势:
- 更好的长期规划能力
- 减少累积误差
- 提高动作的连贯性
- 适合复杂的操作任务

在我们的Diffusion Policy中:
- Horizon = {config.HORIZON} (预测未来{config.HORIZON}个时间步)
- Action dimension = {config.ACTION_DIM} (每个动作有{config.ACTION_DIM}个维度)
- 输出形状: (batch_size, {config.HORIZON}, {config.ACTION_DIM})

使用方式:
1. 获取动作序列后，通常执行第一个动作
2. 在下一个时间步，重新预测新的动作序列
3. 可以选择执行多个动作后再重新预测
    """)

def model_architecture_info():
    """显示模型架构信息"""
    print("\n" + "=" * 50)
    print("模型架构信息")
    print("=" * 50)
    
    result = load_trained_model()
    if result is None:
        return
    
    model, device, horizon, action_dim = result
    
    # 计算模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"模型架构:")
    print(f"  - 总参数数量: {total_params:,}")
    print(f"  - 可训练参数: {trainable_params:,}")
    print(f"  - 模型大小: {total_params * 4 / (1024**2):.2f} MB (FP32)")
    
    print(f"\n组件说明:")
    print(f"  - PointNet2 Backbone: 点云特征提取")
    print(f"  - State Encoder: 状态信息编码")
    print(f"  - Diffusion UNet: 扩散策略网络")
    print(f"  - 输入: 点云({config.TARGET_POINTS}点) + 状态({config.STATE_DIM}维)")
    print(f"  - 输出: 动作序列({horizon}步 × {action_dim}维)")

def main():
    print("Diffusion Policy 使用示例")
    print("该脚本演示如何使用训练好的diffusion policy模型")
    
    # 检查是否有训练好的模型
    model_path = os.path.join(config.SAVE_DIR, config.BEST_MODEL_NAME)
    if not os.path.exists(model_path):
        print(f"\n❌ 未找到训练好的模型: {model_path}")
        print("请先运行以下命令训练模型:")
        print("python test_train.py")
        return
    
    try:
        # 运行示例
        action_chunking_explanation()
        single_inference_example()
        batch_inference_example()
        model_architecture_info()
        
        print("\n" + "=" * 50)
        print("✓ 所有示例运行完成!")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ 运行过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 