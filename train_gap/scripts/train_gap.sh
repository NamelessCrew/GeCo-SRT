#!/bin/bash
# Example: Train GeCo-SRT residual MoE encoder (StackCube -> PickCube continual transfer)
# Step 1: first train base policies for each task with train_policy/train.py
# Step 2: then run this script

CUDA_VISIBLE_DEVICES=0 python train_residual_moe_gaper.py \
    --exp_name "stack_to_pick_geco" \
    --main_human_dataset_path "path/to/stack/human_traj_dir" \
    --main_robotic_dataset_path "path/to/StackCube-v1/demo.h5" \
    --base_resume_ckpt "path/to/stack_base_policy/policy_iter_N.pth" \
    --action_dim 4 \
    --mix_in_ratio 0.05 \
    --moe_num_experts 3 \
    --total_iters 3000 \
    --batch_size 128 \
    --use_per True \
    --save_freq 25

# Multi-task example (3 auxiliary tasks):
# CUDA_VISIBLE_DEVICES=0 python train_residual_moe_gaper.py \
#     --exp_name "task1_to_task234" \
#     --main_human_dataset_path "path/to/task1/human" \
#     --main_robotic_dataset_path "path/to/task1/demo.h5" \
#     --base_resume_ckpt "path/to/task1/policy_iter_N.pth" \
#     --aux_human_dataset_paths "path/to/task2/human" "path/to/task3/human" "path/to/task4/human" \
#     --aux_robotic_dataset_paths "path/to/task2/demo.h5" "path/to/task3/demo.h5" "path/to/task4/demo.h5" \
#     --aux_base_resume_ckpts "path/to/task2/policy_iter_N.pth" "path/to/task3/policy_iter_N.pth" "path/to/task4/policy_iter_N.pth" \
#     --aux_task_names "task2" "task3" "task4" \
#     --aux_action_dims 7 4 7 \
#     --action_dim 7 \
#     --mix_in_ratio 0.05
