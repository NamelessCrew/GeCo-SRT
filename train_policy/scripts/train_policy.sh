#!/bin/bash
# Example: Train base policy for StackCube task
# Adjust dataset_path, action_dim, and exp_name for your task.

CUDA_VISIBLE_DEVICES=0 python train.py \
    --exp_name "stack_cube_base" \
    --dataset_path "path/to/StackCube-v1/demo.h5" \
    --action_dim 4 \
    --action_chunking_size 8 \
    --total_iters 3000 \
    --batch_size 128 \
    --save_freq 2

# Example for 7-DoF tasks (pd_ee_delta_pose):
# CUDA_VISIBLE_DEVICES=0 python train.py \
#     --exp_name "pick_cube_base" \
#     --dataset_path "path/to/PickCube-v1/demo.h5" \
#     --action_dim 7 \
#     --total_iters 3000
