import h5py
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
import open3d as o3d
# 一个简单的PyTorch Dataset演示
from torch.utils.data import Dataset

import os
import glob
from typing import Optional

class HumanDataset(Dataset):
    def __init__(self, data_path, action_chunking_size=8, max_num_traj_files: Optional[int] = None):
        """
        data_path: 包含所有.pt文件的文件夹路径
        action_chunking_size: 每个样本的动作分段长度
        """
        self.action_chunking_size = action_chunking_size
        self.traj_data_list = []  # 存储所有轨迹数据（每个.pt文件的内容，list of dict）
        self.traj_indexs_map = []  # [file_idx, traj_idx, step_idx, step_end]
        self.total_number = 0

        # 加载所有.pt文件
        pt_files = sorted(glob.glob(os.path.join(data_path, "*.pt")))
        # 可选：限制加载的人类辅助轨迹（以 .pt 文件计）数量
        if max_num_traj_files is not None and max_num_traj_files > 0:
            pt_files = pt_files[:max_num_traj_files]
        if len(pt_files) == 0:
            raise RuntimeError(f"路径{data_path}下没有.pt文件")
        for file_idx, pt_file in enumerate(pt_files):
            # 加载单个pt文件
            data = torch.load(pt_file, weights_only=False)
            # 统一构建动作数组，一次性完成两类过滤的索引计算
            actions_flat = []
            for s in data:
                a = s.get('action')
                if isinstance(a, torch.Tensor):
                    a = a.detach().cpu().numpy()
                a = np.asarray(a).reshape(-1)
                actions_flat.append(a)
            if len(actions_flat) > 0:
                actions_arr = np.stack(actions_flat, axis=0)
                T = len(actions_arr)
                to_delete_indices = set()

                # 规则一：首次抓取前删除两步（i-2, i-1）
                grasp_indices = np.where(actions_arr[:, -1] == 1)[0]
                if grasp_indices.size > 0:
                    i = int(grasp_indices[0])
                    if i - 2 >= 0:
                        to_delete_indices.add(i - 2)
                    if i - 1 >= 0:
                        to_delete_indices.add(i - 1)

                # # 规则二：静止且抓取状态在窗口内稳定的步
                # win = 5
                # last_col = actions_arr[:, -1]
                # move_l1 = np.sum(np.abs(actions_arr[:, :3]), axis=1)
                # for i in range(T):
                #     if move_l1[i] < 1e-4:
                #         j0 = max(0, i - win)
                #         j1 = min(T, i + win + 1)
                #         g = last_col[i]
                #         if np.all(last_col[j0:j1] == g):
                #             to_delete_indices.add(i)

                if to_delete_indices:
                    data = [step for idx_, step in enumerate(data) if idx_ not in to_delete_indices]

            # 存储过滤后的轨迹并建立窗口索引
            self.traj_data_list.append(data)
            data_len = len(data)
            for k in range(data_len):
                if k + self.action_chunking_size < data_len:
                    self.traj_indexs_map.append([file_idx, 0, k, k + self.action_chunking_size])
                    self.total_number += 1
                else:
                    self.traj_indexs_map.append([file_idx, 0, k, data_len])
                    self.total_number += 1

    def __len__(self):
        return self.total_number

    def __getitem__(self, idx):
        file_idx, _, start_idx, end_idx = self.traj_indexs_map[idx]
        traj = self.traj_data_list[file_idx]

        # 1. 获取当前样本对应的数据块（这是一个字典的列表）
        step_chunk = traj[start_idx:end_idx]
        # 2. 若不足 action_chunking_size，使用最后一个 step 进行列表扩展补齐
        while len(step_chunk) < self.action_chunking_size and len(step_chunk) > 0:
            step_chunk.append(step_chunk[-1])

        # 3. 动作堆叠 (T, action_dim)
        actions_list = [step['action'] for step in step_chunk]
        actions = np.stack(actions_list)
        actions[:, -1] = -actions[:, -1]
        actions = np.array(actions, dtype=np.float32) 
        actions[:, :3] *= 0.01

        # 4. 取首个时间步的观测，并确保 state 为一维长度 17 的向量
        first_obs = step_chunk[0]['obs_seq'] if len(step_chunk) > 0 else {}
        state = first_obs.get('state', None)
        if isinstance(state, torch.Tensor):
            state_np = state.detach().cpu().numpy().reshape(-1).astype(np.float32)
        else:
            state_np = np.asarray(state).reshape(-1).astype(np.float32)

        goal_pos = state_np[:3]
        tcp_pose = state_np[3:10]
        qpos_7d = state_np[10:17]

        # 5. 点云同样取第一个时间步，如为空则给空数组占位
        pc = first_obs.get('pointcloud_xyzw', None)
        if isinstance(pc, torch.Tensor):
            pc_np = pc.cpu().numpy()
        else:
            pc_np = np.asarray(pc)
        # 如为 (T, N, C) 取第 0 帧；为 (N, C) 直接返回
        if pc_np.ndim == 3:
            pointcloud_xyzw = pc_np[0]
        else:
            pointcloud_xyzw = pc_np

        # 6. 获取标志位
        flag = step_chunk[0].get('flag', 1) if len(step_chunk) > 0 else 1

        # 以pcd格式保存点云
        # import open3d as o3d
        # import os
        # save_dir = "./saved_pointclouds"
        # os.makedirs(save_dir, exist_ok=True)
        # pcd = o3d.geometry.PointCloud()
        # # 只取前三维作为xyz
        # pcd.points = o3d.utility.Vector3dVector(pointcloud_xyzw[:, :3])
        # pcd_path = os.path.join(save_dir, f"pointcloud_{idx}.pcd")
        # o3d.io.write_point_cloud(pcd_path, pcd)
        return {
            'actions': actions.astype(np.float32),
            'qpos': qpos_7d.astype(np.float32),
            'goal_pos': goal_pos.astype(np.float32),
            'tcp_pose': tcp_pose.astype(np.float32),
            'pointcloud_xyzw': pointcloud_xyzw.astype(np.float32),
            'is_human_assist': flag
        }