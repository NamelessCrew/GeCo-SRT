import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Dict, List, Optional


class PointCloudPreprocessor:
    """点云预处理器，负责过滤和采样"""
    
    def __init__(self, target_points: int = 1024, distance_threshold: float = 1.0, min_z: float = 0.005, normalize: bool = True):
        self.target_points = target_points
        self.distance_threshold = distance_threshold
        self.min_z = min_z
        self.normalize = normalize
    
    def pc_normalize(self, pc: np.ndarray) -> np.ndarray:
        """点云归一化：去中心化并缩放到单位球"""
        if len(pc) == 0:
            return pc
        
        centroid = np.mean(pc, axis=0)
        pc = pc - centroid
        m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
        if m > 0:
            pc = pc / m
        return pc
    
    def distance_filter(self, points: np.ndarray) -> np.ndarray:
        """距离过滤，保留距离原点在阈值内的点"""
        dists = np.linalg.norm(points, axis=1)
        return dists < self.distance_threshold
    
    def z_filter(self, points: np.ndarray) -> np.ndarray:
        """z坐标过滤，过滤掉z <= min_z的点"""
        return points[:, 2] > self.min_z
    
    def filter_and_sample(self, points: np.ndarray, colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """过滤并采样点云到指定数量"""
        # 距离过滤
        near_mask = self.distance_filter(points)
        
        # z坐标过滤
        z_mask = self.z_filter(points)
        
        # 合并过滤条件
        keep_mask = near_mask & z_mask
        
        points = points[keep_mask]
        colors = colors[keep_mask]
        
        # 采样到目标数量
        if len(points) > self.target_points:
            idx = np.random.choice(len(points), self.target_points, replace=False)
            points = points[idx]
            colors = colors[idx]
        elif len(points) < self.target_points:
            # 不足时重复采样
            if len(points) > 0:
                pad_idx = np.random.choice(len(points), self.target_points - len(points), replace=True)
                points = np.concatenate([points, points[pad_idx]], axis=0)
                colors = np.concatenate([colors, colors[pad_idx]], axis=0)
            else:
                # 如果没有点，创建零点云
                points = np.zeros((self.target_points, 3))
                colors = np.zeros((self.target_points, 3))
        
        # 应用归一化
        if self.normalize:
            points = self.pc_normalize(points)
        
        return points, colors


class ChunkingTrajectoryDataset(Dataset):
    """支持action chunking的轨迹数据集"""
    
    def __init__(self, 
                 h5_file_path: str, 
                 horizon: int = 10,  # action chunking的序列长度
                 target_points: int = 1024,
                 use_left_camera: bool = True,
                 use_right_camera: bool = True,
                 normalize_actions: bool = False,
                 normalize_pointcloud: bool = True):
        """
        Args:
            h5_file_path: h5文件路径
            horizon: action chunking的序列长度
            target_points: 每个点云的目标点数
            use_left_camera: 是否使用左摄像头数据
            use_right_camera: 是否使用右摄像头数据
            normalize_actions: 是否归一化actions
            normalize_pointcloud: 是否归一化点云
        """
        self.h5_file_path = h5_file_path
        self.horizon = horizon
        self.target_points = target_points
        self.use_left_camera = use_left_camera
        self.use_right_camera = use_right_camera
        self.normalize_actions = normalize_actions
        self.normalize_pointcloud = normalize_pointcloud
        
        self.preprocessor = PointCloudPreprocessor(target_points=target_points, normalize=normalize_pointcloud)
        
        # 加载数据并构建索引
        self._build_episode_index()
        
        if self.normalize_actions and len(self.episode_info) > 0:
            self._compute_action_stats()
    
    def _build_episode_index(self):
        """构建轨迹索引，确保每个样本都有足够的future actions"""
        self.episode_info = []
        
        with h5py.File(self.h5_file_path, 'r') as f:
            traj_keys = [k for k in f.keys() if k.startswith('traj_')]
            
            for traj_key in traj_keys:
                traj = f[traj_key]
                
                # 检查必要的数据是否存在
                if 'actions' not in traj:
                    continue
                if 'obs' not in traj or 'pointcloud' not in traj['obs']:
                    continue
                if 'xyzw' not in traj['obs']['pointcloud']:
                    continue
                
                # 获取长度
                actions_length = traj['actions'].shape[0]
                pointcloud_length = traj['obs']['pointcloud']['xyzw'].shape[0]
                
                # 使用较小的长度以确保数据对齐
                episode_length = min(actions_length, pointcloud_length)
                
                # 只使用能提供完整horizon的步骤
                for step in range(episode_length - self.horizon + 1):
                    self.episode_info.append({
                        'traj_key': traj_key,
                        'step': step,
                        'episode_length': episode_length
                    })
        
        print(f"Loaded {len(self.episode_info)} chunking samples from {len(set([info['traj_key'] for info in self.episode_info]))} trajectories")
        print(f"Each sample contains {self.horizon} future actions")
    
    def _compute_action_stats(self):
        """计算action的统计信息用于归一化"""
        all_actions = []
        
        with h5py.File(self.h5_file_path, 'r') as f:
            for info in self.episode_info:
                # 收集所有horizon内的actions
                for i in range(self.horizon):
                    step = info['step'] + i
                    action = f[info['traj_key']]['actions'][step]
                    all_actions.append(action)
        
        all_actions = np.array(all_actions)
        self.action_mean = np.mean(all_actions, axis=0)
        self.action_std = np.std(all_actions, axis=0)
        self.action_std[self.action_std < 1e-6] = 1.0  # 避免除零
        
        print(f"Action mean: {self.action_mean}")
        print(f"Action std: {self.action_std}")
    
    def __len__(self):
        return len(self.episode_info)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """获取单个样本，包含当前观测和future action sequence"""
        info = self.episode_info[idx]
        
        with h5py.File(self.h5_file_path, 'r') as f:
            traj = f[info['traj_key']]
            
            # 获取当前状态
            state = traj['obs']['agent']['qpos'][info['step']][:6]
            
            # 获取future action sequence
            action_sequence = []
            for i in range(self.horizon):
                step = info['step'] + i
                action = traj['actions'][step]
                if self.normalize_actions:
                    action = (action - self.action_mean) / self.action_std
                action_sequence.append(action)
            action_sequence = np.array(action_sequence)  # (horizon, action_dim)
            
            # 获取点云数据
            pointcloud_xyzw = traj['obs']['pointcloud']['xyzw'][info['step']]  # shape: (N, 4)
            pointcloud_xyz = pointcloud_xyzw[:, :3]  # 只取xyz，忽略w
            
            # 获取RGB数据（如果存在）
            has_rgb = 'rgb' in traj['obs']['pointcloud']
            if has_rgb:
                pointcloud_rgb = traj['obs']['pointcloud']['rgb'][info['step']] / 255.0  # 归一化到[0,1]
            else:
                pointcloud_rgb = np.ones((len(pointcloud_xyz), 3)) * 0.5  # 默认灰色
            
            # 假设前半部分是左摄像头，后半部分是右摄像头
            mid_point = len(pointcloud_xyz) // 2
            
            processed_points = []
            processed_colors = []
            
            if self.use_left_camera:
                left_points = pointcloud_xyz[:mid_point]
                left_colors = pointcloud_rgb[:mid_point]
                left_points_proc, left_colors_proc = self.preprocessor.filter_and_sample(left_points, left_colors)
                processed_points.append(left_points_proc)
                processed_colors.append(left_colors_proc)
            
            if self.use_right_camera:
                right_points = pointcloud_xyz[mid_point:]
                right_colors = pointcloud_rgb[mid_point:]
                right_points_proc, right_colors_proc = self.preprocessor.filter_and_sample(right_points, right_colors)
                processed_points.append(right_points_proc)
                processed_colors.append(right_colors_proc)
            
            # 合并处理后的点云
            if processed_points:
                final_points = np.concatenate(processed_points, axis=0)
                final_colors = np.concatenate(processed_colors, axis=0)
                
                # 如果合并后超过目标点数，重新采样
                if len(final_points) > self.target_points:
                    idx_sample = np.random.choice(len(final_points), self.target_points, replace=False)
                    final_points = final_points[idx_sample]
                    final_colors = final_colors[idx_sample]
                elif len(final_points) < self.target_points:
                    # 不足时重复采样
                    if len(final_points) > 0:
                        pad_idx = np.random.choice(len(final_points), self.target_points - len(final_points), replace=True)
                        final_points = np.concatenate([final_points, final_points[pad_idx]], axis=0)
                        final_colors = np.concatenate([final_colors, final_colors[pad_idx]], axis=0)
                    else:
                        final_points = np.zeros((self.target_points, 3))
                        final_colors = np.zeros((self.target_points, 3))
            else:
                final_points = np.zeros((self.target_points, 3))
                final_colors = np.zeros((self.target_points, 3))
            
            # 合并点云和颜色信息
            pointcloud = np.concatenate([final_points, final_colors], axis=1)  # (N, 6)
        
        return {
            'pointcloud': torch.FloatTensor(pointcloud),
            'state': torch.FloatTensor(state),
            'actions': torch.FloatTensor(action_sequence)  # (horizon, action_dim)
        }


class TrajectoryDataset(Dataset):
    """轨迹数据集，用于加载h5文件中的轨迹数据"""
    
    def __init__(self, 
                 h5_file_path: str, 
                 target_points: int = 1024,
                 use_left_camera: bool = True,
                 use_right_camera: bool = True,
                 normalize_actions: bool = False,
                 normalize_pointcloud: bool = True):
        """
        Args:
            h5_file_path: h5文件路径
            target_points: 每个点云的目标点数
            use_left_camera: 是否使用左摄像头数据
            use_right_camera: 是否使用右摄像头数据
            normalize_actions: 是否归一化actions
            normalize_pointcloud: 是否归一化点云
        """
        self.h5_file_path = h5_file_path
        self.target_points = target_points
        self.use_left_camera = use_left_camera
        self.use_right_camera = use_right_camera
        self.normalize_actions = normalize_actions
        self.normalize_pointcloud = normalize_pointcloud
        
        self.preprocessor = PointCloudPreprocessor(target_points=target_points, normalize=normalize_pointcloud)
        
        # 加载数据并构建索引
        self._build_episode_index()
        
        if self.normalize_actions and len(self.episode_info) > 0:
            self._compute_action_stats()
    
    def _build_episode_index(self):
        """构建轨迹索引"""
        self.episode_info = []
        
        with h5py.File(self.h5_file_path, 'r') as f:
            traj_keys = [k for k in f.keys() if k.startswith('traj_')]
            
            for traj_key in traj_keys:
                traj = f[traj_key]
                
                # 检查必要的数据是否存在
                if 'actions' not in traj:
                    continue
                if 'obs' not in traj or 'pointcloud' not in traj['obs']:
                    continue
                if 'xyzw' not in traj['obs']['pointcloud']:
                    continue
                
                # 获取长度
                actions_length = traj['actions'].shape[0]
                pointcloud_length = traj['obs']['pointcloud']['xyzw'].shape[0]
                
                # 使用较小的长度以确保数据对齐
                episode_length = min(actions_length, pointcloud_length)
                
                for step in range(episode_length):
                    self.episode_info.append({
                        'traj_key': traj_key,
                        'step': step,
                        'episode_length': episode_length
                    })
        
        print(f"Loaded {len(self.episode_info)} samples from {len(set([info['traj_key'] for info in self.episode_info]))} trajectories")
    
    def _compute_action_stats(self):
        """计算action的统计信息用于归一化"""
        all_actions = []
        
        with h5py.File(self.h5_file_path, 'r') as f:
            for info in self.episode_info:
                action = f[info['traj_key']]['actions'][info['step']]
                all_actions.append(action)
        
        all_actions = np.array(all_actions)
        self.action_mean = np.mean(all_actions, axis=0)
        self.action_std = np.std(all_actions, axis=0)
        self.action_std[self.action_std < 1e-6] = 1.0  # 避免除零
        
        print(f"Action mean: {self.action_mean}")
        print(f"Action std: {self.action_std}")
    
    def __len__(self):
        return len(self.episode_info)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """获取单个样本"""
        info = self.episode_info[idx]
        
        with h5py.File(self.h5_file_path, 'r') as f:
            traj = f[info['traj_key']]
            state = traj['obs']['agent']['qpos'][info['step']][:6]
            # 获取action
            action = traj['actions'][info['step']]
            if self.normalize_actions:
                action = (action - self.action_mean) / self.action_std
            
            # 获取点云数据
            pointcloud_xyzw = traj['obs']['pointcloud']['xyzw'][info['step']]  # shape: (N, 4)
            pointcloud_xyz = pointcloud_xyzw[:, :3]  # 只取xyz，忽略w
            
            # 获取RGB数据（如果存在）
            has_rgb = 'rgb' in traj['obs']['pointcloud']
            if has_rgb:
                pointcloud_rgb = traj['obs']['pointcloud']['rgb'][info['step']] / 255.0  # 归一化到[0,1]
            else:
                pointcloud_rgb = np.ones((len(pointcloud_xyz), 3)) * 0.5  # 默认灰色
            
            # 假设前半部分是左摄像头，后半部分是右摄像头
            mid_point = len(pointcloud_xyz) // 2
            
            processed_points = []
            processed_colors = []
            
            if self.use_left_camera:
                left_points = pointcloud_xyz[:mid_point]
                left_colors = pointcloud_rgb[:mid_point]
                left_points_proc, left_colors_proc = self.preprocessor.filter_and_sample(left_points, left_colors)
                processed_points.append(left_points_proc)
                processed_colors.append(left_colors_proc)
            
            if self.use_right_camera:
                right_points = pointcloud_xyz[mid_point:]
                right_colors = pointcloud_rgb[mid_point:]
                right_points_proc, right_colors_proc = self.preprocessor.filter_and_sample(right_points, right_colors)
                processed_points.append(right_points_proc)
                processed_colors.append(right_colors_proc)
            
            # 合并处理后的点云
            if processed_points:
                final_points = np.concatenate(processed_points, axis=0)
                final_colors = np.concatenate(processed_colors, axis=0)
                
                # 如果合并后超过目标点数，重新采样
                if len(final_points) > self.target_points:
                    idx_sample = np.random.choice(len(final_points), self.target_points, replace=False)
                    final_points = final_points[idx_sample]
                    final_colors = final_colors[idx_sample]
                elif len(final_points) < self.target_points:
                    # 不足时重复采样
                    if len(final_points) > 0:
                        pad_idx = np.random.choice(len(final_points), self.target_points - len(final_points), replace=True)
                        final_points = np.concatenate([final_points, final_points[pad_idx]], axis=0)
                        final_colors = np.concatenate([final_colors, final_colors[pad_idx]], axis=0)
                    else:
                        final_points = np.zeros((self.target_points, 3))
                        final_colors = np.zeros((self.target_points, 3))
            else:
                final_points = np.zeros((self.target_points, 3))
                final_colors = np.zeros((self.target_points, 3))
            
            # 合并点云和颜色信息
            pointcloud = np.concatenate([final_points, final_colors], axis=1)  # (N, 6)
        
        return {
            'pointcloud': torch.FloatTensor(pointcloud),
            'actions': torch.FloatTensor(action),
            'state': torch.FloatTensor(state)
        }


def create_dataloader(h5_file_path: str,
                     batch_size: int = 32,
                     target_points: int = 1024,
                     use_left_camera: bool = True,
                     use_right_camera: bool = True,
                     normalize_actions: bool = False,
                     normalize_pointcloud: bool = True,
                     shuffle: bool = True,
                     num_workers: int = 4) -> DataLoader:
    """创建标准数据加载器"""
    dataset = TrajectoryDataset(
        h5_file_path=h5_file_path,
        target_points=target_points,
        use_left_camera=use_left_camera,
        use_right_camera=use_right_camera,
        normalize_actions=normalize_actions,
        normalize_pointcloud=normalize_pointcloud
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader


def create_chunking_dataloader(h5_file_path: str,
                              horizon: int = 10,
                              batch_size: int = 32,
                              target_points: int = 1024,
                              use_left_camera: bool = True,
                              use_right_camera: bool = True,
                              normalize_actions: bool = False,
                              normalize_pointcloud: bool = True,
                              shuffle: bool = True,
                              num_workers: int = 4) -> DataLoader:
    """创建支持action chunking的数据加载器"""
    dataset = ChunkingTrajectoryDataset(
        h5_file_path=h5_file_path,
        horizon=horizon,
        target_points=target_points,
        use_left_camera=use_left_camera,
        use_right_camera=use_right_camera,
        normalize_actions=normalize_actions,
        normalize_pointcloud=normalize_pointcloud
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader


if __name__ == "__main__":
    # 使用示例
    h5_file_path = "dataset/traj.h5"
    
    # 创建数据加载器
    dataloader = create_dataloader(
        h5_file_path=h5_file_path,
        batch_size=8,
        target_points=1024,
        use_left_camera=True,
        use_right_camera=True,
        normalize_actions=True,
        normalize_pointcloud=True,
        shuffle=True,
        num_workers=2
    )
    
    # 测试数据加载
    print(f"Dataset size: {len(dataloader.dataset)}")
    
    for i, batch in enumerate(dataloader):
        print(f"Batch {i}:")
        print(f"  Pointcloud shape: {batch['pointcloud'].shape}")
        print(f"  Actions shape: {batch['actions'].shape}")
        print(f"  Trajectory keys: {batch['traj_key'][:3]}...")  # 只显示前3个
        print(f"  Steps: {batch['step'][:3]}...")  # 只显示前3个
        
        if i >= 2:  # 只显示前3个batch
            break 