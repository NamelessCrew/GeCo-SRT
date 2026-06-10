import h5py
import numpy as np
import open3d as o3d
from torch.utils.data import Dataset


class RoboticDataset(Dataset):
    """
    Dataset for loading simulation demonstration trajectories from HDF5 files.

    The HDF5 file is expected to contain trajectories with keys like 'traj_0', 'traj_1', etc.
    Each trajectory should have:
        - actions: (T, action_dim)
        - obs/agent/qpos: (T, qpos_dim)
        - obs/extra/tcp_pose: (T, 7)
        - obs/extra/goal_pos: (T, 3)  [optional]
        - obs/pointcloud/xyzw: (T, N, 4)

    Args:
        data_path: path to the .h5 demonstration file
        action_chunking_size: number of actions per sample window
        skip_ids: optional set of trajectory keys to skip (e.g. failed trajectories)
    """

    def __init__(self, data_path, action_chunking_size=12, skip_ids=None):
        self.robotic_data = h5py.File(data_path, 'r')
        self.action_chunking_size = action_chunking_size
        self.have_goal_pos = False
        self.load_traj(self.robotic_data, skip_ids or set())

    def load_traj(self, h5py_file, skip_ids):
        traj_indexs_map = []
        total_number = 0
        self.invalid_keys = []

        traj_keys = [key for key in h5py_file.keys() if key.startswith('traj_')]
        for key in traj_keys:
            if key in skip_ids:
                continue
            traj_data = h5py_file[key]
            actions_len = len(traj_data['actions'])
            obs_len = len(traj_data['obs/agent/qpos'])
            if actions_len >= obs_len:
                self.invalid_keys.append(key)
            data_len = actions_len
            for k in range(data_len):
                if k + self.action_chunking_size < data_len:
                    traj_indexs_map.append([key, k, k + self.action_chunking_size])
                else:
                    traj_indexs_map.append([key, k, data_len])
                total_number += 1

        self.traj_indexs_map = traj_indexs_map
        self.total_number = total_number

    def proprocess_pointcloud(self, pointcloud_xyzw):
        max_distance = 2
        pointcloud_xyzw = pointcloud_xyzw[:, :3]
        pointcloud_xyzw = pointcloud_xyzw[pointcloud_xyzw[:, 2] >= 0.005]
        pointcloud_xyzw = pointcloud_xyzw[pointcloud_xyzw[:, 2] <= 2.5]

        distances = np.linalg.norm(pointcloud_xyzw, axis=1)
        pointcloud_xyzw = pointcloud_xyzw[distances < max_distance]

        num_points = 800
        if len(pointcloud_xyzw) > num_points:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pointcloud_xyzw)
            sampled_pcd = pcd.farthest_point_down_sample(num_points)
            pointcloud_xyzw = np.asarray(sampled_pcd.points)
        elif 0 < len(pointcloud_xyzw) < num_points:
            idx = np.random.choice(len(pointcloud_xyzw), num_points, replace=True)
            pointcloud_xyzw = pointcloud_xyzw[idx]

        return pointcloud_xyzw

    def filter_pointcloud_by_tcp_x(self, pointcloud_xyzw, tcp_pose):
        tcp_x = tcp_pose[0] - 0.1
        tcp_z = tcp_pose[2] + 0.25
        mask = (pointcloud_xyzw[..., 0] >= tcp_x) & (pointcloud_xyzw[..., 2] <= tcp_z)
        return pointcloud_xyzw[mask]

    def __len__(self):
        return self.total_number

    def __getitem__(self, idx):
        traj_name, traj_timestep, traj_action_chunking_end = self.traj_indexs_map[idx]
        traj_data = self.robotic_data[traj_name]

        actions = traj_data['actions'][traj_timestep: traj_action_chunking_end]
        while len(actions) != self.action_chunking_size:
            actions = np.concatenate([actions, actions[-1:]], axis=0)

        tcp_pose = traj_data['obs/extra/tcp_pose'][traj_timestep]
        qpos_7d = traj_data['obs']['agent']['qpos'][traj_timestep, :7]

        pointcloud_xyzw = traj_data['obs/pointcloud/xyzw'][traj_timestep]
        pointcloud_xyzw = self.filter_pointcloud_by_tcp_x(pointcloud_xyzw, tcp_pose)
        pointcloud_xyzw = self.proprocess_pointcloud(pointcloud_xyzw)

        goal_pos = (
            traj_data['obs/extra/goal_pos'][traj_timestep].astype(np.float32)
            if self.have_goal_pos
            else np.zeros((3,), dtype=np.float32)
        )

        return {
            'actions': actions.astype(np.float32),
            'qpos': qpos_7d.astype(np.float32),
            'goal_pos': goal_pos,
            'tcp_pose': tcp_pose.astype(np.float32),
            'pointcloud_xyzw': pointcloud_xyzw.astype(np.float32),
        }
