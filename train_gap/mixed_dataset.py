import numpy as np
import open3d as o3d
from torch.utils.data import Dataset
from typing import Optional

from human_dataset import HumanDataset
from robotic_dataset import RoboticDataset


class MixedHumanRoboticDataset(Dataset):
    def __init__(
        self,
        human_pt_dir: str,
        robotic_h5_path: str,
        action_chunking_size: int = 8,
        human_as_interaction: bool = True,
        split_robotic_to_correct_incorrect: bool = False,
        num_human_traj: Optional[int] = None,
    ) -> None:
        """
        将人类纠错(.pt，多轨迹list)与仿真数据(.h5)合并到一个Dataset中，
        并提供 get_balance_list() 给 BalancedInteractionDistributedSampler 使用。

        - human_as_interaction: 默认把人类数据作为 interaction 类别；
        """

        self.action_chunking_size = action_chunking_size
        self.human_dataset = HumanDataset(
            human_pt_dir,
            action_chunking_size=action_chunking_size,
            max_num_traj_files=num_human_traj,
        )
        self.robotic_dataset = RoboticDataset(robotic_h5_path, action_chunking_size=action_chunking_size)

        self.human_as_interaction = human_as_interaction
        self.split_robotic_to_correct_incorrect = split_robotic_to_correct_incorrect

        # 将两份数据按顺序拼接，记录来源与下标映射
        self.index_source = []  # 列表元素: (source_str, local_idx)
        for i in range(len(self.human_dataset)):
            self.index_source.append(("human", i))
        for j in range(len(self.robotic_dataset)):
            self.index_source.append(("robot", j))

        # 预构建三类索引，用于 sampler 的配额采样
        self.correct_indices = []
        self.interaction_indices = []

        # 先把人类数据划到 interaction（默认）
        for global_idx, (src, _) in enumerate(self.index_source):
            if src == "human":
                self.interaction_indices.append(global_idx)
            if src == "robot":
                self.correct_indices.append(global_idx)

    def __len__(self) -> int:
        return len(self.index_source)

    def __getitem__(self, idx: int):
        src, local_idx = self.index_source[idx]
        if src == "human":
            sample = self._get_human_sample(local_idx)
            if "cube_state" not in sample:
                sample["cube_state"] = np.zeros((7,), dtype=np.float32)
            return sample
        else:
            sample = self._get_robotic_sample(local_idx)
            sample["is_human_assist"] = np.array(0, dtype=np.int64)
            return sample

    # 供 BalancedInteractionDistributedSampler 使用（期望返回：correct, interaction, incorrect）
    def get_balance_list(self):
        return self.correct_indices, self.interaction_indices

    # ------------------------
    # 内部：读取并规范化样本
    # ------------------------
    def _get_human_sample(self, local_idx: int):
        sample = self.human_dataset[local_idx]
        pointcloud = sample.get("pointcloud_xyzw", None)
        tcp_pose = sample.get("tcp_pose", None)
        if pointcloud is not None and tcp_pose is not None:
            sample["pointcloud_xyzw"] = pointcloud.astype(np.float32)
        sample["is_human_assist"] = sample.get("is_human_assist", 1)
        return sample

    def _get_robotic_sample(self, local_idx: int):
        return self.robotic_dataset[local_idx]



