import numpy as np
from typing import List, Tuple, Optional, Dict
from torch.utils.data import Dataset

from human_dataset import HumanDataset
from robotic_dataset import RoboticDataset


class MultiTaskMixedDataset(Dataset):
    """
    将两个任务的人类纠错(.pt)与仿真(.h5)数据合并到一个Dataset中，
    以第二个任务为主，按比例混入第一个任务的数据。

    - main: 代表第二个任务（当前训练目标任务）
    - mix:  代表第一个任务（被混入的数据来源）
    - mix_in_ratio: 组合数据中，来自 mix 任务的数据占比（近似）
    - target_action_dim: 若各任务动作维度不同，按照该目标维度进行截断/零填充对齐
    """

    def __init__(
        self,
        main_human_pt_dir: str,
        main_robotic_h5_path: str,
        mix_human_pt_dir: str,
        mix_robotic_h5_path: str,
        action_chunking_size: int = 8,
        human_as_interaction: bool = True,
        mix_in_ratio: float = 0.2,
        target_action_dim: Optional[int] = None,
        mix_seed: int = 42,
        num_main_human_traj: Optional[int] = None,
        num_mix_human_traj: Optional[int] = None,
    ) -> None:
        self.action_chunking_size = action_chunking_size
        self.human_as_interaction = human_as_interaction
        self.mix_in_ratio = float(np.clip(mix_in_ratio, 0.0, 1.0))
        self.target_action_dim = target_action_dim
        self.rng = np.random.RandomState(mix_seed)
        

        # 构建四个底层数据集
        self.main_human = HumanDataset(
            main_human_pt_dir,
            action_chunking_size=action_chunking_size,
            max_num_traj_files=num_main_human_traj,
        )
        self.main_robot = RoboticDataset(main_robotic_h5_path, action_chunking_size=action_chunking_size, task_name='pick')
        self.mix_human = HumanDataset(
            mix_human_pt_dir,
            action_chunking_size=action_chunking_size,
            max_num_traj_files=num_mix_human_traj,
        )
        self.mix_robot = RoboticDataset(mix_robotic_h5_path, action_chunking_size=action_chunking_size, task_name='pick')
        
        # 为四类样本建立全局索引
        main_human_indices = [("main_human", i) for i in range(len(self.main_human))]
        main_robot_indices = [("main_robot", j) for j in range(len(self.main_robot))]
        mix_human_indices = [("mix_human", i) for i in range(len(self.mix_human))]
        mix_robot_indices = [("mix_robot", j) for j in range(len(self.mix_robot))]

        # 计算希望混入的 mix 总样本量（近似），以 main 样本总量为基准
        main_total = len(main_human_indices) + len(main_robot_indices)
        if self.mix_in_ratio <= 0.0 or main_total == 0:
            sampled_mix_human: List[Tuple[str, int]] = []
            sampled_mix_robot: List[Tuple[str, int]] = []
        else:
            # 目标：mix 占比 ~ mix_in_ratio => mix_count ~ mix_ratio/(1-mix_ratio) * main_total
            target_mix_total = int(round(self.mix_in_ratio / max(1e-8, (1.0 - self.mix_in_ratio)) * main_total))

            # 参考 main 的类别占比来分配 mix 的 human/robot 数量，避免类别失衡
            main_robot_frac = len(main_robot_indices) / max(1, main_total)
            target_mix_robot = int(round(main_robot_frac * target_mix_total))
            target_mix_human = max(0, target_mix_total - target_mix_robot)

            # 在 mix 源数据中随机采样指定数量（可放回采样以避免数量不足）
            sampled_mix_robot = self._sample_indices_with_replacement(mix_robot_indices, target_mix_robot)
            sampled_mix_human = self._sample_indices_with_replacement(mix_human_indices, target_mix_human)

        # 组合主任务与混入任务索引
        self.index_source: List[Tuple[str, int]] = (
            main_robot_indices + main_human_indices + sampled_mix_robot + sampled_mix_human
        )

        # 为平衡采样器构建 correct/interaction 列表
        # 默认：robot -> correct, human -> interaction
        self.correct_indices: List[int] = []
        self.interaction_indices: List[int] = []
        for global_idx, (src, _) in enumerate(self.index_source):
            if "robot" in src:
                self.correct_indices.append(global_idx)
            else:
                self.interaction_indices.append(global_idx)

    def _sample_indices_with_replacement(self, src_list: List[Tuple[str, int]], k: int) -> List[Tuple[str, int]]:
        if k <= 0:
            return []
        if len(src_list) == 0:
            return []
        if k <= len(src_list):
            selected = self.rng.choice(len(src_list), size=k, replace=False)
        else:
            selected = self.rng.choice(len(src_list), size=k, replace=True)
        return [src_list[i] for i in selected.tolist()]

    def __len__(self) -> int:
        return len(self.index_source)

    def __getitem__(self, idx: int):
        src, local_idx = self.index_source[idx]
        if src == "main_human":
            sample = self._get_human_sample(self.main_human, local_idx)
            sample["task"] = "main"
        elif src == "mix_human":
            sample = self._get_human_sample(self.mix_human, local_idx)
            sample["task"] = "mix"
        elif src == "main_robot":
            sample = self._get_robotic_sample(self.main_robot, local_idx)
            sample["task"] = "main"
        else:
            sample = self._get_robotic_sample(self.mix_robot, local_idx)
            sample["task"] = "mix"

        # 记录全局索引，供优先级更新使用
        sample["global_index"] = idx

        # 对齐动作维度
        if self.target_action_dim is not None:
            actions = sample["actions"]
            if actions.ndim == 1:
                actions = actions.reshape(1, -1)
            sample["actions"] = self._align_action_dim(actions, self.target_action_dim)
        return sample

    

    def get_balance_list(self):
        return self.correct_indices, self.interaction_indices

    def _get_human_sample(self, dataset: HumanDataset, local_idx: int):
        sample = dataset[local_idx]
        sample["is_human_assist"] = sample.get("is_human_assist", 1)
        return sample

    def _get_robotic_sample(self, dataset: RoboticDataset, local_idx: int):
        sample = dataset[local_idx]
        sample["is_human_assist"] = np.array(0, dtype=np.int64)
        return sample

    def _align_action_dim(self, actions: np.ndarray, target_dim: int) -> np.ndarray:
        # actions shape: (T, D)
        T, D = actions.shape
        if D == target_dim:
            return actions.astype(np.float32)
        # 特例：7D -> 4D，取前三维位移与最后一维抓取 [0,1,2,6]
        if D == 7 and target_dim == 4:
            return np.concatenate([actions[:, :3], actions[:, 6:7]], axis=1).astype(np.float32)
        if D == 4 and target_dim == 7:
            return np.concatenate([actions[:, :3], np.zeros((T, 3)), actions[:, 3:4]], axis=1).astype(np.float32)
        # 通用裁剪：取前 target_dim 维
        if D > target_dim:
            return actions[:, :target_dim].astype(np.float32)
        # 通用补零对齐：右侧补零
        aligned = np.zeros((T, target_dim), dtype=np.float32)
        aligned[:, :D] = actions.astype(np.float32)
        return aligned


class MultiTaskGeneralDataset(Dataset):
    """
    通用多任务数据集：以一个主任务为基准，按比例混入若干个辅助任务（3-4个均可）。

    - 主任务包含：main_human_pt_dir, main_robotic_h5_path
    - 辅助任务列表：aux_human_pt_dirs[i], aux_robotic_h5_paths[i]，可选 aux_task_names[i]
    - mix_in_ratio: 所有辅助任务样本总数相对于主任务样本总数的近似占比
    - target_action_dim: 将所有任务的动作对齐到该维度（裁剪或补零）
    """

    def __init__(
        self,
        main_human_pt_dir: str,
        main_robotic_h5_path: str,
        aux_human_pt_dirs: List[str],
        aux_robotic_h5_paths: List[str],
        action_chunking_size: int = 8,
        human_as_interaction: bool = True,
        mix_in_ratio: float = 0.2,
        target_action_dim: Optional[int] = None,
        mix_seed: int = 42,
        num_main_human_traj: Optional[int] = None,
        num_aux_human_traj: Optional[List[Optional[int]]] = None,
        aux_task_names: Optional[List[str]] = None,
    ) -> None:
        assert len(aux_human_pt_dirs) == len(aux_robotic_h5_paths), "辅助任务的人类与机器人数据路径数目需一致"
        self.action_chunking_size = action_chunking_size
        self.human_as_interaction = human_as_interaction
        self.mix_in_ratio = float(np.clip(mix_in_ratio, 0.0, 1.0))
        self.target_action_dim = target_action_dim
        self.rng = np.random.RandomState(mix_seed)

        # 准备辅助任务名称
        num_aux = len(aux_human_pt_dirs)
        if aux_task_names is None or len(aux_task_names) != num_aux:
            aux_task_names = [f"aux{i}" for i in range(num_aux)]
        self.aux_task_names = aux_task_names

        # 主任务数据集
        self.main_human = HumanDataset(
            main_human_pt_dir,
            action_chunking_size=action_chunking_size,
            max_num_traj_files=num_main_human_traj,
        )
        # 注意：主任务机器人数据的 task_name 用于 RoboticDataset 内的过滤逻辑
        self.main_robot = RoboticDataset(main_robotic_h5_path, action_chunking_size=action_chunking_size, task_name='plug')

        # 辅助任务数据集
        self.aux_humans: List[HumanDataset] = []
        self.aux_robots: List[RoboticDataset] = []
        self.aux_task_meta: List[Dict[str, str]] = []  # 保存名称等元信息
        num_aux_limits = num_aux_human_traj if num_aux_human_traj is not None else [None] * num_aux
        for i in range(num_aux):
            name = aux_task_names[i]
            self.aux_humans.append(
                HumanDataset(
                    aux_human_pt_dirs[i],
                    action_chunking_size=action_chunking_size,
                    max_num_traj_files=num_aux_limits[i] if i < len(num_aux_limits) else None,
                )
            )
            # 对于机器人数据，推断 task_name：简单基于路径包含关键字
            task_name = 'banana'
            path_lower = aux_robotic_h5_paths[i].lower()
            if 'pluginsert' in path_lower:
                task_name = 'plug'
            elif 'stackcube' in path_lower:
                task_name = 'stack'
            elif 'pickcube' in path_lower:
                task_name = 'pick'
            print("task_name: ", task_name)
            self.aux_robots.append(
                RoboticDataset(aux_robotic_h5_paths[i], action_chunking_size=action_chunking_size, task_name=task_name)
            )
            self.aux_task_meta.append({'name': name, 'robot_task_name': task_name})

        # 构建全局索引：主任务完整 + 按配比从各辅助任务采样
        main_human_indices = [("main_human", i) for i in range(len(self.main_human))]
        main_robot_indices = [("main_robot", j) for j in range(len(self.main_robot))]

        # 计算主任务总样本数
        main_total = len(main_human_indices) + len(main_robot_indices)

        # 预先统计每个辅助任务的可用样本数
        aux_human_indices_all: List[List[Tuple[str, int]]] = []
        aux_robot_indices_all: List[List[Tuple[str, int]]] = []
        for i, name in enumerate(self.aux_task_names):
            a_h = [(f"{name}_human", k) for k in range(len(self.aux_humans[i]))]
            a_r = [(f"{name}_robot", k) for k in range(len(self.aux_robots[i]))]
            aux_human_indices_all.append(a_h)
            aux_robot_indices_all.append(a_r)

        # 目标混入样本总量
        if self.mix_in_ratio <= 0.0 or main_total == 0 or num_aux == 0:
            selected_aux_h: List[Tuple[str, int]] = []
            selected_aux_r: List[Tuple[str, int]] = []
        else:
            target_mix_total = int(round(self.mix_in_ratio / max(1e-8, (1.0 - self.mix_in_ratio)) * main_total))
            # 维持与主任务相近的人机比例
            main_robot_frac = len(main_robot_indices) / max(1, main_total)
            target_mix_robot = int(round(main_robot_frac * target_mix_total))
            target_mix_human = max(0, target_mix_total - target_mix_robot)

            # 各辅助任务的可用量
            aux_total_sizes = [len(aux_human_indices_all[i]) + len(aux_robot_indices_all[i]) for i in range(num_aux)]
            total_aux_pool = sum(aux_total_sizes)
            if total_aux_pool <= 0:
                selected_aux_h, selected_aux_r = [], []
            else:
                # 按各任务在辅助池中的占比，分配 human/robot 配额
                selected_aux_h = []
                selected_aux_r = []
                for i in range(num_aux):
                    if aux_total_sizes[i] <= 0:
                        continue
                    frac = aux_total_sizes[i] / total_aux_pool
                    need_h = int(round(frac * target_mix_human))
                    need_r = int(round(frac * target_mix_robot))
                    # human 内部采样
                    selected_aux_h.extend(self._sample_indices_with_replacement(aux_human_indices_all[i], need_h))
                    # robot 内部采样
                    selected_aux_r.extend(self._sample_indices_with_replacement(aux_robot_indices_all[i], need_r))

                # 若四舍五入导致数量不匹配，简单回填
                def _refill(pool_lists, selected_list, target_total):
                    deficit = target_total - len(selected_list)
                    if deficit > 0:
                        flat_pool = [x for lst in pool_lists for x in lst]
                        selected_list.extend(self._sample_indices_with_replacement(flat_pool, deficit))
                _refill(aux_human_indices_all, selected_aux_h, target_mix_human)
                _refill(aux_robot_indices_all, selected_aux_r, target_mix_robot)

        # 组合最终索引
        self.index_source: List[Tuple[str, int]] = main_robot_indices + main_human_indices + selected_aux_r + selected_aux_h

        # correct/interaction 列表（robot 视为 correct，human 视为 interaction）
        self.correct_indices: List[int] = []
        self.interaction_indices: List[int] = []
        for global_idx, (src, _) in enumerate(self.index_source):
            if "robot" in src:
                self.correct_indices.append(global_idx)
            else:
                self.interaction_indices.append(global_idx)

    def _sample_indices_with_replacement(self, src_list: List[Tuple[str, int]], k: int) -> List[Tuple[str, int]]:
        if k <= 0:
            return []
        if len(src_list) == 0:
            return []
        if k <= len(src_list):
            selected = self.rng.choice(len(src_list), size=k, replace=False)
        else:
            selected = self.rng.choice(len(src_list), size=k, replace=True)
        return [src_list[i] for i in selected.tolist()]

    def __len__(self) -> int:
        return len(self.index_source)

    def __getitem__(self, idx: int):
        src, local_idx = self.index_source[idx]
        if src == "main_human":
            sample = self._get_human_sample(self.main_human, local_idx)
            sample["task"] = "main"
        elif src == "main_robot":
            sample = self._get_robotic_sample(self.main_robot, local_idx)
            sample["task"] = "main"
        elif src.endswith("_human"):
            # aux human
            name = src[:-len("_human")]
            aux_idx = self.aux_task_names.index(name)
            sample = self._get_human_sample(self.aux_humans[aux_idx], local_idx)
            sample["task"] = name
        else:
            # aux robot
            name = src[:-len("_robot")]
            aux_idx = self.aux_task_names.index(name)
            sample = self._get_robotic_sample(self.aux_robots[aux_idx], local_idx)
            sample["task"] = name

        # 记录全局索引
        sample["global_index"] = idx

        # 动作对齐
        if self.target_action_dim is not None:
            actions = sample["actions"]
            if actions.ndim == 1:
                actions = actions.reshape(1, -1)
            sample["actions"] = self._align_action_dim(actions, self.target_action_dim)
        return sample

    def get_balance_list(self):
        return self.correct_indices, self.interaction_indices

    def _get_human_sample(self, dataset: HumanDataset, local_idx: int):
        sample = dataset[local_idx]
        sample["is_human_assist"] = sample.get("is_human_assist", 1)
        return sample

    def _get_robotic_sample(self, dataset: RoboticDataset, local_idx: int):
        sample = dataset[local_idx]
        sample["is_human_assist"] = np.array(0, dtype=np.int64)
        return sample

    def _align_action_dim(self, actions: np.ndarray, target_dim: int) -> np.ndarray:
        T, D = actions.shape
        if D == target_dim:
            return actions.astype(np.float32)
        # 特例：4D -> 7D，保持抓取在末位：[前三维, 0, 0, 0, 最后一维]
        if D == 4 and target_dim == 7:
            zeros = np.zeros((T, 3), dtype=np.float32)
            return np.concatenate([actions[:, :3].astype(np.float32), zeros, actions[:, 3:4].astype(np.float32)], axis=1)
        if D == 7 and target_dim == 4:
            return np.concatenate([actions[:, :3], actions[:, 6:7]], axis=1).astype(np.float32)
        if D > target_dim:
            return actions[:, :target_dim].astype(np.float32)
        aligned = np.zeros((T, target_dim), dtype=np.float32)
        aligned[:, :D] = actions.astype(np.float32)
        return aligned

