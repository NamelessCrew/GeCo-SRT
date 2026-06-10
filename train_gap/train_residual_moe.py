import os
import sys
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

xwk_workspace_path = os.path.join(os.path.dirname(__file__), './point_policy')
sys.path.insert(0, os.path.abspath(xwk_workspace_path))

from point_policy.policy_model import PointNetFeatureEncoder, PointNetFeatureEncoderMoe
from policy import DiffusionPolicy
from multi_task_mixed_dataset import MultiTaskMixedDataset, MultiTaskGeneralDataset
from sampler import BalancedInteractionDistributedSampler, BalancedInteractionPERDistributedSampler
from pointcloud_simple import compute_pointcloud_label_features


@dataclass
class Args:
    exp_name: Optional[str] = "geco_srt"
    seed: int = 1
    cuda: bool = True

    # ---------- main task data paths ----------
    main_human_dataset_path: str = "path/to/main_task/human_trajectories"
    """directory containing .pt human demonstration files for the main task"""
    main_robotic_dataset_path: str = "path/to/main_task/demo.h5"
    """HDF5 simulation demonstration file for the main task"""

    # ---------- auxiliary task data paths (multi-task) ----------
    aux_human_dataset_paths: List[str] = field(default_factory=list)
    """list of .pt directories for auxiliary tasks"""
    aux_robotic_dataset_paths: List[str] = field(default_factory=list)
    """list of .h5 paths for auxiliary tasks"""
    aux_task_names: Optional[List[str]] = None
    """optional names for auxiliary tasks"""
    aux_action_dims: Optional[List[int]] = None
    """action dimensions for each auxiliary task"""

    # ---------- legacy two-task paths (optional) ----------
    mix_human_dataset_path: Optional[str] = None
    mix_robotic_dataset_path: Optional[str] = None

    # ---------- training hyperparameters ----------
    total_iters: int = 3000
    batch_size: int = 128
    action_chunking_size: int = 8
    action_dim: int = 7
    """main task action dimension"""
    state_dim: int = 17
    hidden_dim: int = 128
    num_diffusion_steps: int = 10

    # ---------- pretrained checkpoints ----------
    base_resume_ckpt: str = "path/to/main_task/policy_iter_N.pth"
    """frozen base policy checkpoint for the main task"""
    point_cloud_pretrain_path: str = "./point_policy/ckpts/pointnet2.pth"
    """pretrained PointNet++ weights"""
    residual_pretrain_path: Optional[str] = None
    """optional: resume residual encoder from a previous checkpoint"""

    aux_base_resume_ckpts: Optional[List[str]] = None
    """frozen base policy checkpoints for auxiliary tasks"""
    mix_base_resume_ckpt: Optional[str] = None
    """legacy: base policy ckpt for the single mix task"""
    mix_action_dim: int = 4

    # ---------- state conditioning ----------
    use_state: bool = False
    use_tcp_pose: bool = False
    use_joint_pos: bool = False

    # ---------- optimizer ----------
    moe_lr: float = 1e-3
    save_freq: Optional[int] = 25

    # ---------- multi-task mixing ----------
    mix_in_ratio: float = 0.1
    """fraction of auxiliary task data in each batch"""
    correct_ratio: float = 0.05
    """fraction of correct (simulation) samples in each batch"""
    interaction_ratio: float = 0.95
    """fraction of interaction (human) samples in each batch"""
    num_main_human_traj: Optional[int] = None
    """limit number of human trajectories loaded for the main task"""

    # ---------- MoE architecture ----------
    moe_num_experts: int = 3
    moe_gate_hidden_dim: int = 128
    moe_label_subsample: int = 256
    moe_use_labels: bool = True
    moe_label_ks: List[int] = field(default_factory=lambda: [16, 32, 64])
    moe_expert_type: str = "mlp"
    moe_expert_hidden_dim: int = 256
    moe_lora_rank: int = 16
    moe_lora_alpha: int = 16

    # ---------- Prioritized Experience Replay (PER) ----------
    use_per: bool = True
    per_alpha: float = 0.6
    per_eps: float = 1e-6
    per_ema_beta: float = 0.4
    """EMA smoothing coefficient for loss / expert utilization buffers"""


def _set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    for p in module.parameters():
        p.requires_grad = requires_grad


class FeatureAdapter(nn.Module):
    """
    GeCo-SRT core module.

    Wraps a frozen base DiffusionPolicy and a trainable residual PointNet MoE encoder.
    The residual feature is added to the base point cloud feature before being fed to
    the frozen diffusion head, enabling continual sim-to-real transfer.
    """

    def __init__(self, base_main: DiffusionPolicy, base_mix: DiffusionPolicy,
                 hidden_dim: int, residual_pretrain_path: str) -> None:
        super().__init__()
        self.base_main = base_main
        self.base_mix = base_mix
        self.encoder = PointNetFeatureEncoderMoe(
            pretrain_path=residual_pretrain_path,
            output_dim=hidden_dim,
            enable_finetuning=True,
        )

    @torch.no_grad()
    def _encode_state(self, base: DiffusionPolicy, state: torch.Tensor) -> torch.Tensor:
        return base.state_encoder(state)

    def _build_global_cond(self, base: DiffusionPolicy,
                           obs: Dict[str, torch.Tensor]):
        pc_xyz = obs['pointcloud_xyzw'][..., :3]
        residual_feat, load_balancing_loss, avg_expert_utilization = self.encoder(pc_xyz)
        with torch.no_grad():
            base_feat = base.pointcloud_encoder(pc_xyz)
            state_feat = self._encode_state(base, obs['state'])
        pc_feat = base_feat + residual_feat
        return torch.cat([state_feat, pc_feat], dim=1), load_balancing_loss, avg_expert_utilization

    def compute_task_loss(self, base: DiffusionPolicy,
                          obs: Dict[str, torch.Tensor],
                          action_seq: torch.Tensor):
        B = obs['pointcloud_xyzw'].shape[0]
        obs_cond, load_balancing_loss, avg_expert_utilization = self._build_global_cond(base, obs)
        noise = torch.randn((B, base.action_chunking_size, base.act_dim), device=obs_cond.device)
        timesteps = torch.randint(
            0, base.noise_scheduler.config.num_train_timesteps, (B,), device=obs_cond.device
        ).long()
        noisy_action_seq = base.noise_scheduler.add_noise(action_seq, noise, timesteps)
        noise_pred = base.noise_pred_net(noisy_action_seq, timesteps, global_cond=obs_cond)
        return F.mse_loss(noise_pred, noise) + load_balancing_loss, avg_expert_utilization

    def compute_task_loss_per_sample(self, base: DiffusionPolicy,
                                     obs: Dict[str, torch.Tensor],
                                     action_seq: torch.Tensor):
        B = obs['pointcloud_xyzw'].shape[0]
        obs_cond, load_balancing_loss, avg_expert_utilization = self._build_global_cond(base, obs)
        noise = torch.randn((B, base.action_chunking_size, base.act_dim), device=obs_cond.device)
        timesteps = torch.randint(
            0, base.noise_scheduler.config.num_train_timesteps, (B,), device=obs_cond.device
        ).long()
        noisy_action_seq = base.noise_scheduler.add_noise(action_seq, noise, timesteps)
        noise_pred = base.noise_pred_net(noisy_action_seq, timesteps, global_cond=obs_cond)
        per_elem = F.mse_loss(noise_pred, noise, reduction='none')
        per_sample = per_elem.mean(dim=(1, 2))
        return per_sample + load_balancing_loss, avg_expert_utilization


def augment_pointcloud_batch(pc, aug_prob=0.6, trans_range=0.06,
                              jitter_ratio=0.2, jitter_std=0.02, jitter_clip=0.02):
    B, N, _ = pc.shape
    device = pc.device
    do_aug = torch.rand(B, device=device) < aug_prob
    for i in range(B):
        if do_aug[i]:
            translation = torch.empty((1, 3), device=device).uniform_(-trans_range, trans_range)
            pc[i] += translation
            jitter_mask = torch.rand(N, device=device) < jitter_ratio
            jitter = torch.clamp(
                torch.randn((N, 3), device=device) * jitter_std, -jitter_clip, jitter_clip
            )
            pc[i][jitter_mask] += jitter[jitter_mask]
    return pc


if __name__ == "__main__":
    import tyro

    args = tyro.cli(Args)
    args.exp_name += str(int(time.time()))

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # ---- build dataset ----
    use_general = (
        len(args.aux_human_dataset_paths) > 0
        and len(args.aux_robotic_dataset_paths) == len(args.aux_human_dataset_paths)
    )

    aux_action_dims = args.aux_action_dims if (args.aux_action_dims is not None and use_general) else []
    if use_general and len(aux_action_dims) != len(args.aux_human_dataset_paths):
        aux_action_dims = [args.action_dim] * len(args.aux_human_dataset_paths)
    all_dims = [args.action_dim]
    if not use_general and args.mix_base_resume_ckpt is not None:
        all_dims.append(getattr(args, 'mix_action_dim', args.action_dim))
    if use_general:
        all_dims.extend(aux_action_dims)
    dataset_target_action_dim = max(all_dims) if all_dims else args.action_dim

    if use_general:
        dataset = MultiTaskGeneralDataset(
            main_human_pt_dir=args.main_human_dataset_path,
            main_robotic_h5_path=args.main_robotic_dataset_path,
            aux_human_pt_dirs=args.aux_human_dataset_paths,
            aux_robotic_h5_paths=args.aux_robotic_dataset_paths,
            action_chunking_size=args.action_chunking_size,
            human_as_interaction=True,
            mix_in_ratio=args.mix_in_ratio,
            target_action_dim=dataset_target_action_dim,
            num_main_human_traj=args.num_main_human_traj,
            num_aux_human_traj=None,
            aux_task_names=args.aux_task_names,
        )
    else:
        dataset = MultiTaskMixedDataset(
            main_human_pt_dir=args.main_human_dataset_path,
            main_robotic_h5_path=args.main_robotic_dataset_path,
            mix_human_pt_dir=args.mix_human_dataset_path or args.main_human_dataset_path,
            mix_robotic_h5_path=args.mix_robotic_dataset_path or args.main_robotic_dataset_path,
            action_chunking_size=args.action_chunking_size,
            human_as_interaction=True,
            mix_in_ratio=args.mix_in_ratio,
            target_action_dim=dataset_target_action_dim,
            num_main_human_traj=args.num_main_human_traj,
            num_mix_human_traj=None,
        )

    # ---- PER priority buffers ----
    loss_buffer = np.ones(len(dataset), dtype=np.float64) * 1e-6
    expert_utilizations_buffer = np.zeros((len(dataset), args.moe_num_experts), dtype=np.float64)
    sampling_priorities = np.ones(len(dataset), dtype=np.float64)

    if args.use_per:
        sampler = BalancedInteractionPERDistributedSampler(
            dataset=dataset,
            correct_ratio=args.correct_ratio,
            interaction_ratio=args.interaction_ratio,
            batch_size=args.batch_size,
            priorities=sampling_priorities,
            per_alpha=args.per_alpha,
            num_replicas=1,
            rank=0,
            shuffle=True,
            seed=args.seed,
            eps=args.per_eps,
        )
    else:
        sampler = BalancedInteractionDistributedSampler(
            dataset=dataset,
            correct_ratio=args.correct_ratio,
            interaction_ratio=args.interaction_ratio,
            batch_size=args.batch_size,
            num_replicas=1,
            rank=0,
            shuffle=True,
            seed=args.seed,
        )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # ---- build frozen base policies ----
    def _build_policy(action_dim: int, ckpt_path: str) -> DiffusionPolicy:
        policy = DiffusionPolicy(
            action_dim, args.state_dim, args.hidden_dim,
            args.num_diffusion_steps, args.action_chunking_size,
            point_cloud_pretrain_path=args.point_cloud_pretrain_path,
            use_state=args.use_state,
        )
        policy.to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"])
        _set_requires_grad(policy, False)
        policy.eval()
        return policy

    task_to_policy: Dict[str, DiffusionPolicy] = {}
    task_to_action_dim: Dict[str, int] = {}

    task_to_policy["main"] = _build_policy(args.action_dim, args.base_resume_ckpt)
    task_to_action_dim["main"] = args.action_dim

    if use_general:
        aux_ckpts = (
            args.aux_base_resume_ckpts
            if args.aux_base_resume_ckpts is not None
            else [args.base_resume_ckpt] * len(args.aux_human_dataset_paths)
        )
        for i, name in enumerate(dataset.aux_task_names):
            ckpt_path = aux_ckpts[i] if i < len(aux_ckpts) else args.base_resume_ckpt
            aux_dim = aux_action_dims[i] if i < len(aux_action_dims) else args.action_dim
            task_to_policy[name] = _build_policy(aux_dim, ckpt_path)
            task_to_action_dim[name] = aux_dim
    else:
        mix_ckpt_path = args.mix_base_resume_ckpt or args.base_resume_ckpt
        task_to_policy["mix"] = _build_policy(args.mix_action_dim, mix_ckpt_path)
        task_to_action_dim["mix"] = args.mix_action_dim

    def align_actions_to_dim(actions: torch.Tensor, target_dim: int) -> torch.Tensor:
        cur_dim = actions.shape[-1]
        if cur_dim == target_dim:
            return actions
        if cur_dim == 7 and target_dim == 4:
            return torch.cat([actions[..., :3], actions[..., 6:7]], dim=-1)
        if cur_dim == 4 and target_dim == 7:
            zeros = torch.zeros((*actions.shape[:-1], 3), dtype=actions.dtype, device=actions.device)
            return torch.cat([actions[..., :3], zeros, actions[..., 3:]], dim=-1)
        if cur_dim > target_dim:
            return actions[..., :target_dim]
        zeros = torch.zeros((*actions.shape[:-1], target_dim - cur_dim), dtype=actions.dtype, device=actions.device)
        return torch.cat([actions, zeros], dim=-1)

    base_main = task_to_policy["main"]
    base_mix = task_to_policy[list(task_to_policy.keys())[1]] if len(task_to_policy) > 1 else task_to_policy["main"]
    adapter = FeatureAdapter(
        base_main=base_main,
        base_mix=base_mix,
        hidden_dim=args.hidden_dim,
        residual_pretrain_path=args.residual_pretrain_path,
    ).to(device)

    optimizer = torch.optim.Adam(list(adapter.encoder.parameters()), lr=args.moe_lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.total_iters, gamma=0.9)

    tb_logdir = os.path.join("runs", args.exp_name)
    writer = SummaryWriter(tb_logdir)
    print(f"TensorBoard log dir: {tb_logdir}")

    current_focus_util = np.ones(args.moe_num_experts, dtype=np.float64) / args.moe_num_experts
    global_step = 0

    for iter_idx in tqdm(range(args.total_iters), desc="Training"):
        # GA-PER: recompute sampling priorities based on loss and expert utilization
        if args.use_per and iter_idx > 0:
            relevance_scores = np.clip(
                np.dot(expert_utilizations_buffer, (1.0 - current_focus_util)), 1e-6, None
            )
            ga_per_beta = 0.5
            sampling_priorities[:] = (loss_buffer ** args.per_alpha) * (relevance_scores ** ga_per_beta)

        sampler.set_epoch(iter_idx)
        new_batch_utils_sum = np.zeros(args.moe_num_experts)
        num_new_batch_samples = 0

        for batch in tqdm(dataloader, desc=f"Iter {iter_idx+1}", leave=False):
            task = batch['task']
            task_list: List[str] = list(task) if not isinstance(task, torch.Tensor) else [t for t in task]

            def slice_by_indices(tensor: torch.Tensor, indices: List[int]) -> torch.Tensor:
                return tensor.index_select(0, torch.tensor(indices, device=tensor.device, dtype=torch.long))

            total_loss = 0.0
            num_parts = 0
            for task_name in dict.fromkeys(task_list):
                indices = [i for i, t in enumerate(task_list) if t == task_name]
                if not indices:
                    continue
                actions_t = align_actions_to_dim(
                    slice_by_indices(batch['actions'].to(device), indices),
                    task_to_policy.get(task_name, base_main).act_dim,
                )
                pc_t = augment_pointcloud_batch(slice_by_indices(batch['pointcloud_xyzw'], indices))
                state_t = slice_by_indices(batch['goal_pos'], indices)
                if args.use_state:
                    if args.use_tcp_pose:
                        state_t = torch.cat([state_t, slice_by_indices(batch['tcp_pose'], indices)], dim=1)
                    if args.use_joint_pos:
                        state_t = torch.cat([state_t, slice_by_indices(batch['qpos'], indices)], dim=1)
                obs_t = {'state': state_t.to(device), 'pointcloud_xyzw': pc_t.to(device)}
                base = task_to_policy.get(task_name, base_main)
                per_loss, avg_expert_utilization = adapter.compute_task_loss_per_sample(base, obs_t, actions_t)
                total_loss = total_loss + per_loss.mean()
                num_parts += 1

                if args.use_per:
                    gi_tensor = batch['global_index']
                    if not torch.is_tensor(gi_tensor):
                        gi_tensor = torch.tensor(gi_tensor, dtype=torch.long)
                    avg_util_cpu = avg_expert_utilization.detach().cpu().numpy()
                    gi_sel = slice_by_indices(gi_tensor, indices)
                    for i in range(len(gi_sel)):
                        idx_global = int(gi_sel[i].item())
                        new_val = float(per_loss[i].detach().cpu().item()) + args.per_eps
                        loss_buffer[idx_global] = (
                            (1.0 - args.per_ema_beta) * loss_buffer[idx_global]
                            + args.per_ema_beta * new_val
                        )
                        expert_utilizations_buffer[idx_global] = (
                            (1.0 - args.per_ema_beta) * expert_utilizations_buffer[idx_global]
                            + args.per_ema_beta * avg_util_cpu[i]
                        )

                if task_name == "main":
                    new_batch_utils_sum += avg_expert_utilization.detach().cpu().numpy().sum(axis=0)
                    num_new_batch_samples += avg_expert_utilization.shape[0]

            loss = total_loss / max(1, num_parts)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            writer.add_scalar("train/total_loss", loss.item(), global_step)
            global_step += 1

        if num_new_batch_samples > 0:
            avg_new_batch_util = new_batch_utils_sum / num_new_batch_samples
            ema_focus_beta = 0.5
            current_focus_util = (1.0 - ema_focus_beta) * current_focus_util + ema_focus_beta * avg_new_batch_util

        if args.save_freq is not None and (iter_idx + 1) % args.save_freq == 0:
            ckpt_dir = f"./ckpts/{args.exp_name}"
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(ckpt_dir, f"feature_adapter_iter_{iter_idx+1}.pth")
            torch.save({
                "adapter_encoder_state_dict": adapter.encoder.state_dict(),
                "iter": iter_idx + 1,
                "args": vars(args),
            }, ckpt_path)
            print(f"Saved FeatureAdapter to {ckpt_path}")

    writer.close()
