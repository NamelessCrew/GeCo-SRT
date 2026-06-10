import tyro
import os
import sys
import time
import numpy as np
import torch
from dataclasses import dataclass
from typing import Optional
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

xwk_workspace_path = os.path.join(os.path.dirname(__file__), './point_policy')
sys.path.insert(0, os.path.abspath(xwk_workspace_path))

from state_encoder import StateEncoder
from point_policy.policy_model import PolicyModel, PointNetFeatureEncoder
from robotic_dataset import RoboticDataset
from policy import DiffusionPolicy


@dataclass
class Args:
    exp_name: Optional[str] = "base_policy"
    """experiment name"""
    seed: int = 1
    cuda: bool = True

    # data
    dataset_path: str = "path/to/your/demo.h5"
    """path to the HDF5 demonstration file"""
    num_demos: Optional[int] = None
    point_cloud_pretrain_path: str = "./point_policy/ckpts/pointnet2.pth"
    """path to pretrained PointNet++ weights"""

    # training
    total_iters: int = 3000
    batch_size: int = 128
    lr: float = 3e-4
    save_freq: Optional[int] = 2
    """save checkpoint every N iterations"""

    # policy architecture
    action_chunking_size: int = 8
    """action prediction horizon"""
    state_dim: int = 3
    action_dim: int = 7
    """7 for pd_ee_delta_pose, 4 for pd_ee_delta_pos"""
    hidden_dim: int = 128
    num_diffusion_steps: int = 10

    # state conditioning (off by default)
    use_state: bool = False
    use_tcp_pose: bool = False
    use_joint_pos: bool = False

    # misc
    num_dataload_workers: int = 0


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
            jitter = torch.clamp(torch.randn((N, 3), device=device) * jitter_std, -jitter_clip, jitter_clip)
            pc[i][jitter_mask] += jitter[jitter_mask]
    return pc


if __name__ == "__main__":
    args = tyro.cli(Args)
    args.exp_name += str(int(time.time()))

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    dataset = RoboticDataset(args.dataset_path, args.action_chunking_size)
    train_dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_dataload_workers,
        drop_last=True,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=False,
    )

    if args.use_state:
        if args.use_tcp_pose:
            args.state_dim += 7
        if args.use_joint_pos:
            args.state_dim += 7

    policy = DiffusionPolicy(
        args.action_dim, args.state_dim, args.hidden_dim,
        args.num_diffusion_steps, args.action_chunking_size,
        point_cloud_pretrain_path=args.point_cloud_pretrain_path,
        use_state=args.use_state,
    )
    policy.to(device)

    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.total_iters, gamma=0.9)

    tb_logdir = os.path.join("runs", args.exp_name)
    writer = SummaryWriter(tb_logdir)
    print(f"TensorBoard log dir: {tb_logdir}")

    global_step = 0

    for iter_idx in tqdm(range(args.total_iters), desc="Training"):
        for batch in tqdm(train_dataloader, desc=f"Iter {iter_idx+1}", leave=False):
            actions = batch['actions'].to(device)
            goal_pos = batch['goal_pos']
            tcp_pose = batch['tcp_pose']
            joint_pos = batch['qpos']
            pointcloud_xyzw = batch['pointcloud_xyzw']
            pointcloud_xyzw = augment_pointcloud_batch(pointcloud_xyzw)

            init_state = goal_pos
            if args.use_state:
                if args.use_tcp_pose:
                    init_state = torch.cat([init_state, tcp_pose], dim=1)
                if args.use_joint_pos:
                    init_state = torch.cat([init_state, joint_pos], dim=1)

            input_obs = {
                "state": init_state.to(device),
                "pointcloud_xyzw": pointcloud_xyzw.to(device),
            }

            loss = policy.compute_loss(input_obs, actions)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            writer.add_scalar("train/loss", loss.item(), global_step)
            global_step += 1
            print(f"loss: {loss.item():.6f}")

        if args.save_freq is not None and (iter_idx + 1) % args.save_freq == 0:
            ckpt_dir = f"./ckpts/{args.exp_name}"
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(ckpt_dir, f"policy_iter_{iter_idx+1}.pth")
            torch.save({
                "model_state_dict": policy.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "iter": iter_idx + 1,
                "args": vars(args),
            }, ckpt_path)
            print(f"Saved checkpoint to {ckpt_path}")

    writer.close()
