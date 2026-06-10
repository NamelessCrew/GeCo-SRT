import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import imageio
import gymnasium as gym
import mani_skill.envs
import open3d as o3d
from dataclasses import dataclass, field
from typing import Optional, Dict, List

xwk_workspace_path = os.path.join(os.path.dirname(__file__), './point_policy')
sys.path.insert(0, os.path.abspath(xwk_workspace_path))

from point_policy.policy_model import PointNetFeatureEncoderMoe
from policy import DiffusionPolicy


def _set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    for p in module.parameters():
        p.requires_grad = requires_grad


class MoEInferenceWrapper(nn.Module):
    """
    Inference-time wrapper combining a frozen base policy with a trained residual MoE encoder.
    The final point cloud feature is: base_feat + residual_feat.
    """

    def __init__(self, base_main: DiffusionPolicy, hidden_dim: int,
                 moe_ckpt_path: Optional[str]) -> None:
        super().__init__()
        self.base = base_main
        self.base.eval()
        _set_requires_grad(self.base, False)

        self.hidden_dim = hidden_dim
        self.residual_encoder = PointNetFeatureEncoderMoe(
            pretrain_path=None, output_dim=hidden_dim, enable_finetuning=False
        )
        self.residual_encoder.eval()
        _set_requires_grad(self.residual_encoder, False)

        if moe_ckpt_path and os.path.exists(moe_ckpt_path):
            moe_state = torch.load(moe_ckpt_path, map_location='cpu', weights_only=False)
            if isinstance(moe_state, dict) and 'adapter_encoder_state_dict' in moe_state:
                self.residual_encoder.load_state_dict(moe_state['adapter_encoder_state_dict'], strict=False)
            print(f"Loaded residual encoder from {moe_ckpt_path}")

        self.action_buffer: List[np.ndarray] = []
        self.action_step: int = 0

    @torch.no_grad()
    def _compute_global_cond(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        pc_xyz = obs['pointcloud_xyzw'][..., :3]
        base_feat = self.base.pointcloud_encoder(pc_xyz)
        residual_feat, _, _ = self.residual_encoder(pc_xyz)
        pc_feat = base_feat + residual_feat
        state_feat = self.base.state_encoder(obs['state'])
        return torch.cat([state_feat, pc_feat], dim=1)

    @torch.no_grad()
    def get_action_chunk(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        B = obs['pointcloud_xyzw'].shape[0]
        device = obs['pointcloud_xyzw'].device
        obs_cond = self._compute_global_cond(obs)
        noisy_action_seq = torch.randn((B, self.base.action_chunking_size, self.base.act_dim), device=device)
        for k in self.base.noise_scheduler.timesteps:
            noise_pred = self.base.noise_pred_net(sample=noisy_action_seq, timestep=k, global_cond=obs_cond)
            noisy_action_seq = self.base.noise_scheduler.step(
                model_output=noise_pred, timestep=k, sample=noisy_action_seq
            ).prev_sample
        return noisy_action_seq[:, :self.base.action_chunking_size]

    @torch.no_grad()
    def get_single_action(self, obs: Dict[str, torch.Tensor]) -> np.ndarray:
        if len(self.action_buffer) == 0 or self.action_step >= len(self.action_buffer):
            action_chunk = self.get_action_chunk(obs)
            self.action_buffer = action_chunk.squeeze(0).cpu().numpy()
            self.action_step = 0
        current_action = self.action_buffer[self.action_step]
        self.action_step += 1
        return current_action

    def reset_action_buffer(self) -> None:
        self.action_buffer = []
        self.action_step = 0


@dataclass
class Args:
    exp_name: Optional[str] = "eval_residual_moe"
    seed: int = 1
    cuda: bool = True

    # env
    env_id: str = "PickCube-v1"
    control_mode: str = "pd_ee_delta_pose"
    obs_mode: str = "pointcloud"
    max_episode_steps: int = 150
    num_eval_episodes: int = 35
    video_fps: int = 20

    # policy dims
    action_chunking_size: int = 8
    action_dim: int = 7
    state_dim: int = 3
    hidden_dim: int = 128
    num_diffusion_steps: int = 10

    # state switches
    use_state: bool = False
    use_tcp_pose: bool = False
    use_qpos: bool = False

    # checkpoint paths
    base_resume_ckpt: str = "path/to/base_policy/policy_iter_N.pth"
    point_cloud_pretrain_path: str = "./point_policy/ckpts/pointnet2.pth"
    moe_ckpt_path: Optional[str] = None
    """path to trained feature_adapter_iter_N.pth"""

    # output
    save_video: bool = True


def preprocess_pointcloud(pointcloud_xyzw):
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


def preprocess_observation_for_agent(obs, args, device):
    pointcloud_xyzw = obs["pointcloud"]["xyzw"]
    if hasattr(pointcloud_xyzw, 'cpu'):
        pointcloud_xyzw = pointcloud_xyzw.cpu().numpy()
    if pointcloud_xyzw.ndim == 3:
        pointcloud_xyzw = pointcloud_xyzw[0]

    def to_1d_numpy(x):
        if hasattr(x, 'cpu'):
            x = x.cpu().numpy()
        return np.array(x).flatten()

    qpos_1d = to_1d_numpy(obs["agent"]["qpos"][0, :7])
    goal_pos_1d = to_1d_numpy(obs["extra"].get("goal_pos", np.zeros(3)))
    tcp_pose_1d = to_1d_numpy(obs["extra"]["tcp_pose"])

    # crop point cloud around TCP workspace
    tcp_x = tcp_pose_1d[0] - 0.1
    tcp_z = tcp_pose_1d[2] + 0.25
    mask = (pointcloud_xyzw[..., 0] >= tcp_x) & (pointcloud_xyzw[..., 2] <= tcp_z)
    pointcloud_xyzw = pointcloud_xyzw[mask]
    pointcloud_xyzw = preprocess_pointcloud(pointcloud_xyzw)

    processed_pc = torch.tensor(pointcloud_xyzw, dtype=torch.float32).unsqueeze(0).to(device)

    state_vector = goal_pos_1d.astype(np.float32)
    if args.use_state:
        if args.use_tcp_pose:
            state_vector = np.concatenate([goal_pos_1d, tcp_pose_1d]).astype(np.float32)
        if args.use_qpos:
            state_vector = np.concatenate([state_vector, qpos_1d]).astype(np.float32)
    state_vector = torch.tensor(state_vector, dtype=torch.float32).unsqueeze(0).to(device)
    return processed_pc, state_vector


def process_frame_for_video(frame):
    if hasattr(frame, 'cpu'):
        frame = frame.cpu().numpy()
    else:
        frame = np.array(frame)
    if frame.ndim == 4:
        frame = frame[0]
    if frame.shape[-1] == 4:
        frame = frame[:, :, :3]
    if frame.dtype != np.uint8:
        if frame.max() <= 1.0:
            frame = (frame * 255).astype(np.uint8)
        else:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame


if __name__ == "__main__":
    import tyro

    args = tyro.cli(Args)
    args.exp_name += str(int(time.time()))

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    if args.use_state:
        if args.use_tcp_pose:
            args.state_dim += 7
        if args.use_qpos:
            args.state_dim += 7

    base_policy = DiffusionPolicy(
        args.action_dim, args.state_dim, args.hidden_dim,
        args.num_diffusion_steps, args.action_chunking_size,
        point_cloud_pretrain_path=args.point_cloud_pretrain_path,
        use_state=args.use_state,
    )
    base_policy.to(device)
    if not os.path.exists(args.base_resume_ckpt):
        raise FileNotFoundError(f"Base ckpt not found: {args.base_resume_ckpt}")
    base_state = torch.load(args.base_resume_ckpt, map_location=device, weights_only=False)
    base_policy.load_state_dict(base_state["model_state_dict"])
    _set_requires_grad(base_policy, False)
    base_policy.eval()

    wrapper = MoEInferenceWrapper(
        base_main=base_policy,
        hidden_dim=args.hidden_dim,
        moe_ckpt_path=args.moe_ckpt_path,
    ).to(device)
    wrapper.eval()

    env = gym.make(
        args.env_id,
        control_mode=args.control_mode,
        obs_mode=args.obs_mode,
        render_mode="rgb_array",
        max_episode_steps=args.max_episode_steps,
    )

    video_dir = f"runs/{args.exp_name}/videos"
    os.makedirs(video_dir, exist_ok=True)

    success_count = 0
    total_rewards: List[float] = []

    for episode in range(args.num_eval_episodes):
        obs, _ = env.reset()
        frames: List[np.ndarray] = []
        done = False
        step_count = 0
        total_reward = 0.0
        episode_success = False
        wrapper.reset_action_buffer()

        while not done and step_count < args.max_episode_steps:
            frame = env.render()
            if args.save_video:
                frames.append(process_frame_for_video(frame))

            processed_pc, state_vector = preprocess_observation_for_agent(obs, args, device)
            obs_seq = {"state": state_vector, "pointcloud_xyzw": processed_pc}
            with torch.no_grad():
                current_action = wrapper.get_single_action(obs_seq)

            obs, reward, terminated, truncated, info = env.step(current_action)

            if hasattr(reward, 'item'):
                reward = reward.item()
            total_reward += float(reward)
            done = terminated or truncated
            step_count += 1

            success = info.get("success", False)
            if hasattr(success, 'item'):
                success = success.item()
            if success:
                episode_success = True

        if episode_success:
            success_count += 1
        total_rewards.append(total_reward)

        if args.save_video and frames:
            video_path = os.path.join(video_dir, f"ep_{episode+1}.mp4")
            try:
                imageio.mimsave(video_path, frames, fps=args.video_fps)
                print(f"Saved video: {video_path} ({len(frames)} frames)")
            except Exception as e:
                print(f"Failed to save video {video_path}: {e}")

        print(f"Episode {episode+1}: Steps={step_count}, Reward={total_reward:.3f}, Success={episode_success}")

    env.close()
    success_rate = success_count / max(1, args.num_eval_episodes)
    avg_reward = float(np.mean(total_rewards)) if total_rewards else 0.0
    print(f"\nEvaluation Results: Success Rate={success_rate:.3f}, Avg Reward={avg_reward:.3f}")
