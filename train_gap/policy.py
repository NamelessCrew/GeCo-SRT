import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys

from state_encoder import StateEncoder
from point_policy.policy_model import PolicyModel, PointNetFeatureEncoder

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusion_policy.conditional_unet1d import ConditionalUnet1D

xwk_workspace_path = os.path.join(os.path.dirname(__file__), './point_policy')
sys.path.insert(0, os.path.abspath(xwk_workspace_path))


class DiffusionPolicy(nn.Module):
    def __init__(self, action_dim, state_dim, hidden_dim, num_diffusion_steps,
                 action_chunking_size, point_cloud_pretrain_path=None, use_state=None):
        super().__init__()
        self.act_dim = action_dim
        self.use_state = use_state
        self.state_encoder = StateEncoder(state_dim, 128, 64)
        self.pointcloud_encoder = PointNetFeatureEncoder(
            pretrain_path=point_cloud_pretrain_path, output_dim=hidden_dim
        )
        global_cond_dim = 64 + hidden_dim
        self.noise_pred_net = ConditionalUnet1D(
            input_dim=self.act_dim,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=64,
            down_dims=[64, 128, 256],
            n_groups=8,
        )

        self.action_chunking_size = action_chunking_size
        self.pred_horizon = action_chunking_size
        self.num_diffusion_iters = num_diffusion_steps
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.num_diffusion_iters,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )

        self.action_buffer = []
        self.action_step = 0

    def encode_obs(self, obs_seq, eval_mode=False):
        pointcloud_xyzw = obs_seq['pointcloud_xyzw']
        pointcloud_embedding = self.pointcloud_encoder(pointcloud_xyzw)
        state = obs_seq['state']
        state_embedding = self.state_encoder(state)
        global_cond = torch.cat([state_embedding, pointcloud_embedding], dim=1)
        return global_cond

    def compute_loss(self, obs_seq, action_seq):
        B = obs_seq['pointcloud_xyzw'].shape[0]
        obs_cond = self.encode_obs(obs_seq, eval_mode=False)
        noise = torch.randn((B, self.action_chunking_size, self.act_dim), device=obs_cond.device)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (B,),
            device=obs_cond.device
        ).long()
        noisy_action_seq = self.noise_scheduler.add_noise(action_seq, noise, timesteps)
        noise_pred = self.noise_pred_net(noisy_action_seq, timesteps, global_cond=obs_cond)
        return F.mse_loss(noise_pred, noise)

    def get_action(self, obs_seq):
        B = obs_seq['pointcloud_xyzw'].shape[0]
        with torch.no_grad():
            obs_cond = self.encode_obs(obs_seq, eval_mode=True)
            noisy_action_seq = torch.randn(
                (B, self.pred_horizon, self.act_dim),
                device=obs_seq['pointcloud_xyzw'].device
            )
            for k in self.noise_scheduler.timesteps:
                noise_pred = self.noise_pred_net(
                    sample=noisy_action_seq,
                    timestep=k,
                    global_cond=obs_cond,
                )
                noisy_action_seq = self.noise_scheduler.step(
                    model_output=noise_pred,
                    timestep=k,
                    sample=noisy_action_seq,
                ).prev_sample
        chunked_actions = noisy_action_seq[:, :self.action_chunking_size]
        return chunked_actions

    def get_single_action(self, obs_seq):
        if len(self.action_buffer) == 0 or self.action_step >= len(self.action_buffer):
            action_chunk = self.get_action(obs_seq)
            self.action_buffer = action_chunk.squeeze(0).cpu().numpy()
            self.action_step = 0
        current_action = self.action_buffer[self.action_step]
        self.action_step += 1
        return current_action

    def reset_action_buffer(self):
        self.action_buffer = []
        self.action_step = 0
