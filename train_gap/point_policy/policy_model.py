import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from .encoder.pointnet2_cls_ssg import get_model
from .encoder.pointnet2_cls_ssg import get_model_moe
from .diffusion import DiffusionConditionalUnet1d, _make_noise_scheduler
from typing import Optional

class PointNetFeatureEncoderMoe(nn.Module):
    def __init__(self, pretrain_path, output_dim=1024, enable_finetuning=True):
        super().__init__()
        self.model = get_model_moe(40, normal_channel=True)
        self.projection = nn.Linear(1024, output_dim) if output_dim != 1024 else nn.Identity()
        if pretrain_path is not None:
            state = torch.load(pretrain_path, weights_only=False)
            state_dict = state['adapter_encoder_state_dict'] 
            new_state_dict = {}

            prefix_to_strip = 'model.'
            prefix_len = len(prefix_to_strip)

            for k, v in state_dict.items():
                if k.startswith(prefix_to_strip):
                    name = k[prefix_len:] 
                    new_state_dict[name] = v
                else:
                    new_state_dict[k] = v
            missing, unexpected = self.model.load_state_dict(new_state_dict, strict=False)
            self.projection.load_state_dict(new_state_dict, strict=False)
            if len(missing) > 0:
                print(f"[PointNetFeatureEncoderMoe] 忽略缺失参数并使用默认初始化: {len(missing)} 项")
            if len(unexpected) > 0:
                print(f"[PointNetFeatureEncoderMoe] 忽略多余参数: {len(unexpected)} 项")

    def forward(self, point_cloud):
        """
        输入: point_cloud (B, N, 3)
        输出: 特征 (B, output_dim)
        """
        point_cloud = point_cloud.permute(0, 2, 1)  # (B, N, 3) → (B, 3, N)
        features, gate_weights = self.model(point_cloud)       # (B, 1024)
        avg_expert_utilization = torch.mean(gate_weights, dim=1)
        return self.projection(features), self.calculate_load_balancing_loss(gate_weights, alpha=1e-2), avg_expert_utilization            # (B, output_dim)

    def calculate_load_balancing_loss(self, gate_weights, alpha=1e-5):
        """
        计算MoE的负载均衡损失。即使是硬性路由，也需要这个损失来鼓励门控探索。
        
        Args:
            gate_weights (torch.Tensor): Gumbel-Softmax的输出, 形状 [Batch * NumPoints, NumExperts].
            alpha (float): 损失的缩放系数。
        """
        # 计算每个专家在整个批次中被选中的次数的比例
        load_per_expert = gate_weights.mean(dim=0)
        
        # 使用负载的方差作为损失
        loss = torch.std(load_per_expert) / torch.mean(load_per_expert)
        
        return loss * alpha

class PointNetFeatureEncoder(nn.Module):
    def __init__(self, pretrain_path, output_dim=1024, enable_finetuning=True):
        super().__init__()
        
        # 加载预训练的 PointNet++ 网络
        self.model = get_model(40, normal_channel=False)
        # 可选的投影层（如需映射到 output_dim）
        self.projection = nn.Linear(1024, output_dim) if output_dim != 1024 else nn.Identity()
        if pretrain_path is not None:
            state = torch.load(pretrain_path, weights_only=False)
            new_state_dict = {}
            if 'model_state_dict' in state:
                state_dict = state['model_state_dict']
                missing, unexpected = self.model.load_state_dict(new_state_dict, strict=False)
                self.projection.load_state_dict(state_dict, strict=False)
                if len(missing) > 0:
                    print(f"policy忽略缺失参数并使用默认初始化: {len(missing)} 项")
                if len(unexpected) > 0:
                    print(f"policy忽略多余参数: {len(unexpected)} 项")
            elif 'adapter_encoder_state_dict' in state:
                state_dict = state['adapter_encoder_state_dict']
                prefix_to_strip = 'model.'
                prefix_len = len(prefix_to_strip)

                for k, v in state_dict.items():
                    if k.startswith(prefix_to_strip):
                        name = k[prefix_len:] 
                        new_state_dict[name] = v
                    else:
                        new_state_dict[k] = v
                missing, unexpected = self.model.load_state_dict(new_state_dict, strict=False)
                self.projection.load_state_dict(state_dict, strict=False)
                if len(missing) > 0:
                    print(f"adapter忽略缺失参数并使用默认初始化: {len(missing)} 项")
                if len(unexpected) > 0:
                    print(f"adapter忽略多余参数: {len(unexpected)} 项")
        # 冻结参数（如果不微调）
        if not enable_finetuning:
            print("🔒 Freezing PointNet++")
            for p in self.model.parameters():
                p.requires_grad = False
        else:
            print("Enabling fine-tuning for PointNet++")

    def forward(self, point_cloud):
        """
        输入: point_cloud (B, N, 3)
        输出: 特征 (B, output_dim)
        """
        point_cloud = point_cloud.permute(0, 2, 1)  # (B, N, 3) → (B, 3, N)
        features = self.model(point_cloud)       # (B, 1024)
        return self.projection(features)            # (B, output_dim)

class PolicyModel(nn.Module):
    def __init__(self, pretrain_path=None, action_dim=4, horizon=10, num_train_timesteps=100):
        super(PolicyModel, self).__init__()
        
        # PointNet2 backbone for point cloud encoding
        self.model = get_model(40, normal_channel=False)
        if pretrain_path is not None:
            state = torch.load(pretrain_path, weights_only=False)
            state_dict = state['model_state_dict'] if isinstance(state, dict) and 'model_state_dict' in state else state
            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            if len(missing) > 0:
                print(f"[PolicyModel] 忽略缺失参数并使用默认初始化: {len(missing)} 项")
            if len(unexpected) > 0:
                print(f"[PolicyModel] 忽略多余参数: {len(unexpected)} 项")

        # 固化backbone参数（可选）
        # for param in self.model.parameters():
        #     param.requires_grad = False
            
        self.state_dim = 6
        self.action_dim = action_dim
        self.horizon = horizon  # action chunking的序列长度
        
        # State encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
        )
        
        # Global condition encoder (combining point cloud features and state)
        self.global_cond_dim = 1024 + 128  # pointnet features + state features
        
        # Diffusion policy head
        self.diffusion = Diffusion(
            input_dim=self.global_cond_dim,
            output_dim=action_dim,
            horizon=horizon,
            num_train_timesteps=num_train_timesteps
        )
        
    def encode_global_condition(self, point_cloud, state):
        """编码全局条件（点云特征 + 状态特征）"""
        # 编码点云 - 转换从(B, N, 3)到(B, 3, N)格式以匹配PointNet2期望
        point_cloud = point_cloud.permute(0, 2, 1)  # (B, N, 3) -> (B, 3, N)
        point_features = self.model(point_cloud)  # (B, 1024)
        
        # 编码状态
        state_features = self.state_encoder(state)  # (B, 128)
        
        # 拼接全局条件
        global_cond = torch.cat([point_features, state_features], dim=1)  # (B, 1152)
        return global_cond
        
    def forward(self, point_cloud, state, local_cond=None):
        """
        推理时使用，生成action sequence
        Args:
            point_cloud: (B, N, 3) 点云数据
            state: (B, state_dim) 状态
            local_cond: (B, hist_horizon, action_dim) 历史动作（可选）
        Returns:
            actions: (B, horizon, action_dim) 预测的动作序列
        """
        global_cond = self.encode_global_condition(point_cloud, state)
        actions = self.diffusion.generate_actions(global_cond, local_cond)
        return actions

    def loss(self, point_cloud, state, target_actions, local_cond=None):
        """
        训练时使用，计算diffusion loss
        Args:
            point_cloud: (B, N, 3) 点云数据
            state: (B, state_dim) 状态
            target_actions: (B, horizon, action_dim) 目标动作序列
            local_cond: (B, hist_horizon, action_dim) 历史动作（可选）
        Returns:
            loss: diffusion训练损失
        """
        global_cond = self.encode_global_condition(point_cloud, state)
        result = self.diffusion(global_cond, target=target_actions, local_cond=local_cond)
        return result["loss"]


class Diffusion(nn.Module):
    def __init__(
        self,
        input_dim,  # condition
        output_dim,  # action dim
        horizon, # number of steps to predict
        hist_horizon = 0, 
        noise_scheduler_type: str = "DDPM",
        num_train_timesteps: int = 100,
        beta_schedule: str = "squaredcos_cap_v2",
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        prediction_type: str = "epsilon",
        clip_sample: bool = True,
        clip_sample_range: float = 1.0,
        num_inference_steps=None,
        diffusion_step_embed_dim: int = 128,
        down_dims=(512, 1024, 2048),
        kernel_size: int = 5,
        n_groups: int = 8,
        use_film_scale_modulation: bool = True,
        do_mask_loss_for_padding: bool = False,
        **kwargs,
    ):
        """Diffusion policy head"""
        super().__init__()

        self.prediction_type = prediction_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hist_horizon = hist_horizon
        self.horizon = horizon # default as future horizon
        self.do_mask_loss_for_padding = do_mask_loss_for_padding

        self.unet = DiffusionConditionalUnet1d(
            output_dim=output_dim,
            global_cond_dim=input_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            use_film_scale_modulation=use_film_scale_modulation,
            horizon=horizon,
        )

        self.noise_scheduler = _make_noise_scheduler(
            noise_scheduler_type,
            num_train_timesteps=num_train_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            beta_schedule=beta_schedule,
            clip_sample=clip_sample,
            clip_sample_range=clip_sample_range,
            prediction_type=prediction_type,
        )

        if num_inference_steps is None:
            self.num_inference_steps = self.noise_scheduler.config.num_train_timesteps
        else:
            self.num_inference_steps = num_inference_steps

    # ========= inference  ============
    def conditional_sample(
        self,
        batch_size: int,
        global_cond: Optional[torch.Tensor] = None,
        local_cond: Optional[torch.Tensor] = None, # impainting the past trajectory
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        device = next(iter(self.parameters())).device
        dtype = next(iter(self.parameters())).dtype

        # Sample prior.
        sample = torch.randn(
            size=(batch_size, self.horizon, self.output_dim),
            dtype=dtype,
            device=device,
            generator=generator,
        )
        self.noise_scheduler.set_timesteps(self.num_inference_steps)

        for t in self.noise_scheduler.timesteps:
            # Predict model output.
            model_output = self.unet(
                sample,
                torch.full(sample.shape[:1], t, dtype=torch.long, device=sample.device),
                global_cond=global_cond,
            )
            # Compute previous sample: x_t -> x_t-1
            sample = self.noise_scheduler.step(
                model_output, t, sample, generator=generator
            ).prev_sample
        return sample

    def generate_actions(self, x, local_cond=None) -> torch.Tensor:
        """
        生成action序列
        Args:
            x: (B, cond_dim) 全局条件
            local_cond: (B, hist_horizon, action_dim) 历史动作（可选）
        Returns:
            actions: (B, horizon, action_dim) 生成的动作序列
        """
        batch_size = x.shape[0]
        # run sampling
        samples = self.conditional_sample(batch_size, global_cond=x, local_cond=local_cond)
        return samples

    def compute_loss(self, x, target, local_cond=None, **kwargs) -> torch.Tensor:
        trajectory = target

        # Forward diffusion.
        # Sample noise to add to the trajectory.
        eps = torch.randn(trajectory.shape, device=trajectory.device)
        # Sample a random noising timestep for each item in the batch.
        timesteps = torch.randint(
            low=0,
            high=self.noise_scheduler.config.num_train_timesteps,
            size=(trajectory.shape[0],),
            device=trajectory.device,
        ).long()
        # Add noise to the clean trajectories according to the noise magnitude at each timestep.
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, eps, timesteps)
            
        # Run the denoising network (that might denoise the trajectory, or attempt to predict the noise).
        pred = self.unet(noisy_trajectory, timesteps, global_cond=x)

        # Compute the loss.
        # The target is either the original trajectory, or the noise.
        if self.prediction_type == "epsilon":
            target = eps
        elif self.prediction_type == "sample":
            pass  # =target
        else:
            raise ValueError(f"Unsupported prediction type {self.prediction_type}")
        
        loss = F.mse_loss(pred, target, reduction="none")

        # Mask loss wherever the action is padded with copies (edges of the dataset trajectory).
        if (
            self.do_mask_loss_for_padding
            and ("action_is_pad" in kwargs)
            and (kwargs["action_is_pad"] is not None)
        ):
            in_episode_bound = ~kwargs["action_is_pad"]
            loss = loss * in_episode_bound.unsqueeze(-1)

        return loss.mean()

    def forward(self, x: torch.Tensor, target: Optional[torch.Tensor] = None, local_cond: Optional[torch.Tensor] = None, **kwargs):
        if target is None:
            return self.generate_actions(x, local_cond)
        
        """Run the batch through the model and compute the loss for training or validation."""
        loss = self.compute_loss(x, target=target, local_cond=local_cond)
        return {"loss": loss}
