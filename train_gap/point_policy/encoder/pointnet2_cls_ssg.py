import torch
import torch.nn as nn
import torch.nn.functional as F
import open3d as o3d
from .pointnet2_utils import PointNetSetAbstraction, farthest_point_sample, index_points, square_distance
class get_model(nn.Module):
    def __init__(self,num_class,normal_channel=True):
        super(get_model, self).__init__()
        in_channel = 6 if normal_channel else 3
        self.normal_channel = normal_channel
        self.sa1 = PointNetSetAbstraction(npoint=512, radius=0.2, nsample=32, in_channel=in_channel, mlp=[64, 64, 128], group_all=False)
        self.sa2 = PointNetSetAbstraction(npoint=128, radius=0.4, nsample=64, in_channel=128 + 3, mlp=[128, 128, 256], group_all=False)
        self.sa3 = PointNetSetAbstraction(npoint=None, radius=None, nsample=None, in_channel=256 + 3, mlp=[256, 512, 1024], group_all=True)
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(0.4)
        self.fc3 = nn.Linear(256, num_class)

    def forward(self, xyz):
        B, _, _ = xyz.shape
        if self.normal_channel:
            norm = xyz[:, 3:, :]
            xyz = xyz[:, :3, :]
        else:
            norm = None
        l1_xyz, l1_points = self.sa1(xyz, norm)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        x = l3_points.view(B, 1024)
        # x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        # x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        # x = self.fc3(x)
        # x = F.log_softmax(x, -1)


        return x

class get_model_moe(nn.Module):
    def __init__(self,num_class,normal_channel=True):
        super(get_model_moe, self).__init__()
        in_channel = 6 if normal_channel else 3
        self.normal_channel = normal_channel
        self.sa1 = PointNetSetAbstraction(npoint=512, radius=0.2, nsample=32, in_channel=in_channel, mlp=[64, 64, 128], group_all=False)
        self.sa2 = PointNetSetAbstraction(npoint=128, radius=0.4, nsample=64, in_channel=128 + 3, mlp=[128, 128, 256], group_all=False)
        self.sa3 = PointNetSetAbstraction(npoint=None, radius=None, nsample=None, in_channel=256 + 3, mlp=[256, 512, 1024], group_all=True)
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(0.4)
        self.fc3 = nn.Linear(256, num_class)

        # per-point MoE: 使用每点的三维几何特征作为门控输入，专家对该三维特征做变换，输出作为下一层的 per-point points(norm)
        self.moe_num_experts = 3
        self.moe_gate_hidden = 64
        self.moe_expert_hidden = 32
        self.point_gate = nn.Sequential(
            nn.Linear(3, self.moe_gate_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(self.moe_gate_hidden, self.moe_num_experts)
        )
        self.point_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(3, self.moe_expert_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(self.moe_expert_hidden, 3)
            ) for _ in range(self.moe_num_experts)
        ])

        # EMA 与 GRU 门控：对组级几何摘要做指数滑动平均，并引入时序隐藏状态
        self.ema_momentum = 0.9
        self._ema_summary = None  # 形状: [B, S, 3]
        self._gate_hidden = None  # 形状: [B*S, self.moe_gate_hidden]
        self.gate_gru = nn.GRUCell(input_size=3, hidden_size=self.moe_gate_hidden)
        self.gate_out = nn.Linear(self.moe_gate_hidden, self.moe_num_experts)

    @staticmethod
    def _compute_per_point_geom_features(pc_xyz: torch.Tensor, k: int = 30) -> torch.Tensor:
        """
        计算每点三维几何特征 (planarity, linearity, corner_score)。
        输入: pc_xyz [B, 3, N]
        输出: feats [B, N, 3]
        """
        B, _, N = pc_xyz.shape
        device = pc_xyz.device
        x = pc_xyz.permute(0, 2, 1).contiguous()  # [B, N, 3]

        # pairwise 距离并取 k 近邻（包含自身）
        with torch.no_grad():
            dists = torch.cdist(x, x, p=2)  # [B, N, N]
            k_use = max(3, int(k))
            knn_dists, knn_idx = torch.topk(dists, k=k_use, dim=-1, largest=False)  # [B, N, k]

        # 聚合近邻坐标: [B, N, k, 3]
        b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, N, k_use)
        neigh = x[b_idx, knn_idx, :]  # [B, N, k, 3]

        # 中心化与协方差: [B, N, 3, 3]
        mean = neigh.mean(dim=2, keepdim=True)
        centered = neigh - mean
        cov = torch.matmul(centered.transpose(-1, -2), centered) / (float(k_use) - 1.0 + 1e-12)

        # 特征值（升序），转为降序
        evals = torch.linalg.eigvalsh(cov)  # [B, N, 3]
        evals_sorted, _ = torch.sort(evals, dim=-1, descending=True)
        l1 = torch.clamp(evals_sorted[..., 0], min=1e-12)
        l2 = torch.clamp(evals_sorted[..., 1], min=0.0)
        l3 = torch.clamp(evals_sorted[..., 2], min=0.0)

        linearity = (l1 - l2) / l1
        planarity = (l2 - l3) / l1
        corner_score = 1.0 - torch.clamp(torch.maximum(linearity, planarity), 0.0, 1.0)

        feats = torch.stack([planarity, linearity, corner_score], dim=-1)  # [B, N, 3]
        feats = torch.clamp(feats, 0.0, 1.0)
        return feats

    def forward(self, xyz):
        import os
        use_gumbel_softmax = False
        save_expert_colored_pcd = True
        save_path_prefix = "/home/wenbo_yu/ManiSkill/xwk/train_gap/point_policy/encoder/expert_colored_points"
        B, _, N = xyz.shape
        device = xyz.device
        pc_xyz = xyz[:, :3, :]
        x_coords = pc_xyz.permute(0, 2, 1).contiguous()  # [B, N, 3]

        # 1) 计算每点几何特征 [B, N, 3]
        point_feats = self._compute_per_point_geom_features(pc_xyz, k=30)

        # 2) FPS 采样得到分组中心（与 sa1 的设置保持一致）
        S = 40
        fps_idx = farthest_point_sample(x_coords, S)  # [B, S]
        centers = index_points(x_coords, fps_idx)  # [B, S, 3]

        # 3) 将每个点分配到最近的中心，得到分组归属 [B, N]
        dists = square_distance(x_coords, centers)  # [B, N, S]
        assignment = torch.argmin(dists, dim=-1)  # [B, N]

        # 4) 按组聚合特征作为门控输入 [B, S, 3]
        group_mean_feats = torch.zeros(B, S, 3, device=device, dtype=point_feats.dtype)
        for b in range(B):
            assign_b = assignment[b]  # [N]
            feats_b = point_feats[b]  # [N, 3]
            sum_b = torch.zeros(S, 3, device=device, dtype=point_feats.dtype)
            sum_b.index_add_(0, assign_b, feats_b)
            count_b = torch.bincount(assign_b, minlength=S).clamp_min(1).to(point_feats.dtype).unsqueeze(-1)
            group_mean_feats[b] = sum_b / count_b

        # 5) EMA 平滑组级摘要并用 GRUCell 做时序门控 [B, S, E]
        #    ema_summary = m * ema_prev + (1 - m) * current_summary
        if (self._ema_summary is None) or (self._ema_summary.shape != group_mean_feats.shape) or (self._ema_summary.device != device):
            ema_prev = group_mean_feats
        else:
            ema_prev = self._ema_summary

        ema_summary = self.ema_momentum * ema_prev + (1.0 - self.ema_momentum) * group_mean_feats  # [B, S, 3]
        # 持久化 EMA（不保留梯度历史，避免图跨步增长）
        self._ema_summary = ema_summary.detach()

        gate_input = ema_summary.reshape(B * S, 3)  # [B*S, 3]
        # 初始化或对齐隐藏状态形状/设备
        if (self._gate_hidden is None) or (self._gate_hidden.shape[0] != B * S) or (self._gate_hidden.device != device):
            self._gate_hidden = torch.zeros(B * S, self.moe_gate_hidden, device=device, dtype=gate_input.dtype)

        # 时序门控更新与输出 logits（跨步切断旧图以避免二次回传）
        prev_hidden = self._gate_hidden.detach()
        new_hidden = self.gate_gru(gate_input, prev_hidden)  # [B*S, H]
        gate_logits = self.gate_out(new_hidden)  # [B*S, E]
        # 仅存储用于下一步的隐藏态副本，不携带本步图
        self._gate_hidden = new_hidden.detach()
        if use_gumbel_softmax:
            gate_weights_groups = F.gumbel_softmax(gate_logits, tau=1.0, hard=True, dim=-1)  # [B*S, E]
        else:
            gate_weights_groups = F.softmax(gate_logits, dim=-1)  # [B*S, E]
        gate_weights_groups = gate_weights_groups.view(B, S, self.moe_num_experts)

        # 6) 计算所有专家对每点特征的输出 [B, E, N, 3]
        feats_flat = point_feats.reshape(B * N, 3)
        expert_outputs = []
        for expert in self.point_experts:
            expert_outputs.append(expert(feats_flat))  # [B*N, 3]
        experts_stacked = torch.stack(expert_outputs, dim=1)  # [B*N, E, 3]
        experts_stacked = experts_stacked.view(B, N, self.moe_num_experts, 3).permute(0, 2, 1, 3).contiguous()

        # 7) 将组级门控映射到每个点，并聚合专家输出
        b_idx = torch.arange(B, device=device).view(B, 1).expand(B, N)
        gate_per_point_np = gate_weights_groups[b_idx, assignment, :]  # [B, N, E]
        gate_per_point = gate_per_point_np.permute(0, 2, 1).unsqueeze(-1).contiguous()  # [B, E, N, 1]
        moe_points = torch.sum(experts_stacked * gate_per_point, dim=1)  # [B, N, 3]
        
        # ============ 可视化每个点的专家分配并以 PCD 保存 ============
        if save_expert_colored_pcd:
            # 颜色表，最多支持10个专家
            color_table = [
                [255, 0, 0],     # 红
                [0, 255, 0],     # 绿
                [0, 0, 255],     # 蓝
                [255, 255, 0],   # 黄
                [255, 0, 255],   # 品红
                [0, 255, 255],   # 青
                [128, 128, 128], # 灰
                [255, 165, 0],   # 橙
                [0, 128, 0],     # 深绿
                [128, 0, 128],   # 紫
            ]

            num_experts = 3
            assert num_experts <= len(color_table), "Too many experts for color table!"

            # 每个点选中了哪个专家
            assign_expert_idx = gate_per_point_np.argmax(dim=-1)  # [B, N]
            import open3d as o3d

            for b in range(B):
                pc_xyz_b = pc_xyz[b].permute(1, 0).cpu().numpy()   # [N, 3]
                expert_idx_b = assign_expert_idx[b].cpu().numpy()  # [N,]

                # 利用 expert_idx_b，依专家编号分配颜色
                # 参考 simple.py 的写法
                colors_b = [color_table[int(idx) % len(color_table)] for idx in expert_idx_b]
                colors_b = [[r/255.0, g/255.0, b_/255.0] for r, g, b_ in colors_b]  # 归一化

                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pc_xyz_b)
                pcd.colors = o3d.utility.Vector3dVector(colors_b)
                import time
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                fname = f"{save_path_prefix}_batch{b}_{timestamp}.pcd"
                o3d.io.write_point_cloud(fname, pcd)

        # 8) 作为 sa1 的 per-point "norm" 输入
        norm = moe_points.permute(0, 2, 1).contiguous()  # [B, 3, N]
        l1_xyz, l1_points = self.sa1(pc_xyz, norm)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        x = l3_points.view(B, 1024)

        # 返回每点门控（展平为 [B*N, E] 以保持兼容）
        return x, gate_per_point_np.reshape(B * N, self.moe_num_experts)



class get_loss(nn.Module):
    def __init__(self):
        super(get_loss, self).__init__()

    def forward(self, pred, target, trans_feat):
        total_loss = F.nll_loss(pred, target)

        return total_loss
