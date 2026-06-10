# GeCo-SRT: Geometry-aware Continual Adaptation for Cross-Task Sim-to-Real Transfer

[**CVPR 2026**](https://cvpr.thecvf.com/) | [**Paper**](https://arxiv.org/abs/2602.20871)

> **Geometry-aware Continual Adaptation for Cross-Task Sim-to-Real Transfer**

This repository contains the official implementation of **GeCo-SRT**, a geometry-aware continual adaptation framework for cross-task sim-to-real transfer in robotic manipulation.

## Overview

GeCo-SRT bridges the simulation-to-real gap by learning a lightweight residual MoE encoder on top of a frozen simulation-trained base policy. At inference time, the point cloud feature is:

```
pc_feature = base_feat + residual_feat
```

where `base_feat` comes from the frozen base policy encoder and `residual_feat` from the trained Geo-MoE adapter.

## Pipeline

The full sim-to-real pipeline consists of five stages. This repository provides code for **Stage 1** and **Stage 4**; the remaining stages are described for completeness.

| Stage | Description | Code in this repo |
|-------|-------------|-------------------|
| **1. Train Base Policy** | Train a diffusion policy on simulation expert demonstrations | `train_policy/` |
| **2. Deploy Base Policy** | Deploy the base policy on the real robot to observe sim-to-real gap | — |
| **3. Collect Human Data** | Human operator corrects the robot during execution; trajectories are saved as files | — |
| **4. Train Geo-MoE** | Mixed training of the residual MoE encoder on human correction data + simulation data | `train_gap/` |
| **5. Deploy Geo-MoE** | Deploy the adapted policy (base policy + residual MoE encoder) on the real robot | — |

## Repository Structure

```
GeCo-SRT/
├── train_policy/               # Stage 1: Train base diffusion policy
│   ├── train.py
│   ├── eval.py
│   ├── policy.py
│   ├── state_encoder.py
│   ├── robotic_dataset.py
│   ├── diffusion_policy/
│   ├── point_policy/
│   └── scripts/train_policy.sh
│
└── train_gap/                  # Stage 4: Train Geo-MoE encoder
    ├── train_residual_moe_gaper.py
    ├── eval_residual_moe.py
    ├── policy.py / state_encoder.py
    ├── human_dataset.py
    ├── robotic_dataset.py
    ├── mixed_dataset.py
    ├── multi_task_mixed_dataset.py
    ├── sampler.py
    ├── pointcloud_simple.py
    ├── diffusion_policy/
    ├── point_policy/
    └── scripts/train_gap.sh
```

## Installation

### 1. Create a Python environment

We recommend Python 3.9+ with a virtual environment or conda:

```bash
conda create -n geco-srt python=3.9 -y
conda activate geco-srt
# or: python -m venv .venv && source .venv/bin/activate
```

### 2. Install PyTorch

Install a PyTorch build compatible with your CUDA version:

```bash
pip install torch torchvision
```

### 3. Install ManiSkill

> **Environment Note:** This repository and its sim-to-real pipeline were developed and tested on **Ubuntu 20.04** with **CUDA 12.2**. We specifically used ManiSkill version **3.0.0b21**. We highly recommend matching these specifications for the best compatibility.

ManiSkill is required for simulation evaluation (`eval.py`, `eval_residual_moe.py`). Install it **before** the GeCo-SRT dependencies.

**From source:**

```bash
git clone [https://github.com/haosulab/ManiSkill.git](https://github.com/haosulab/ManiSkill.git)
cd ManiSkill
git checkout v3.0.0b21  # Optional: checkout the specific tested version
pip install -e .
```

**From PyPI:**

```bash
pip install --upgrade mani_skill
```

ManiSkill will install core dependencies including `sapien`, `gymnasium`, `trimesh`, `transforms3d`, `mplib`, and `scipy`.

For rendering during evaluation, set up **Vulkan** following the [ManiSkill installation guide](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html#vulkan).

Verify:

```bash
python -c "import mani_skill.envs; print('ManiSkill OK')"
```

### 4. Install GeCo-SRT dependencies

From the repository root:

```bash
pip install -r requirements.txt
```

> **Note:** `requirements.txt` pins `numpy<2.0.0` and `gymnasium==0.29.1` for ManiSkill compatibility. Install ManiSkill first if you encounter version conflicts.

## Data Format

### Simulation demonstrations (`.h5`)

Generated with ManiSkill. Each trajectory `traj_N` contains:
- `actions`: `(T, action_dim)`
- `obs/agent/qpos`: `(T, 9)`
- `obs/extra/tcp_pose`: `(T, 7)`
- `obs/extra/goal_pos`: `(T, 3)`
- `obs/pointcloud/xyzw`: `(T, N_pts, 4)`

### Human correction trajectories (`.pt`)

Each `.pt` file is a list of step dicts, where each dict contains:
- `action`: `(action_dim,)` — delta EEF pose + gripper
- `obs_seq`: dict with keys `state` `(17,)` and `pointcloud_xyzw` `(N_pts, 4)`
- `flag`: `int` — 1 if human is correcting, 0 otherwise

`state` layout: `[goal_pos(3), tcp_pose(7), qpos(7)]`

## Usage

### Stage 1: Train Base Policy (Simulation)

```bash
cd train_policy

python train.py \
    --exp_name "stack_cube_base" \
    --dataset_path "path/to/StackCube-v1/demo.h5" \
    --action_dim 4 \
    --total_iters 3000 \
    --batch_size 128

# Optional: evaluate in simulation
python eval.py \
    --env_id "StackCube-v1" \
    --action_dim 4 \
    --ckpt_path "./ckpts/stack_cube_base_TIMESTAMP/policy_iter_6.pth" \
    --num_eval_episodes 50
```

See `scripts/train_policy.sh` for more examples.

### Stage 2: Deploy Base Policy (Real Robot)

Deploy the trained base policy checkpoint on your real robot platform. This stage is not included in this repository.

### Stage 3: Collect Human Correction Data (Real Robot)

With the base policy running on the real robot, a human operator intervenes when the policy fails. Correction trajectories are saved as `.pt` files following the format above. This stage is not included in this repository.

### Stage 4: Train Geo-MoE (Mixed Training)

```bash
cd train_gap

python train_residual_moe_gaper.py \
    --exp_name "geco_stack_to_real" \
    --main_human_dataset_path "path/to/human_traj_dir" \
    --main_robotic_dataset_path "path/to/StackCube-v1/demo.h5" \
    --base_resume_ckpt "path/to/base_policy/policy_iter_N.pth" \
    --action_dim 4 \
    --mix_in_ratio 0.05 \
    --total_iters 3000

# Optional: evaluate in simulation
python eval_residual_moe.py \
    --env_id "StackCube-v1" \
    --action_dim 4 \
    --base_resume_ckpt "path/to/base_policy/policy_iter_N.pth" \
    --moe_ckpt_path "./ckpts/geco_stack_to_real_TIMESTAMP/feature_adapter_iter_75.pth"
```

For multi-task continual learning, see `scripts/train_gap.sh`.

### Stage 5: Deploy Geo-MoE (Real Robot)

Deploy the adapted policy (frozen base policy + trained Geo-MoE encoder) on the real robot. This stage is not included in this repository.

## Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `action_dim` | 7 | 7 for `pd_ee_delta_pose`, 4 for `pd_ee_delta_pos` |
| `action_chunking_size` | 8 | Action prediction horizon |
| `mix_in_ratio` | 0.1 | Fraction of old-task data mixed in per batch |
| `moe_num_experts` | 3 | Number of MoE experts |
| `use_per` | True | Enable Geometry-Aware Prioritized Experience Replay |
| `correct_ratio` | 0.05 | Fraction of simulation samples in batch |
| `interaction_ratio` | 0.95 | Fraction of human correction samples in batch |

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@misc{yu2026gecosrtgeometryawarecontinualadaptation,
      title={GeCo-SRT: Geometry-aware Continual Adaptation for Robotic Cross-Task Sim-to-Real Transfer}, 
      author={Wenbo Yu and Wenke Xia and Weitao Zhang and Di Hu},
      year={2026},
      eprint={2602.20871},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2602.20871}, 
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

For questions and feedback, please open an issue or contact universalmariner@bjfu.edu.cn.
