# 配置文件：管理所有训练超参数和模型参数

class DiffusionPolicyConfig:
    """Diffusion Policy模型配置"""
    
    # 模型参数
    PRETRAIN_PATH = "ckpts/pointnet2.pth"
    ACTION_DIM = 4
    HORIZON = 10  # action chunking序列长度
    STATE_DIM = 6
    
    # Diffusion参数
    NUM_TRAIN_TIMESTEPS = 100
    NOISE_SCHEDULER_TYPE = "DDPM"
    BETA_SCHEDULE = "squaredcos_cap_v2"
    BETA_START = 0.0001
    BETA_END = 0.02
    PREDICTION_TYPE = "epsilon"
    DIFFUSION_STEP_EMBED_DIM = 128
    DOWN_DIMS = (512, 1024, 2048)
    KERNEL_SIZE = 5
    N_GROUPS = 8
    
    # 数据参数
    H5_FILE_PATH = "dataset/traj.h5"
    TARGET_POINTS = 1024
    USE_LEFT_CAMERA = True
    USE_RIGHT_CAMERA = True
    NORMALIZE_ACTIONS = True
    NORMALIZE_POINTCLOUD = True
    
    # 训练参数
    BATCH_SIZE = 64
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    NUM_EPOCHS = 50
    SCHEDULER_STEP_SIZE = 15
    SCHEDULER_GAMMA = 0.5
    GRADIENT_CLIP_NORM = 1.0
    
    # 保存参数
    SAVE_DIR = "diffusion_policy_ckpts"
    #BEST_MODEL_NAME = "best_diffusion_policy.pth"
    BEST_MODEL_NAME = "diffusion_policy_epoch_30.pth"
    
    # 验证和测试参数
    VAL_FREQUENCY = 10  # 每隔多少个epoch进行验证
    SAVE_FREQUENCY = 10  # 每隔多少个epoch保存检查点
    PRINT_FREQUENCY = 50  # 每隔多少个batch打印信息
    
    # 数据加载参数
    NUM_WORKERS = 2
    SHUFFLE_TRAIN = True
    SHUFFLE_VAL = False
    SHUFFLE_TEST = False

# 快速访问配置
config = DiffusionPolicyConfig() 