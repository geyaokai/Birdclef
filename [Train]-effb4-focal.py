# -*- coding: utf-8 -*-
"""
训练脚本 for BirdCLEF 2025 - EfficientNet B4

基于预计算的多批次梅尔频谱图进行训练。
数据存储在 HDF5 文件中 (例如: /kaggle/input/your-data/all_spectrograms.h5)
使用 Focal Loss 和 可选的 U-Net 去噪。
"""
"""
输出什么时候保存？ (与 B0 版本相同逻辑)

1.  **最新检查点 (`..._latest.pth`)**:
    *   **何时保存**: 在 **每个 Epoch 结束时** 都会保存或更新一次。
    *   **保存内容**: 完整检查点 (模型、优化器、调度器、epoch、AUC)。
    *   **目的**: **断点续练**。
    *   **文件名**: 例如 `efficientnet_b4_fold0_latest.pth`。

2.  **最佳模型 (`..._best.pth`)**:
    *   **何时保存**: 当**当前 Epoch 验证集 AUC 高于 此 Fold 之前的最佳 AUC 时**保存。
    *   **保存内容**: 默认只保存模型权重 (`model.state_dict()`)。
    *   **目的**: 保存**验证集表现最好**的模型。
    *   **文件名**: 例如 `efficientnet_b4_fold0_best.pth`。
"""
import os
import random
import gc
import time
import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import Dataset, DataLoader
import timm
from tqdm.auto import tqdm
import warnings
import cv2
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
# Only import TensorFlow if U-Net is used and TF is installed
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("警告：TensorFlow 未安装或无法导入。U-Net 去噪功能将不可用。")


warnings.filterwarnings("ignore")


# --- TensorFlow GPU 配置 (如果可用) ---
if TF_AVAILABLE:
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            # 设置内存增长，避免 TensorFlow 独占所有 GPU 内存
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"为 {len(gpus)} 个 GPU 启用 TensorFlow 内存增长。")
        except RuntimeError as e:
            # Memory growth must be set before GPUs have been initialized
            print(f"设置 TensorFlow 内存增长时出错: {e}")
    else:
        print("未找到 GPU，TensorFlow 将使用 CPU (如果已安装)。")
# --- 结束 TensorFlow GPU 配置 ---


# --- 配置 (CFG) ---
class CFG:
    # 基本设置
    seed = 42
    debug = False  # 是否开启 Debug 模式 (少量数据, 短 epoch)
    print_freq = 100  # 打印频率
    num_workers = 4  # DataLoader 使用的进程数 (根据系统调整)

    # 路径设置
    OUTPUT_DIR = "kaggle/working/"  # 模型和日志输出目录
    train_csv = "kaggle/myinput/birdclef-2025/train.csv"  # 训练标签 CSV 文件
    taxonomy_csv = "kaggle/myinput/birdclef-2025/taxonomy.csv"  # 物种分类 CSV 文件
    INPUT_SPEC_DIR = "kaggle/myinput/birdmap/"  # <--- 修改：HDF5 文件所在目录
    HDF5_FILENAME = "all_spectrograms.h5"  # <--- 修改：HDF5 文件名

    # 模型设置
    model_name = "efficientnet_b4"  # <--- 修改: 使用 EfficientNet B4
    pretrained = True  # 是否加载 timm 提供的预训练权重
    in_channels = 1  # 输入通道数 (灰度梅尔频谱图为 1)
    num_classes = 182  # 目标类别数 (后面会根据 taxonomy.csv 动态确定)

    # 数据集设置 (因为是预计算好的，所以不需要音频处理参数)
    TARGET_SHAPE = (256, 256)  # 预计算频谱图的目标形状 (需要与预计算时一致)
                               # 注意: EffNetB4 通常使用 380x380 输入, 但我们使用预计算的 256x256

    # 训练设置
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = 10  # 训练轮数
    # !!! 重要: EffNetB4 需要更多内存，大幅减小 Batch Size !!!
    batch_size = 32 # <--- 修改: 大幅减小 Batch Size (例如 32, 16, 甚至 8, 取决于 GPU)
    criterion = "FocalLoss"  # 使用 Focal Loss
    focal_loss_gamma = 2.0  # Focal Loss 的 gamma 参数
    focal_loss_alpha = 0.25 # Focal Loss 的 alpha 参数 (-1 表示禁用)

    # 断点续练设置
    resume_training = True  # 是否尝试从检查点恢复训练
    checkpoint_filename = "{model_name}_fold{fold}_latest.pth" # <--- 文件名格式保持一致, 但会用 b4

    # 交叉验证设置
    n_fold = 5  # 交叉验证折数
    selected_folds = [0]  # 选择训练的折数 (例如 [0, 1, 2, 3, 4] 训练所有折)

    # 优化器设置
    optimizer = "AdamW"
    lr = 1e-3       # B4 可能需要更小的 LR, 但可以先尝试 1e-3
    weight_decay = 1e-5

    # 学习率调度器设置
    scheduler = "CosineAnnealingLR"
    min_lr = 1e-6
    T_max = epochs

    # 数据增强设置 (在 Dataset 中实现)
    aug_prob = 0.5  # 应用频谱图增强的概率
    mixup_alpha = 0.0 # Mixup 参数 (0 表示不使用 Mixup，B4训练较慢，先禁用)

    # --- U-Net 模型路径 (如果使用) ---
    use_unet_denoiser = True # <--- 设置为 False 可禁用 U-Net
    unet_model_path = "unet_denoiser_best_model.h5" # <--- 修改为你的 U-Net 模型路径

    def update_debug_settings(self):
        """如果 debug=True, 则减少 epochs 和 folds"""
        if self.debug:
            self.epochs = 2
            self.selected_folds = [0]
            self.batch_size = max(4, self.batch_size // 4) # Debug 时进一步减小 batch size
            print(f"Debug 模式: epochs={self.epochs}, folds={self.selected_folds}, batch_size={self.batch_size}")


# --- 工具函数 (与 B0 版本相同) ---
def set_seed(seed=42):
    """设置随机种子以保证可复现性"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # CUDNN 设置可能会影响速度，但在需要严格复现时开启
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False


def calculate_auc(targets, outputs):
    """计算多标签分类的平均 AUC"""
    num_classes = targets.shape[1]
    aucs = []
    probs = 1 / (1 + np.exp(-outputs)) # Sigmoid

    for i in range(num_classes):
        if np.sum(targets[:, i]) > 0 and np.sum(1 - targets[:, i]) > 0:
            try:
                class_auc = roc_auc_score(targets[:, i], probs[:, i])
                aucs.append(class_auc)
            except ValueError:
                 pass # Skip if only one class present for this label
    return np.mean(aucs) if aucs else 0.0


# --- FocalLoss 类定义 (与 B0 版本相同) ---
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super(FocalLoss, self).__init__()
        if not (alpha >= 0 or alpha == -1):
            raise ValueError("alpha must be >= 0 or -1 (to disable).")
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt = torch.exp(-BCE_loss)
        F_loss = (1 - pt) ** self.gamma * BCE_loss

        if self.alpha >= 0:
            alpha_t = torch.where(targets > 0.5, self.alpha, 1 - self.alpha)
            F_loss = alpha_t * F_loss

        if self.reduction == "mean":
            return torch.mean(F_loss)
        elif self.reduction == "sum":
            return torch.sum(F_loss)
        else: # 'none'
            return F_loss

# --- HDF5 索引构建函数 (与 B0 版本相同) ---
def build_sample_index(hdf5_path):
    """打开 HDF5 文件，读取所有顶层 keys。"""
    available_keys = []
    print(f"正在从 HDF5 文件建立样本索引: {hdf5_path}...")
    try:
        with h5py.File(hdf5_path, "r") as f:
            available_keys = list(f.keys())
        print(f"从 HDF5 文件成功读取 {len(available_keys)} 个 keys。")
    except Exception as e:
        print(f"读取 HDF5 文件 {hdf5_path} 时出错: {e}")
        raise
    return available_keys


# --- 数据集类 (BirdCLEFDatasetFromBatches) (逻辑与 B0 版本相同, U-Net 调用可选) ---
class BirdCLEFDatasetFromBatches(Dataset):
    def __init__(
        self,
        df,
        cfg,
        mode="train",
        hdf5_path=None,
        available_keys=None,
        unet_model=None, # Can be None if use_unet_denoiser is False
    ):
        self.df = df.copy()
        self.cfg = cfg
        self.mode = mode
        self.hdf5_path = hdf5_path
        self.available_keys = set(available_keys) if available_keys is not None else set()
        self.unet_model = unet_model
        self.use_unet = cfg.use_unet_denoiser and self.unet_model is not None

        if self.use_unet and self.unet_model is None:
             print("警告: 配置要求使用 U-Net 但模型未提供，将禁用 U-Net。")
             self.use_unet = False
        elif cfg.use_unet_denoiser and not TF_AVAILABLE:
            print("警告: 配置要求使用 U-Net 但 TensorFlow 不可用，将禁用 U-Net。")
            self.use_unet = False


        taxonomy_df = pd.read_csv(self.cfg.taxonomy_csv)
        self.species_ids = taxonomy_df["primary_label"].tolist()
        self.num_classes = len(self.species_ids)
        self.label_to_idx = {label: idx for idx, label in enumerate(self.species_ids)}

        self._filter_df_by_keys()

        if "samplename" not in self.df.columns:
            raise ValueError("错误: DataFrame (过滤后) 必须包含 'samplename' 列！")

        if cfg.debug and mode == "train":
            sample_size = min(1000, len(self.df)) # Limit debug samples
            self.df = self.df.sample(sample_size, random_state=cfg.seed).reset_index(drop=True)
            print(f"Debug模式：使用 {len(self.df)} 个训练样本")

    def _filter_df_by_keys(self, key_column="samplename"):
        """使用 HDF5 文件中的可用 keys 过滤 DataFrame。"""
        original_len = len(self.df)
        if key_column in self.df.columns:
            self.df = self.df[self.df[key_column].isin(self.available_keys)].reset_index(drop=True)
            filtered_len = len(self.df)
            if filtered_len < original_len:
                print(f"过滤完成: 移除 {original_len - filtered_len} 个 HDF5 中无 key 的样本。剩余 {filtered_len} 个。")
            if filtered_len == 0: print("警告: 过滤后数据集为空！检查 key 匹配。")
        else:
            print(f"警告: DataFrame 缺少列 '{key_column}'。跳过基于 HDF5 keys 的过滤。")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        samplename = row["samplename"]
        spec = None

        # --- Load Spectrogram ---
        if samplename in self.available_keys:
            try:
                with h5py.File(self.hdf5_path, "r") as hf:
                    if samplename in hf:
                        spec = hf[samplename][:] # Read NumPy array
                    else:
                        print(f"严重警告: key '{samplename}' 在 keys 列表但不在 HDF5 文件内！返回零。")
                        spec = np.zeros(self.cfg.TARGET_SHAPE, dtype=np.float32)
            except Exception as e:
                print(f"读取 HDF5 样本 {samplename} 时出错: {e}. 返回零。")
                spec = np.zeros(self.cfg.TARGET_SHAPE, dtype=np.float32)
        else:
            print(f"警告: 样本 {samplename} 不在可用 keys 中！返回空频谱图。")
            spec = np.zeros(self.cfg.TARGET_SHAPE, dtype=np.float32)

        # --- Apply U-Net Denoising (if enabled and possible) ---
        if spec is not None and self.use_unet:
            try:
                # 1. Prepare shape for U-Net (H, W, C)
                if spec.ndim == 2:
                    spec_unet_input = np.expand_dims(spec, axis=-1)
                elif spec.ndim == 3 and spec.shape[0] == 1: # (1, H, W) -> (H, W, 1)
                    spec_unet_input = np.transpose(spec, (1, 2, 0))
                elif spec.ndim == 3 and spec.shape[-1] == 1: # Already (H, W, 1)
                    spec_unet_input = spec
                else: # Attempt resize if shape mismatch but 2D
                    if spec.ndim == 2:
                         resized_spec = cv2.resize(spec, self.cfg.TARGET_SHAPE, interpolation=cv2.INTER_LINEAR)
                         spec_unet_input = np.expand_dims(resized_spec, axis=-1)
                    else:
                        raise ValueError(f"样本 {samplename} 形状 {spec.shape} 不兼容 U-Net")

                # Ensure final shape before batching
                target_unet_shape = (self.cfg.TARGET_SHAPE[0], self.cfg.TARGET_SHAPE[1], 1)
                if spec_unet_input.shape != target_unet_shape:
                     resized_spec = cv2.resize(spec_unet_input.squeeze(), self.cfg.TARGET_SHAPE, interpolation=cv2.INTER_LINEAR)
                     spec_unet_input = np.expand_dims(resized_spec, axis=-1)


                # 2. Add batch dimension (B, H, W, C)
                spec_unet_input_batch = np.expand_dims(spec_unet_input, axis=0)

                # 3. Predict with U-Net (TensorFlow)
                denoised_spec_tf = self.unet_model.predict(spec_unet_input_batch.astype(np.float32), verbose=0)

                # 4. Remove batch dim, shape -> (H, W, C)
                denoised_spec_np = denoised_spec_tf[0]

                # 5. Prepare for PyTorch (C, H, W), remove U-Net's channel dim
                if denoised_spec_np.shape[-1] == 1:
                    denoised_spec_squeezed = np.squeeze(denoised_spec_np, axis=-1) # (H, W)
                else: # Should not happen if U-Net output is single channel
                     print(f"警告: U-Net 输出形状为 {denoised_spec_np.shape}，取第一个通道。")
                     denoised_spec_squeezed = denoised_spec_np[:, :, 0]

                # Convert to PyTorch Tensor (C, H, W)
                spec_tensor = torch.tensor(denoised_spec_squeezed.astype(np.float32)).unsqueeze(0)

            except Exception as e:
                print(f"样本 {samplename} 应用 U-Net 去噪时出错: {e}. 使用原始/零频谱图。")
                # Fallback to original spec if denoising failed
                if spec is not None and spec.ndim == 2:
                    spec_tensor = torch.tensor(spec.astype(np.float32)).unsqueeze(0)
                else:
                    spec_tensor = torch.zeros((1, self.cfg.TARGET_SHAPE[0], self.cfg.TARGET_SHAPE[1]), dtype=torch.float32)
        elif spec is not None:
            # U-Net not used or failed initially, use original spec
            try:
                if spec.ndim == 2:
                    spec_tensor = torch.tensor(spec.astype(np.float32)).unsqueeze(0) # (1, H, W)
                elif spec.ndim == 3 and spec.shape[0] == 1: # Already (1, H, W)
                    spec_tensor = torch.tensor(spec.astype(np.float32))
                else: # Try to reshape/resize if possible
                     if spec.ndim == 3 and spec.shape[-1] == 1: # (H, W, 1) -> (1, H, W)
                         spec_tensor = torch.tensor(spec.transpose(2,0,1).astype(np.float32))
                     elif spec.ndim == 2: # Resize 2D if needed
                         resized_spec = cv2.resize(spec, self.cfg.TARGET_SHAPE, interpolation=cv2.INTER_LINEAR)
                         spec_tensor = torch.tensor(resized_spec.astype(np.float32)).unsqueeze(0)
                     else:
                        print(f"无法转换原始 spec 形状 {spec.shape}, 返回零。")
                        spec_tensor = torch.zeros((1, self.cfg.TARGET_SHAPE[0], self.cfg.TARGET_SHAPE[1]), dtype=torch.float32)

            except Exception as convert_e:
                print(f"转换原始 spec 时出错: {convert_e}. 返回零。")
                spec_tensor = torch.zeros((1, self.cfg.TARGET_SHAPE[0], self.cfg.TARGET_SHAPE[1]), dtype=torch.float32)
        else: # spec is None
            print(f"警告: 样本 {samplename} spec 为 None。返回空频谱图。")
            spec_tensor = torch.zeros((1, self.cfg.TARGET_SHAPE[0], self.cfg.TARGET_SHAPE[1]), dtype=torch.float32)


        # --- Final Check & Resize (just in case) ---
        final_shape = (1, self.cfg.TARGET_SHAPE[0], self.cfg.TARGET_SHAPE[1])
        if spec_tensor.shape != final_shape:
            print(f"警告: 样本 {samplename} 最终 spec 形状 {spec_tensor.shape} 不符 {final_shape}。强制调整。")
            try:
                # Use torch functional for resizing tensors
                spec_tensor = F.interpolate(
                    spec_tensor.unsqueeze(0), # Add batch dim for interpolate
                    size=self.cfg.TARGET_SHAPE,
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0) # Remove batch dim
            except Exception as final_resize_e:
                print(f"最终调整大小失败: {final_resize_e}。返回空频谱图。")
                spec_tensor = torch.zeros(final_shape, dtype=torch.float32)

        # --- Apply Augmentations (on the final tensor) ---
        if self.mode == "train" and random.random() < self.cfg.aug_prob:
            spec = self.apply_spec_augmentations(spec_tensor)
        else:
            spec = spec_tensor

        # --- Encode Labels (same logic as B0) ---
        target = self.encode_label(row["primary_label"], row.get("secondary_labels"))

        return {
            "melspec": spec, # Final processed spectrogram tensor
            "target": torch.tensor(target, dtype=torch.float32),
            "samplename": samplename,
        }

    def apply_spec_augmentations(self, spec):
        """对频谱图应用增强 (与 B0 版本相同)"""
        # Time Masking
        if random.random() < 0.5:
            num_masks = random.randint(1, 2)
            for _ in range(num_masks):
                width = random.randint(5, 25) # Slightly wider mask?
                start = random.randint(0, spec.shape[2] - width)
                spec[0, :, start : start + width] = 0
        # Frequency Masking
        if random.random() < 0.5:
            num_masks = random.randint(1, 2)
            for _ in range(num_masks):
                height = random.randint(5, 25)
                start = random.randint(0, spec.shape[1] - height)
                spec[0, start : start + height, :] = 0
        # Brightness/Contrast
        if random.random() < 0.3: # Reduce probability slightly
            gain = random.uniform(0.85, 1.15)
            bias = random.uniform(-0.05, 0.05)
            spec = spec * gain + bias
            spec = torch.clamp(spec, 0, 1) # Assuming spec is normalized [0,1]
        # Horizontal CutMix/Flip (optional, keep if useful)
        # if random.random() < 0.2:
        #     cut_width = random.randint(5, int(spec.shape[2] * 0.2))
        #     cut_start = random.randint(0, spec.shape[2] - cut_width)
        #     spec[0, :, cut_start:cut_start + cut_width] = torch.flip(
        #         spec[0, :, cut_start:cut_start + cut_width], dims=[-1]
        #     )
        return spec

    def encode_label(self, primary_label, secondary_labels=None):
        """将标签编码为目标向量 (与 B0 版本相同)"""
        target = np.zeros(self.num_classes, dtype=np.float32)
        valid_secondary = []

        # Parse secondary labels (handle string representation of list)
        if secondary_labels is not None and secondary_labels != [""] and not pd.isna(secondary_labels):
            if isinstance(secondary_labels, str):
                try:
                    parsed_labels = eval(secondary_labels)
                    if isinstance(parsed_labels, list):
                        secondary_labels = parsed_labels
                    else: secondary_labels = []
                except: secondary_labels = []
            if isinstance(secondary_labels, list):
                valid_secondary = [l for l in secondary_labels if l in self.label_to_idx]

        # Assign weights
        if primary_label in self.label_to_idx:
            primary_idx = self.label_to_idx[primary_label]
            if valid_secondary:
                target[primary_idx] = 0.5
                if len(valid_secondary) > 0:
                    sec_weight = 0.5 / len(valid_secondary)
                    for label in valid_secondary:
                        target[self.label_to_idx[label]] += sec_weight # Use +=
                # Ensure primary label weight is at least 0.5 if it was also in secondary
                target[primary_idx] = max(target[primary_idx], 0.5)
                # Optional normalization if sum might exceed 1 slightly
                # current_sum = target.sum()
                # if current_sum > 1.0: target = target / current_sum
            else:
                target[primary_idx] = 1.0
        elif valid_secondary: # Primary invalid, but secondary valid
            print(f"警告: 主标签 '{primary_label}' 无效，仅分配次要标签权重。")
            if len(valid_secondary) > 0:
                sec_weight = 1.0 / len(valid_secondary)
                for label in valid_secondary:
                    target[self.label_to_idx[label]] = sec_weight
        return target


# --- 模型类 (BirdCLEFModel) ---
class BirdCLEFModel(nn.Module):
    """
    使用 timm 库创建的 EfficientNet B4 模型。
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        taxonomy_df = pd.read_csv(cfg.taxonomy_csv)
        self.num_classes = len(taxonomy_df)
        self.cfg.num_classes = self.num_classes # Update CFG

        self.backbone = timm.create_model(
            cfg.model_name,         # Uses cfg.model_name ("efficientnet_b4")
            pretrained=cfg.pretrained,
            in_chans=cfg.in_channels,
            drop_rate=0.3,          # <--- Increase dropout for B4?
            drop_path_rate=0.3,     # <--- Increase drop path for B4?
        )

        # Get backbone output features and replace classifier (same logic as B0)
        if hasattr(self.backbone, 'classifier'):
            backbone_out = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
        elif hasattr(self.backbone, 'fc'):
            backbone_out = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            try:
                backbone_out = self.backbone.get_classifier().in_features
                self.backbone.reset_classifier(0, '') # Remove classifier
            except AttributeError:
                raise ValueError(f"无法确定模型 {cfg.model_name} 输出维度或移除分类器。")

        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(backbone_out, self.num_classes)

        # Mixup setup (same as B0, but currently disabled in CFG)
        self.mixup_enabled = hasattr(cfg, 'mixup_alpha') and cfg.mixup_alpha > 0
        if self.mixup_enabled: self.mixup_alpha = cfg.mixup_alpha

    def forward(self, x, targets=None):
        """模型前向传播 (与 B0 版本相同)"""
        if self.training and self.mixup_enabled and targets is not None:
            mixed_x, targets_a, targets_b, lam = self.mixup_data(x, targets)
            x = mixed_x
        else:
            targets_a, targets_b, lam = None, None, None

        features = self.backbone.forward_features(x)
        if isinstance(features, dict): features = features['features'] # Handle dict output if necessary
        pooled_features = self.pooling(features).flatten(1)
        logits = self.classifier(pooled_features)

        if self.training and self.mixup_enabled and targets is not None:
             loss = self.mixup_criterion(F.binary_cross_entropy_with_logits, logits, targets_a, targets_b, lam)
             return logits, loss

        return logits # Return only logits if no mixup or eval mode

    # Mixup helper functions (same as B0)
    def mixup_data(self, x, targets):
        if self.mixup_alpha > 0: lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        else: lam = 1.0
        batch_size = x.size(0)
        indices = torch.randperm(batch_size).to(x.device)
        mixed_x = lam * x + (1 - lam) * x[indices]
        targets_a, targets_b = targets, targets[indices]
        return mixed_x, targets_a, targets_b, lam

    def mixup_criterion(self, criterion, pred, y_a, y_b, lam):
        return lam * criterion(pred, y_a, reduction='mean') + (1 - lam) * criterion(pred, y_b, reduction='mean')


# --- 训练与验证循环 (与 B0 版本相同) ---
def train_one_epoch(model, loader, optimizer, criterion, device, scheduler=None, cfg=None):
    """训练一个 epoch"""
    model.train()
    losses = []
    all_targets = []
    all_outputs = []
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.apex) # Apex/AMP

    pbar = tqdm(enumerate(loader), total=len(loader), desc="训练中")
    for step, batch in pbar:
        inputs = batch["melspec"].to(device)
        targets = batch["target"].to(device)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=cfg.apex):
            # Handle Mixup (if enabled)
            if cfg.mixup_enabled and model.training:
                logits, loss = model(inputs, targets)
            else:
                logits = model(inputs)
                loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None and cfg.scheduler == "OneCycleLR":
            scheduler.step() # Step OneCycleLR per batch

        losses.append(loss.item())
        all_outputs.append(logits.detach().float().cpu().numpy()) # Ensure float32 for numpy
        all_targets.append(targets.detach().cpu().numpy())

        pbar.set_postfix({
            'loss': np.mean(losses[-cfg.print_freq:]) if losses else 0,
            'lr': optimizer.param_groups[0]['lr']
        })

    avg_loss = np.mean(losses)
    all_outputs = np.concatenate(all_outputs)
    all_targets = np.concatenate(all_targets)
    auc = calculate_auc(all_targets, all_outputs)
    return avg_loss, auc

def validate(model, loader, criterion, device, cfg=None): # Added cfg for apex in validation
    """验证模型在一个 epoch 上的表现"""
    model.eval()
    losses = []
    all_targets = []
    all_outputs = []

    with torch.no_grad():
        pbar = tqdm(enumerate(loader), total=len(loader), desc="验证中")
        for step, batch in pbar:
            inputs = batch["melspec"].to(device)
            targets = batch["target"].to(device)

            with torch.cuda.amp.autocast(enabled=cfg.apex): # Use AMP in validation too
                 logits = model(inputs)
                 loss = criterion(logits, targets)

            losses.append(loss.item())
            all_outputs.append(logits.detach().float().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())

            pbar.set_postfix({'loss': np.mean(losses[-cfg.print_freq:]) if losses else 0})

    avg_loss = np.mean(losses)
    all_outputs = np.concatenate(all_outputs)
    all_targets = np.concatenate(all_targets)
    auc = calculate_auc(all_targets, all_outputs)
    return avg_loss, auc


# --- 主训练函数 ---
def run_training(cfg):
    """执行完整的训练流程 (包括交叉验证)"""
    set_seed(cfg.seed)
    unet_denoiser = None # Initialize

    # --- Load U-Net Model (if enabled) ---
    if cfg.use_unet_denoiser:
        if TF_AVAILABLE and os.path.exists(cfg.unet_model_path):
            print(f"正在加载 U-Net 模型: {cfg.unet_model_path}...")
            try:
                unet_denoiser = load_model(cfg.unet_model_path, compile=False)
                print("U-Net 模型加载成功。")
                # Warm-up U-Net (optional)
                print("预热 U-Net 模型...")
                dummy_input = np.zeros((1, cfg.TARGET_SHAPE[0], cfg.TARGET_SHAPE[1], 1), dtype=np.float32)
                _ = unet_denoiser.predict(dummy_input, verbose=0)
                print("U-Net 预热完成。")
            except Exception as e:
                print(f"加载或预热 U-Net 模型时出错: {e}. 将禁用 U-Net。")
                unet_denoiser = None
                cfg.use_unet_denoiser = False # Disable if loading failed
        else:
            print(f"U-Net 模型文件未找到 ({cfg.unet_model_path}) 或 TensorFlow 不可用。将禁用 U-Net。")
            cfg.use_unet_denoiser = False

    # --- Load Data Index and Prepare DataFrame (same as B0) ---
    hdf5_filepath = os.path.join(cfg.INPUT_SPEC_DIR, cfg.HDF5_FILENAME)
    print(f"目标 HDF5 文件路径: {hdf5_filepath}")
    if not os.path.exists(hdf5_filepath):
        raise FileNotFoundError(f"指定的 HDF5 文件不存在: {hdf5_filepath}")

    global_available_keys = build_sample_index(hdf5_filepath)
    if not global_available_keys:
        raise ValueError("未能从 HDF5 文件中加载 keys！")
    print(f"全局索引构建完成，包含 {len(global_available_keys)} 个 key。")

    # Parse keys to get original filenames (assuming your parsing logic is correct)
    def parse_key_to_filename(key):
         # Example parsing: assumes key format like 'folder-file_chunk_001'
         try:
             base_part = key.split('_chunk_')[0]
             # Handle potential '-' in folder/file names carefully
             if '-' not in base_part: return None # Simple check
             parts = base_part.split('-', 1)
             if len(parts) == 2:
                 return f"{parts[0]}/{parts[1]}.ogg" # Adjust extension if needed
             else: return None # Parsing failed
         except:
             return None # Catch any errors during split/join


    parsed_data = [{'samplename': key, 'original_filename_parsed': parse_key_to_filename(key)}
                   for key in tqdm(global_available_keys, desc="解析 Keys")
                   if parse_key_to_filename(key) is not None]

    if not parsed_data: raise ValueError("解析 key 失败，无法创建 key DataFrame。")
    key_df = pd.DataFrame(parsed_data)

    # Load original train CSV and merge
    original_train_df = pd.read_csv(cfg.train_csv)
    df = pd.merge(key_df, original_train_df, left_on="original_filename_parsed", right_on="filename", how="left")

    # Check for missing labels after merge
    missing_labels = df["primary_label"].isnull().sum()
    if missing_labels > 0:
        print(f"警告: 合并后发现 {missing_labels} 行缺少 primary_label。检查 key 解析和 CSV 文件。")
        # Optionally drop rows with missing labels if they cannot be used
        # df = df.dropna(subset=['primary_label'])
    if "primary_label" not in df.columns or df["primary_label"].isnull().any():
         # Handle potential empty df after dropping NaNs
         if df.empty:
             raise ValueError("错误: 合并或去除缺失标签后 DataFrame 为空。")
         else: # If some NaNs remain, raise error or handle differently
             raise ValueError("错误: 合并后 DataFrame 缺少 'primary_label' 或存在空值...")

    # --- Cross-validation Setup (same as B0) ---
    if cfg.debug: cfg.update_debug_settings()
    print("设置交叉验证...")
    if df["primary_label"].nunique() < cfg.n_fold:
        print(f"警告: 唯一主标签数 ({df['primary_label'].nunique()}) 少于折数 ({cfg.n_fold}). 使用 KFold.")
        kf = KFold(n_splits=cfg.n_fold, shuffle=True, random_state=cfg.seed)
        split_iterator = kf.split(df)
    else:
        skf = StratifiedKFold(n_splits=cfg.n_fold, shuffle=True, random_state=cfg.seed)
        split_iterator = skf.split(df, df["primary_label"]) # Stratify by primary label

    oof_auc_scores = []

    # --- Fold Training Loop ---
    for fold, (train_idx, val_idx) in enumerate(split_iterator):
        if fold not in cfg.selected_folds:
            continue

        print(f'\n{"="*30} Fold {fold} {"="*30}')
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)

        # Create Datasets (passing U-Net model if loaded)
        print("创建训练数据集...")
        train_dataset = BirdCLEFDatasetFromBatches(
            train_df, cfg, mode="train", hdf5_path=hdf5_filepath,
            available_keys=global_available_keys, unet_model=unet_denoiser
        )
        print("创建验证数据集...")
        val_dataset = BirdCLEFDatasetFromBatches(
            val_df, cfg, mode="valid", hdf5_path=hdf5_filepath,
            available_keys=global_available_keys, unet_model=unet_denoiser
        )

        if len(train_dataset) == 0:
            print(f"错误: Fold {fold} 训练集为空。跳过。")
            continue
        if len(val_dataset) == 0:
            print(f"警告: Fold {fold} 验证集为空。继续训练但无法验证。")
            # continue # Optionally skip fold if validation is crucial

        # Create DataLoaders
        train_loader = DataLoader(
            train_dataset, batch_size=cfg.batch_size, shuffle=True,
            num_workers=cfg.num_workers, pin_memory=True, drop_last=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=cfg.batch_size * 2, # Use larger batch for validation
            shuffle=False, num_workers=cfg.num_workers, pin_memory=True
        )

        # Initialize Model, Optimizer, Criterion, Scheduler
        model = BirdCLEFModel(cfg).to(cfg.device)
        optimizer = get_optimizer(model, cfg)
        criterion = get_criterion(cfg)
        scheduler = get_scheduler(optimizer, cfg)

        # Resume Training Setup
        start_epoch = 0
        best_val_auc = 0.0
        # Use correct model name in checkpoint path format
        checkpoint_path_format = os.path.join(cfg.OUTPUT_DIR, cfg.checkpoint_filename)
        checkpoint_path = checkpoint_path_format.format(model_name=cfg.model_name, fold=fold) #<-- Use B4 model name

        if cfg.resume_training and os.path.exists(checkpoint_path):
            try:
                print(f"尝试从检查点恢复: {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path, map_location=cfg.device)
                # Load model state, handling potential DataParallel/DDP wrapper
                if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
                     model.module.load_state_dict(checkpoint['model_state_dict'])
                else:
                     model.load_state_dict(checkpoint['model_state_dict'])

                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
                    try: scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    except Exception as scheduler_load_error: print(f"警告：加载 Scheduler 状态时出错: {scheduler_load_error}")

                start_epoch = checkpoint['epoch'] + 1
                best_val_auc = checkpoint.get('best_val_auc', 0.0) # Use get for backward compatibility
                print(f"恢复成功，从 Epoch {start_epoch} 开始。之前最佳 AUC: {best_val_auc:.4f}")
                del checkpoint; gc.collect(); torch.cuda.empty_cache()
            except Exception as e:
                print(f"加载检查点失败: {e}。从头开始训练。")
                start_epoch = 0; best_val_auc = 0.0
        else:
             if cfg.resume_training: print(f"未找到检查点 {checkpoint_path} 或无需恢复。")
             print(f"从 Epoch 0 开始训练。")
             start_epoch = 0; best_val_auc = 0.0

        best_epoch = start_epoch - 1

        # --- Epoch Loop ---
        for epoch in range(start_epoch, cfg.epochs):
            print(f"\nEpoch {epoch+1}/{cfg.epochs}")
            epoch_start_time = time.time()

            # Train
            train_loss, train_auc = train_one_epoch(model, train_loader, optimizer, criterion, cfg.device, scheduler, cfg)
            # Validate
            val_loss, val_auc = validate(model, val_loader, criterion, cfg.device, cfg) # Pass cfg for AMP

            # Step Scheduler (after validation, except for OneCycleLR)
            if scheduler is not None:
                if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_auc) # Step based on validation AUC
                elif cfg.scheduler != "OneCycleLR":
                    scheduler.step() # Step based on epoch

            epoch_time = time.time() - epoch_start_time
            print(f"耗时: {epoch_time:.2f}s")
            print(f"训练损失: {train_loss:.4f}, 训练 AUC: {train_auc:.4f}")
            print(f"验证损失: {val_loss:.4f}, 验证 AUC: {val_auc:.4f}")

            # --- Save Checkpoints ---
            # Latest Checkpoint
            latest_checkpoint_path = checkpoint_path_format.format(model_name=cfg.model_name, fold=fold) # Use B4 name
            save_dict = {
                'epoch': epoch,
                # Save unwrapped model state if using DP/DDP
                'model_state_dict': model.module.state_dict() if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)) else model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_auc': best_val_auc,
                'current_val_auc': val_auc,
            }
            if scheduler is not None: save_dict['scheduler_state_dict'] = scheduler.state_dict()
            torch.save(save_dict, latest_checkpoint_path)
            # print(f"已保存最新检查点到: {latest_checkpoint_path}") # Optional print

            # Best Model (based on validation AUC)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch + 1
                print(f"*** Fold {fold} 新最佳 AUC: {best_val_auc:.4f} at epoch {best_epoch} ***")
                # Use correct model name for best model path
                best_model_path = os.path.join(cfg.OUTPUT_DIR, f"{cfg.model_name}_fold{fold}_best.pth") # Use B4 name
                # Save only model weights for the best model
                torch.save(model.module.state_dict() if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)) else model.state_dict(), best_model_path)
                print(f"已保存最佳模型权重到: {best_model_path}")

        # --- End of Fold ---
        print(f"\nFold {fold} 训练完成。最佳验证 AUC: {best_val_auc:.4f} (Epoch {best_epoch if best_epoch > -1 else 'N/A'})")
        oof_auc_scores.append(best_val_auc)

        print(f"Fold {fold} 结束，清理内存...")
        del model, train_dataset, val_dataset, train_loader, val_loader, optimizer, criterion
        if scheduler is not None: del scheduler
        gc.collect()
        if cfg.device == "cuda": torch.cuda.empty_cache()

    # --- End of Training ---
    if oof_auc_scores:
        mean_oof_auc = np.mean(oof_auc_scores)
        print(f'\n{"="*30} 训练结束 {"="*30}')
        print(f"所有选定 Folds ({cfg.selected_folds}) 的 OOF AUC 分数: {[f'{auc:.4f}' for auc in oof_auc_scores]}")
        print(f"平均 OOF AUC: {mean_oof_auc:.4f}")
    else:
        print("\n没有 Fold 被训练或完成，无法计算 OOF AUC。")

    # Optional: Clean up TensorFlow session if U-Net was used
    if TF_AVAILABLE and cfg.use_unet_denoiser and unet_denoiser is not None:
        try:
            tf.keras.backend.clear_session()
            print("TensorFlow Keras session cleared.")
            del unet_denoiser # Explicitly delete model object
            gc.collect()
        except Exception as e:
            print(f"清理 TensorFlow session 时出错: {e}")


# --- Helper Functions (get_optimizer, get_scheduler, get_criterion) ---
# (These are identical to the B0 script)
def get_optimizer(model, cfg):
    if cfg.optimizer == "AdamW":
        optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # Add other optimizers like SGD if needed
    else: raise ValueError(f"不支持的优化器: {cfg.optimizer}")
    return optimizer

def get_scheduler(optimizer, cfg):
    if cfg.scheduler == "CosineAnnealingLR":
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.T_max, eta_min=cfg.min_lr)
    elif cfg.scheduler == "ReduceLROnPlateau":
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=3, min_lr=cfg.min_lr, verbose=True)
    elif cfg.scheduler == "OneCycleLR":
        # Requires steps_per_epoch, usually calculated inside run_training
        # For simplicity, returning None here, requires handling in the loop if used.
        print("OneCycleLR 需要在训练循环中基于 steps_per_epoch 初始化。当前返回 None。")
        scheduler = None # Placeholder
    elif cfg.scheduler is None:
        scheduler = None
    else: raise ValueError(f"不支持的调度器: {cfg.scheduler}")
    return scheduler

def get_criterion(cfg):
    if cfg.criterion == "BCEWithLogitsLoss":
        criterion = nn.BCEWithLogitsLoss()
    elif cfg.criterion == "FocalLoss":
        print(f"使用 FocalLoss (alpha={cfg.focal_loss_alpha}, gamma={cfg.focal_loss_gamma})")
        criterion = FocalLoss(alpha=cfg.focal_loss_alpha, gamma=cfg.focal_loss_gamma)
    else: raise ValueError(f"不支持的损失函数: {cfg.criterion}")
    return criterion


# --- 主程序入口 ---
if __name__ == "__main__":
    print("初始化配置 (EfficientNet B4)...")
    cfg = CFG()

    # Check U-Net path if usage is enabled
    if cfg.use_unet_denoiser:
        if not hasattr(cfg, 'unet_model_path') or not cfg.unet_model_path:
            print("警告: U-Net 已启用但 CFG 中未配置 unet_model_path。将禁用 U-Net。")
            cfg.use_unet_denoiser = False
        elif TF_AVAILABLE:
             print(f"配置的 U-Net 模型路径: {cfg.unet_model_path}")
        else:
             print("警告: U-Net 已启用但 TensorFlow 不可用。将禁用 U-Net。")
             cfg.use_unet_denoiser = False


    # Check & Create Output Directory
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    print(f"输出目录: {cfg.OUTPUT_DIR}")
    print(f"模型: {cfg.model_name}, Batch Size: {cfg.batch_size}")
    print(f"设备: {cfg.device}")

    print("开始训练流程...")
    run_training(cfg)
    print("训练流程结束。")