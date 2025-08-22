# -*- coding: utf-8 -*-
"""
训练脚本 for BirdCLEF 2025 - RegNetY 008 (or other RegNet variants)

基于预计算的多批次梅尔频谱图进行训练 (HDF5).
使用 Focal Loss 和 可选的 U-Net 去噪。
"""
"""
输出什么时候保存？ (逻辑同前)

1.  **最新检查点 (`..._latest.pth`)**: 每个 Epoch 结束, 用于断点续练。
2.  **最佳模型 (`..._best.pth`)**: 验证集 AUC 提升时保存 (仅模型权重)。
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
import timm # Make sure timm is installed: pip install timm
from tqdm.auto import tqdm
import warnings
import cv2
import torch.nn.functional as F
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
            for gpu in gpus: tf.config.experimental.set_memory_growth(gpu, True)
            print(f"为 {len(gpus)} 个 GPU 启用 TensorFlow 内存增长。")
        except RuntimeError as e: print(f"设置 TensorFlow 内存增长时出错: {e}")
    else: print("未找到 GPU，TensorFlow 将使用 CPU (如果已安装)。")
# --- 结束 TensorFlow GPU 配置 ---


# --- 配置 (CFG) ---
class CFG:
    # 基本设置
    seed = 42
    debug = False
    print_freq = 100
    num_workers = 4

    # 路径设置
    OUTPUT_DIR = "kaggle/working/"
    train_csv = "kaggle/myinput/birdclef-2025/train.csv"
    taxonomy_csv = "kaggle/myinput/birdclef-2025/taxonomy.csv"
    INPUT_SPEC_DIR = "kaggle/myinput/birdmap/" # <--- HDF5 目录
    HDF5_FILENAME = "all_spectrograms.h5"    # <--- HDF5 文件名

    # 模型设置
    # --- 修改: 选择一个 RegNet 模型 ---
    # 例如: regnety_008, regnety_032, regnety_160, regnetz_040, etc.
    # 检查 timm 文档或 timm.list_models('regnet*') 获取可用名称
    model_name = "regnety_008"  # <--- 修改: 使用 RegNetY 008 (较小)
    # ----------------------------------
    pretrained = True
    in_channels = 1
    num_classes = 182 # Dynamic update later

    # 数据集设置
    TARGET_SHAPE = (256, 256) # Must match precomputed spectrograms

    # 训练设置
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = 10
    # --- 修改: 调整 Batch Size ---
    # RegNetY 008 内存需求可能类似 EffNetB0/B1, 尝试 64 或 128
    # 更大的 RegNet (如 032, 160) 需要显著减小 (类似 EffNetB4 -> 32, 16)
    batch_size = 64  # <--- 修改: 根据所选 RegNet 和 GPU 内存调整
    # -----------------------------
    criterion = "FocalLoss"
    focal_loss_gamma = 2.0
    focal_loss_alpha = 0.25

    # 断点续练设置
    resume_training = True
    # 文件名格式会自动使用 model_name
    checkpoint_filename = "{model_name}_fold{fold}_latest.pth"

    # 交叉验证设置
    n_fold = 5
    selected_folds = [0]

    # 优化器设置
    optimizer = "AdamW"
    lr = 1e-3       # Common starting point, might need tuning for RegNet
    weight_decay = 1e-5

    # 学习率调度器设置
    scheduler = "CosineAnnealingLR"
    min_lr = 1e-6
    T_max = epochs

    # 数据增强设置
    aug_prob = 0.5
    mixup_alpha = 0.0 # Disable Mixup initially

    # --- U-Net 模型路径 (如果使用) ---
    use_unet_denoiser = True # Set to False to disable
    unet_model_path = "unet_denoiser_best_model.h5" # Path to your U-Net .h5 file

    def update_debug_settings(self):
        if self.debug:
            self.epochs = 2
            self.selected_folds = [0]
            self.batch_size = max(4, self.batch_size // 4)
            print(f"Debug 模式: epochs={self.epochs}, folds={self.selected_folds}, batch_size={self.batch_size}")


# --- 工具函数 (set_seed, calculate_auc) (与之前版本相同) ---
def set_seed(seed=42):
    random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True # Optional: for strict reproducibility
    # torch.backends.cudnn.benchmark = False   # Optional: for strict reproducibility

def calculate_auc(targets, outputs):
    num_classes = targets.shape[1]; aucs = []
    probs = 1 / (1 + np.exp(-outputs)); # Sigmoid
    for i in range(num_classes):
        if np.sum(targets[:, i]) > 0 and np.sum(1 - targets[:, i]) > 0:
            try: aucs.append(roc_auc_score(targets[:, i], probs[:, i]))
            except ValueError: pass
    return np.mean(aucs) if aucs else 0.0


# --- FocalLoss 类定义 (与之前版本相同) ---
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super(FocalLoss, self).__init__()
        if not (alpha >= 0 or alpha == -1): raise ValueError("alpha must be >= 0 or -1.")
        self.alpha = alpha; self.gamma = gamma; self.reduction = reduction
    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt = torch.exp(-BCE_loss); F_loss = (1 - pt) ** self.gamma * BCE_loss
        if self.alpha >= 0:
            alpha_t = torch.where(targets > 0.5, self.alpha, 1 - self.alpha)
            F_loss = alpha_t * F_loss
        if self.reduction == "mean": return torch.mean(F_loss)
        elif self.reduction == "sum": return torch.sum(F_loss)
        else: return F_loss

# --- HDF5 索引构建函数 (与之前版本相同) ---
def build_sample_index(hdf5_path):
    available_keys = []
    print(f"正在从 HDF5 文件建立样本索引: {hdf5_path}...")
    try:
        with h5py.File(hdf5_path, "r") as f: available_keys = list(f.keys())
        print(f"从 HDF5 文件成功读取 {len(available_keys)} 个 keys。")
    except Exception as e: print(f"读取 HDF5 文件 {hdf5_path} 时出错: {e}"); raise
    return available_keys


# --- 数据集类 (BirdCLEFDatasetFromBatches) (与之前版本相同, U-Net 调用可选) ---
class BirdCLEFDatasetFromBatches(Dataset):
    # --- 内容与 EfficientNet B4 版本完全相同 ---
    # Includes: __init__, _filter_df_by_keys, __len__, __getitem__ (with optional U-Net),
    # apply_spec_augmentations, encode_label
    def __init__( self, df, cfg, mode="train", hdf5_path=None, available_keys=None, unet_model=None ):
        self.df = df.copy(); self.cfg = cfg; self.mode = mode
        self.hdf5_path = hdf5_path
        self.available_keys = set(available_keys) if available_keys is not None else set()
        self.unet_model = unet_model
        self.use_unet = cfg.use_unet_denoiser and self.unet_model is not None

        if self.use_unet and self.unet_model is None: print("警告: U-Net 已启用但模型未提供，禁用 U-Net。"); self.use_unet = False
        elif cfg.use_unet_denoiser and not TF_AVAILABLE: print("警告: U-Net 已启用但 TensorFlow 不可用，禁用 U-Net。"); self.use_unet = False

        taxonomy_df = pd.read_csv(self.cfg.taxonomy_csv)
        self.species_ids = taxonomy_df["primary_label"].tolist()
        self.num_classes = len(self.species_ids)
        self.label_to_idx = {label: idx for idx, label in enumerate(self.species_ids)}

        self._filter_df_by_keys()
        if "samplename" not in self.df.columns: raise ValueError("错误: DataFrame 必须包含 'samplename' 列！")
        if cfg.debug and mode == "train":
            sample_size = min(1000, len(self.df))
            self.df = self.df.sample(sample_size, random_state=cfg.seed).reset_index(drop=True)
            print(f"Debug模式：使用 {len(self.df)} 个训练样本")

    def _filter_df_by_keys(self, key_column="samplename"):
        original_len = len(self.df)
        if key_column in self.df.columns:
            self.df = self.df[self.df[key_column].isin(self.available_keys)].reset_index(drop=True)
            filtered_len = len(self.df)
            if filtered_len < original_len: print(f"过滤完成: 移除 {original_len - filtered_len} 个 HDF5 中无 key 的样本。剩余 {filtered_len} 个。")
            if filtered_len == 0: print("警告: 过滤后数据集为空！检查 key 匹配。")
        else: print(f"警告: DataFrame 缺少列 '{key_column}'。跳过基于 HDF5 keys 的过滤。")

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]; samplename = row["samplename"]; spec = None
        if samplename in self.available_keys:
            try:
                with h5py.File(self.hdf5_path, "r") as hf:
                    if samplename in hf: spec = hf[samplename][:]
                    else: print(f"严重警告: key '{samplename}' 在列表但不在 HDF5 文件内！返回零。"); spec = np.zeros(self.cfg.TARGET_SHAPE, dtype=np.float32)
            except Exception as e: print(f"读取 HDF5 {samplename} 时出错: {e}. 返回零。"); spec = np.zeros(self.cfg.TARGET_SHAPE, dtype=np.float32)
        else: print(f"警告: 样本 {samplename} 不在 keys 中！返回空频谱图。"); spec = np.zeros(self.cfg.TARGET_SHAPE, dtype=np.float32)

        if spec is not None and self.use_unet:
            try: # --- U-Net Denoising Logic (exactly as before) ---
                if spec.ndim == 2: spec_unet_input = np.expand_dims(spec, axis=-1)
                elif spec.ndim == 3 and spec.shape[0] == 1: spec_unet_input = np.transpose(spec, (1, 2, 0))
                elif spec.ndim == 3 and spec.shape[-1] == 1: spec_unet_input = spec
                else:
                    if spec.ndim == 2: resized_spec = cv2.resize(spec, self.cfg.TARGET_SHAPE, interpolation=cv2.INTER_LINEAR); spec_unet_input = np.expand_dims(resized_spec, axis=-1)
                    else: raise ValueError(f"{samplename} 形状 {spec.shape} 不兼容 U-Net")
                target_unet_shape = (self.cfg.TARGET_SHAPE[0], self.cfg.TARGET_SHAPE[1], 1)
                if spec_unet_input.shape != target_unet_shape: resized_spec = cv2.resize(spec_unet_input.squeeze(), self.cfg.TARGET_SHAPE, interpolation=cv2.INTER_LINEAR); spec_unet_input = np.expand_dims(resized_spec, axis=-1)
                spec_unet_input_batch = np.expand_dims(spec_unet_input, axis=0)
                denoised_spec_tf = self.unet_model.predict(spec_unet_input_batch.astype(np.float32), verbose=0)
                denoised_spec_np = denoised_spec_tf[0]
                if denoised_spec_np.shape[-1] == 1: denoised_spec_squeezed = np.squeeze(denoised_spec_np, axis=-1)
                else: print(f"警告: U-Net 输出形状 {denoised_spec_np.shape}，取首通道。"); denoised_spec_squeezed = denoised_spec_np[:, :, 0]
                spec_tensor = torch.tensor(denoised_spec_squeezed.astype(np.float32)).unsqueeze(0)
            except Exception as e:
                print(f"{samplename} U-Net 去噪出错: {e}. 使用原始/零图。")
                if spec is not None and spec.ndim == 2: spec_tensor = torch.tensor(spec.astype(np.float32)).unsqueeze(0)
                else: spec_tensor = torch.zeros((1, self.cfg.TARGET_SHAPE[0], self.cfg.TARGET_SHAPE[1]), dtype=torch.float32)
        elif spec is not None: # Use original spec if U-Net not used or failed
            try: # --- Original Spec Conversion Logic (exactly as before) ---
                 if spec.ndim == 2: spec_tensor = torch.tensor(spec.astype(np.float32)).unsqueeze(0)
                 elif spec.ndim == 3 and spec.shape[0] == 1: spec_tensor = torch.tensor(spec.astype(np.float32))
                 else:
                    if spec.ndim == 3 and spec.shape[-1] == 1: spec_tensor = torch.tensor(spec.transpose(2,0,1).astype(np.float32))
                    elif spec.ndim == 2: resized_spec = cv2.resize(spec, self.cfg.TARGET_SHAPE, interpolation=cv2.INTER_LINEAR); spec_tensor = torch.tensor(resized_spec.astype(np.float32)).unsqueeze(0)
                    else: print(f"无法转换原始 spec {spec.shape}, 返回零。"); spec_tensor = torch.zeros((1, self.cfg.TARGET_SHAPE[0], self.cfg.TARGET_SHAPE[1]), dtype=torch.float32)
            except Exception as convert_e: print(f"转换原始 spec 时出错: {convert_e}. 返回零。"); spec_tensor = torch.zeros((1, self.cfg.TARGET_SHAPE[0], self.cfg.TARGET_SHAPE[1]), dtype=torch.float32)
        else: print(f"警告: {samplename} spec 为 None。返回空图。"); spec_tensor = torch.zeros((1, self.cfg.TARGET_SHAPE[0], self.cfg.TARGET_SHAPE[1]), dtype=torch.float32)

        final_shape = (1, self.cfg.TARGET_SHAPE[0], self.cfg.TARGET_SHAPE[1])
        if spec_tensor.shape != final_shape: # Final resize check
            print(f"警告: {samplename} 最终 spec 形状 {spec_tensor.shape} 不符 {final_shape}。调整。")
            try: spec_tensor = F.interpolate(spec_tensor.unsqueeze(0), size=self.cfg.TARGET_SHAPE, mode='bilinear', align_corners=False).squeeze(0)
            except Exception as final_resize_e: print(f"最终调整大小失败: {final_resize_e}。返回空图。"); spec_tensor = torch.zeros(final_shape, dtype=torch.float32)

        if self.mode == "train" and random.random() < self.cfg.aug_prob: spec = self.apply_spec_augmentations(spec_tensor)
        else: spec = spec_tensor

        target = self.encode_label(row["primary_label"], row.get("secondary_labels"))
        return {"melspec": spec, "target": torch.tensor(target, dtype=torch.float32), "samplename": samplename}

    def apply_spec_augmentations(self, spec): # (与之前版本相同)
        if random.random() < 0.5: # Time Masking
            n_m = random.randint(1, 2); w = random.randint(5, 25); s = random.randint(0, spec.shape[2] - w); spec[0, :, s : s + w] = 0
        if random.random() < 0.5: # Freq Masking
            n_m = random.randint(1, 2); h = random.randint(5, 25); s = random.randint(0, spec.shape[1] - h); spec[0, s : s + h, :] = 0
        if random.random() < 0.3: # Brightness/Contrast
            g = random.uniform(0.85, 1.15); b = random.uniform(-0.05, 0.05); spec = spec * g + b; spec = torch.clamp(spec, 0, 1)
        return spec

    def encode_label(self, primary_label, secondary_labels=None): # (与之前版本相同)
        target = np.zeros(self.num_classes, dtype=np.float32); valid_secondary = []
        if secondary_labels is not None and secondary_labels != [""] and not pd.isna(secondary_labels):
            if isinstance(secondary_labels, str):
                try: p = eval(secondary_labels); secondary_labels = p if isinstance(p, list) else []
                except: secondary_labels = []
            if isinstance(secondary_labels, list): valid_secondary = [l for l in secondary_labels if l in self.label_to_idx]
        if primary_label in self.label_to_idx:
            primary_idx = self.label_to_idx[primary_label]
            if valid_secondary:
                target[primary_idx] = 0.5
                if len(valid_secondary) > 0:
                    sec_w = 0.5 / len(valid_secondary)
                    for l in valid_secondary: target[self.label_to_idx[l]] += sec_w
                target[primary_idx] = max(target[primary_idx], 0.5)
            else: target[primary_idx] = 1.0
        elif valid_secondary:
             print(f"警告: 主标签 '{primary_label}' 无效，仅分配次要权重。")
             if len(valid_secondary) > 0:
                 sec_w = 1.0 / len(valid_secondary)
                 for l in valid_secondary: target[self.label_to_idx[l]] = sec_w
        return target


# --- 模型类 (BirdCLEFModel) ---
class BirdCLEFModel(nn.Module):
    """
    使用 timm 库创建的 RegNet 模型。
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        taxonomy_df = pd.read_csv(cfg.taxonomy_csv)
        self.num_classes = len(taxonomy_df)
        self.cfg.num_classes = self.num_classes

        print(f"创建模型: {cfg.model_name}")
        self.backbone = timm.create_model(
            cfg.model_name,         # Use the configured RegNet name
            pretrained=cfg.pretrained,
            in_chans=cfg.in_channels,
            drop_rate=0.2,          # Dropout rate before final FC layer
            drop_path_rate=0.2,     # Stochastic depth drop rate
        )

        # --- 修改: 获取 backbone 输出特征维度并替换分类器 ---
        # Common attribute names in timm models: 'fc', 'classifier', 'head.fc'
        backbone_out = 0
        if hasattr(self.backbone, 'head') and hasattr(self.backbone.head, 'fc'):
            print("找到分类器: self.backbone.head.fc")
            backbone_out = self.backbone.head.fc.in_features
            self.backbone.head.fc = nn.Identity() # Replace the final layer
        elif hasattr(self.backbone, 'fc'):
            print("找到分类器: self.backbone.fc")
            backbone_out = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif hasattr(self.backbone, 'classifier'):
             print("找到分类器: self.backbone.classifier")
             backbone_out = self.backbone.classifier.in_features
             self.backbone.classifier = nn.Identity()
        else:
            # Try the generic timm method as a fallback
            try:
                print("尝试通用方法: self.backbone.get_classifier()")
                backbone_out = self.backbone.get_classifier().in_features
                self.backbone.reset_classifier(0, '') # Remove classifier using timm's method
                print("通用方法成功。")
            except AttributeError:
                 raise ValueError(f"无法自动确定模型 {cfg.model_name} 的输出特征维度或移除分类器。请检查 timm 模型结构。")

        if backbone_out == 0:
             raise ValueError(f"未能确定 {cfg.model_name} 的输出特征维度。")
        # -----------------------------------------------------------

        self.pooling = nn.AdaptiveAvgPool2d(1) # Global Average Pooling
        self.classifier = nn.Linear(backbone_out, self.num_classes) # Final classification layer

        # Mixup setup (same as before, currently disabled in CFG)
        self.mixup_enabled = hasattr(cfg, 'mixup_alpha') and cfg.mixup_alpha > 0
        if self.mixup_enabled: self.mixup_alpha = cfg.mixup_alpha

    def forward(self, x, targets=None):
        """模型前向传播"""
        if self.training and self.mixup_enabled and targets is not None:
            mixed_x, targets_a, targets_b, lam = self.mixup_data(x, targets)
            x = mixed_x
        else: targets_a, targets_b, lam = None, None, None

        # RegNet typically doesn't have a separate forward_features, just call backbone
        features = self.backbone(x) # Get features (output before final FC)

        # Check if backbone directly returned features or if pooling/flattening is needed
        # If backbone includes pooling (often the case), features might be (B, C)
        if features.ndim == 4: # Output is likely (B, C, H, W)
             pooled_features = self.pooling(features).flatten(1)
        elif features.ndim == 2: # Output is likely already pooled (B, C)
             pooled_features = features
        else:
             raise ValueError(f"意外的 backbone 输出形状: {features.shape}")

        logits = self.classifier(pooled_features) # Final classification

        if self.training and self.mixup_enabled and targets is not None:
             loss = self.mixup_criterion(F.binary_cross_entropy_with_logits, logits, targets_a, targets_b, lam)
             return logits, loss
        return logits # Return only logits if no mixup or eval mode

    # Mixup helper functions (same as before)
    def mixup_data(self, x, targets):
        if self.mixup_alpha > 0: lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        else: lam = 1.0
        batch_size = x.size(0); indices = torch.randperm(batch_size).to(x.device)
        mixed_x = lam * x + (1 - lam) * x[indices]
        targets_a, targets_b = targets, targets[indices]
        return mixed_x, targets_a, targets_b, lam
    def mixup_criterion(self, criterion, pred, y_a, y_b, lam):
        return lam * criterion(pred, y_a, reduction='mean') + (1 - lam) * criterion(pred, y_b, reduction='mean')


# --- 训练与验证循环 (与之前版本相同, 包括 Apex/AMP) ---
def train_one_epoch(model, loader, optimizer, criterion, device, scheduler=None, cfg=None):
    model.train(); losses = []; all_targets = []; all_outputs = []
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.apex if hasattr(cfg,'apex') else False) # Handle missing apex config
    pbar = tqdm(enumerate(loader), total=len(loader), desc="训练中")
    for step, batch in pbar:
        inputs = batch["melspec"].to(device); targets = batch["target"].to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=cfg.apex if hasattr(cfg,'apex') else False):
            if cfg.mixup_enabled and model.training: logits, loss = model(inputs, targets)
            else: logits = model(inputs); loss = criterion(logits, targets)
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        if scheduler is not None and cfg.scheduler == "OneCycleLR": scheduler.step()
        losses.append(loss.item())
        all_outputs.append(logits.detach().float().cpu().numpy())
        all_targets.append(targets.detach().cpu().numpy())
        pbar.set_postfix({'loss': np.mean(losses[-cfg.print_freq:]) if losses else 0, 'lr': optimizer.param_groups[0]['lr']})
    avg_loss = np.mean(losses); all_outputs = np.concatenate(all_outputs); all_targets = np.concatenate(all_targets)
    auc = calculate_auc(all_targets, all_outputs); return avg_loss, auc

def validate(model, loader, criterion, device, cfg=None):
    model.eval(); losses = []; all_targets = []; all_outputs = []
    with torch.no_grad():
        pbar = tqdm(enumerate(loader), total=len(loader), desc="验证中")
        for step, batch in pbar:
            inputs = batch["melspec"].to(device); targets = batch["target"].to(device)
            with torch.cuda.amp.autocast(enabled=cfg.apex if hasattr(cfg,'apex') else False):
                 logits = model(inputs); loss = criterion(logits, targets)
            losses.append(loss.item())
            all_outputs.append(logits.detach().float().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())
            pbar.set_postfix({'loss': np.mean(losses[-cfg.print_freq:]) if losses else 0})
    avg_loss = np.mean(losses); all_outputs = np.concatenate(all_outputs); all_targets = np.concatenate(all_targets)
    auc = calculate_auc(all_targets, all_outputs); return avg_loss, auc


# --- 主训练函数 (run_training) (与之前版本相同) ---
def run_training(cfg):
    set_seed(cfg.seed); unet_denoiser = None
    if cfg.use_unet_denoiser: # Load U-Net if enabled
        if TF_AVAILABLE and os.path.exists(cfg.unet_model_path):
            print(f"加载 U-Net: {cfg.unet_model_path}...");
            try:
                unet_denoiser = load_model(cfg.unet_model_path, compile=False); print("U-Net 加载成功。")
                print("预热 U-Net..."); dummy_input = np.zeros((1, cfg.TARGET_SHAPE[0], cfg.TARGET_SHAPE[1], 1), dtype=np.float32)
                _ = unet_denoiser.predict(dummy_input, verbose=0); print("U-Net 预热完成。")
            except Exception as e: print(f"加载/预热 U-Net 出错: {e}. 禁用 U-Net。"); unet_denoiser = None; cfg.use_unet_denoiser = False
        else: print(f"U-Net 文件未找到 ({cfg.unet_model_path}) 或 TensorFlow 不可用。禁用 U-Net。"); cfg.use_unet_denoiser = False

    hdf5_filepath = os.path.join(cfg.INPUT_SPEC_DIR, cfg.HDF5_FILENAME) # Prepare HDF5 index and DataFrame
    if not os.path.exists(hdf5_filepath): raise FileNotFoundError(f"HDF5 文件不存在: {hdf5_filepath}")
    global_available_keys = build_sample_index(hdf5_filepath)
    if not global_available_keys: raise ValueError("未能从 HDF5 加载 keys！")
    print(f"全局索引含 {len(global_available_keys)} 个 key。")

    def parse_key_to_filename(key): # Key parsing logic (remains the same)
         try: base = key.split('_chunk_')[0]; p = base.split('-', 1); return f"{p[0]}/{p[1]}.ogg" if len(p)==2 else None
         except: return None
    parsed_data = [{'samplename': key, 'original_filename_parsed': parse_key_to_filename(key)} for key in tqdm(global_available_keys, desc="解析 Keys") if parse_key_to_filename(key) is not None]
    if not parsed_data: raise ValueError("解析 key 失败。")
    key_df = pd.DataFrame(parsed_data)
    original_train_df = pd.read_csv(cfg.train_csv)
    df = pd.merge(key_df, original_train_df, left_on="original_filename_parsed", right_on="filename", how="left")
    missing_labels = df["primary_label"].isnull().sum()
    if missing_labels > 0: print(f"警告: 合并后 {missing_labels} 行缺少 primary_label。")
    if "primary_label" not in df.columns or df["primary_label"].isnull().any():
        if df.empty: raise ValueError("错误: 合并/去噪后 DataFrame 为空。")
        else: raise ValueError("错误: DataFrame 缺少 'primary_label' 或存在空值...")

    if cfg.debug: cfg.update_debug_settings() # Cross-validation setup
    print("设置交叉验证...")
    if df["primary_label"].nunique() < cfg.n_fold:
        print(f"警告: 唯一标签数 ({df['primary_label'].nunique()}) 少于折数 ({cfg.n_fold}). 使用 KFold."); kf = KFold(n_splits=cfg.n_fold, shuffle=True, random_state=cfg.seed); split_iterator = kf.split(df)
    else: skf = StratifiedKFold(n_splits=cfg.n_fold, shuffle=True, random_state=cfg.seed); split_iterator = skf.split(df, df["primary_label"])

    oof_auc_scores = []
    for fold, (train_idx, val_idx) in enumerate(split_iterator): # Fold Training Loop
        if fold not in cfg.selected_folds: continue
        print(f'\n{"="*30} Fold {fold} {"="*30}')
        train_df = df.iloc[train_idx].reset_index(drop=True); val_df = df.iloc[val_idx].reset_index(drop=True)
        print("创建数据集...") # Create Datasets/DataLoaders
        train_dataset = BirdCLEFDatasetFromBatches(train_df, cfg, mode="train", hdf5_path=hdf5_filepath, available_keys=global_available_keys, unet_model=unet_denoiser)
        val_dataset = BirdCLEFDatasetFromBatches(val_df, cfg, mode="valid", hdf5_path=hdf5_filepath, available_keys=global_available_keys, unet_model=unet_denoiser)
        if len(train_dataset) == 0: print(f"错误: Fold {fold} 训练集为空。跳过。"); continue
        if len(val_dataset) == 0: print(f"警告: Fold {fold} 验证集为空。") # Continue without validation?
        train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size * 2, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

        model = BirdCLEFModel(cfg).to(cfg.device) # Initialize Model & Co.
        optimizer = get_optimizer(model, cfg); criterion = get_criterion(cfg); scheduler = get_scheduler(optimizer, cfg)

        start_epoch = 0; best_val_auc = 0.0 # Resume Training Setup
        checkpoint_path_format = os.path.join(cfg.OUTPUT_DIR, cfg.checkpoint_filename)
        checkpoint_path = checkpoint_path_format.format(model_name=cfg.model_name, fold=fold) # Uses correct model name
        if cfg.resume_training and os.path.exists(checkpoint_path):
            try: # --- Checkpoint Loading Logic (same as before) ---
                print(f"尝试恢复: {checkpoint_path}"); cp = torch.load(checkpoint_path, map_location=cfg.device)
                model_state = cp['model_state_dict']
                # Adjust for DataParallel/DDP if necessary
                is_parallel = isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel))
                if is_parallel: model.module.load_state_dict(model_state)
                else: model.load_state_dict(model_state)
                optimizer.load_state_dict(cp['optimizer_state_dict'])
                if scheduler and 'scheduler_state_dict' in cp and cp['scheduler_state_dict']:
                     try: scheduler.load_state_dict(cp['scheduler_state_dict'])
                     except Exception as e: print(f"警告：加载 Scheduler 状态出错: {e}")
                start_epoch = cp['epoch'] + 1; best_val_auc = cp.get('best_val_auc', 0.0)
                print(f"恢复成功，从 Epoch {start_epoch} 开始。最佳 AUC: {best_val_auc:.4f}")
                del cp, model_state; gc.collect(); torch.cuda.empty_cache()
            except Exception as e: print(f"加载检查点失败: {e}。从头训练。"); start_epoch = 0; best_val_auc = 0.0
        else: print(f"未找到检查点 {checkpoint_path} 或无需恢复。从 Epoch 0 开始。"); start_epoch = 0; best_val_auc = 0.0
        best_epoch = start_epoch - 1

        for epoch in range(start_epoch, cfg.epochs): # Epoch Loop
            print(f"\nEpoch {epoch+1}/{cfg.epochs}"); epoch_start_time = time.time()
            train_loss, train_auc = train_one_epoch(model, train_loader, optimizer, criterion, cfg.device, scheduler, cfg)
            val_loss, val_auc = validate(model, val_loader, criterion, cfg.device, cfg)
            if scheduler is not None: # Scheduler Step
                if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau): scheduler.step(val_auc)
                elif cfg.scheduler != "OneCycleLR": scheduler.step()
            epoch_time = time.time() - epoch_start_time; print(f"耗时: {epoch_time:.2f}s")
            print(f"训练 Loss: {train_loss:.4f}, AUC: {train_auc:.4f}"); print(f"验证 Loss: {val_loss:.4f}, AUC: {val_auc:.4f}")

            # --- Save Checkpoints (same logic, uses correct model name from cfg) ---
            latest_checkpoint_path = checkpoint_path_format.format(model_name=cfg.model_name, fold=fold)
            is_parallel = isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel))
            save_dict = {'epoch': epoch, 'model_state_dict': model.module.state_dict() if is_parallel else model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'best_val_auc': best_val_auc, 'current_val_auc': val_auc}
            if scheduler is not None: save_dict['scheduler_state_dict'] = scheduler.state_dict()
            torch.save(save_dict, latest_checkpoint_path)
            if val_auc > best_val_auc:
                best_val_auc = val_auc; best_epoch = epoch + 1; print(f"*** Fold {fold} 新最佳 AUC: {best_val_auc:.4f} at epoch {best_epoch} ***")
                best_model_path = os.path.join(cfg.OUTPUT_DIR, f"{cfg.model_name}_fold{fold}_best.pth")
                torch.save(model.module.state_dict() if is_parallel else model.state_dict(), best_model_path)
                print(f"已保存最佳模型权重到: {best_model_path}")

        print(f"\nFold {fold} 训练完成。最佳验证 AUC: {best_val_auc:.4f} (Epoch {best_epoch if best_epoch > -1 else 'N/A'})")
        oof_auc_scores.append(best_val_auc)
        print(f"Fold {fold} 结束，清理内存..."); del model, train_dataset, val_dataset, train_loader, val_loader, optimizer, criterion
        if scheduler is not None: del scheduler
        gc.collect(); torch.cuda.empty_cache() # End of Fold Cleanup

    if oof_auc_scores: # Final Results
        mean_oof_auc = np.mean(oof_auc_scores); print(f'\n{"="*30} 训练结束 {"="*30}')
        print(f"选定 Folds ({cfg.selected_folds}) OOF AUCs: {[f'{auc:.4f}' for auc in oof_auc_scores]}"); print(f"平均 OOF AUC: {mean_oof_auc:.4f}")
    else: print("\n无 Fold 完成，无法计算 OOF AUC。")
    if TF_AVAILABLE and cfg.use_unet_denoiser and unet_denoiser is not None: # Optional TF Cleanup
        try: tf.keras.backend.clear_session(); print("TensorFlow Keras session cleared."); del unet_denoiser; gc.collect()
        except Exception as e: print(f"清理 TensorFlow session 时出错: {e}")


# --- Helper Functions (get_optimizer, get_scheduler, get_criterion) (与之前版本相同) ---
def get_optimizer(model, cfg):
    if cfg.optimizer == "AdamW": optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == "Adam": optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    else: raise ValueError(f"不支持优化器: {cfg.optimizer}")
    return optimizer
def get_scheduler(optimizer, cfg):
    if cfg.scheduler == "CosineAnnealingLR": scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.T_max, eta_min=cfg.min_lr)
    elif cfg.scheduler == "ReduceLROnPlateau": scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=3, min_lr=cfg.min_lr, verbose=True)
    elif cfg.scheduler == "OneCycleLR": print("OneCycleLR 需在循环内初始化。返回 None。"); scheduler = None # Placeholder
    elif cfg.scheduler is None: scheduler = None
    else: raise ValueError(f"不支持调度器: {cfg.scheduler}")
    return scheduler
def get_criterion(cfg):
    if cfg.criterion == "BCEWithLogitsLoss": criterion = nn.BCEWithLogitsLoss()
    elif cfg.criterion == "FocalLoss": print(f"使用 FocalLoss (alpha={cfg.focal_loss_alpha}, gamma={cfg.focal_loss_gamma})"); criterion = FocalLoss(alpha=cfg.focal_loss_alpha, gamma=cfg.focal_loss_gamma)
    else: raise ValueError(f"不支持损失函数: {cfg.criterion}")
    return criterion


# --- 主程序入口 ---
if __name__ == "__main__":
    print(f"初始化配置 (RegNet: {CFG.model_name})...") #<--- 修改: Mention RegNet
    cfg = CFG()

    if cfg.use_unet_denoiser: # Check U-Net path if enabled
        if not hasattr(cfg, 'unet_model_path') or not cfg.unet_model_path: print("警告: U-Net 已启用但未配置 unet_model_path。禁用 U-Net。"); cfg.use_unet_denoiser = False
        elif TF_AVAILABLE: print(f"配置的 U-Net 模型路径: {cfg.unet_model_path}")
        else: print("警告: U-Net 已启用但 TensorFlow 不可用。禁用 U-Net。"); cfg.use_unet_denoiser = False

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    print(f"输出目录: {cfg.OUTPUT_DIR}"); print(f"模型: {cfg.model_name}, Batch Size: {cfg.batch_size}"); print(f"设备: {cfg.device}")

    print("开始训练流程...")
    run_training(cfg)
    print("训练流程结束。")