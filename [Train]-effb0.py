# -*- coding: utf-8 -*-
"""
训练脚本 for BirdCLEF 2025 - EfficientNet B0

基于预计算的多批次梅尔频谱图进行训练。
数据存储在 /kaggle/input/zwy-bird/precomputed_melspec_batch*.npy
参考脚本: [Train]-EfficientNet B0 Pytorch .py
"""
"""
输出什么时候保存？

1.  **最新检查点 (`..._latest.pth`)**:
    *   **何时保存**: 在 **每个 Epoch 结束时** 都会保存或更新一次。
    *   **保存内容**: 包含恢复训练所需的完整信息，包括模型权重、优化器状态、学习率调度器状态、当前 Epoch 数、以及记录的最佳验证 AUC 等。
    *   **目的**: 主要用于**断点续练**。如果训练中断，可以从这个文件恢复。
    *   **文件名**: 由 `cfg.checkpoint_filename` 定义，例如 `efficientnet_b0_fold0_latest.pth`。

2.  **最佳模型 (`..._best.pth`)**:
    *   **何时保存**: 只有当**当前 Epoch 的验证集 AUC (Area Under Curve) 分数 高于 此 Fold 之前所有 Epoch 的最佳 AUC 分数时**，才会保存或更新。
    *   **保存内容**: 默认只保存了模型的权重 (`model.state_dict()` 或 `model.module.state_dict()`)。脚本中也注释掉了保存完整检查点的选项。只保存权重通常用于后续的推理或评估。
    *   **目的**: 保存**验证集上表现最好**的模型，通常用于最终的预测或模型集成。
    *   **文件名**: 例如 `efficientnet_b0_fold0_best.pth`。

这两个文件都会被保存在 `cfg.OUTPUT_DIR` 指定的目录中，默认是 `/kaggle/working/`。

简单来说：

*   **每轮结束**存一个最新的进度 (`_latest.pth`)。
*   **表现有提升时**存一个最好的模型 (`_best.pth`)。

"""
import os
import random
import gc
import time
import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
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

warnings.filterwarnings("ignore")


# --- 配置 (CFG) ---
class CFG:
    # 基本设置
    seed = 42
    debug = False  # 是否开启 Debug 模式 (少量数据, 短 epoch)
    apex = True  # 是否使用 Apex 进行混合精度训练
    print_freq = 100  # 打印频率
    num_workers = 8  # DataLoader 使用的进程数

    # 路径设置
    OUTPUT_DIR = "kaggle/working/"  # 模型和日志输出目录
    train_csv = "kaggle/myinput/birdclef-2025/train.csv"  # 训练标签 CSV 文件
    taxonomy_csv = "kaggle/myinput/birdclef-2025/taxonomy.csv"  # 物种分类 CSV 文件
    # !!! 修改为 HDF5 文件所在的目录 !!!
    INPUT_SPEC_DIR = "kaggle/myinput/birdmap/"  # <--- 修改：HDF5 文件所在目录
    HDF5_FILENAME = "all_spectrograms.h5"  # <--- 新增：HDF5 文件名

    # 例如: /kaggle/input/your-hdf5-dataset-dir/

    # 模型设置
    model_name = "efficientnet_b0"  # 使用的模型名称 (来自 timm)
    pretrained = True  # 是否加载 timm 提供的预训练权重
    in_channels = 1  # 输入通道数 (灰度梅尔频谱图为 1)
    num_classes = 182  # 目标类别数 (后面会根据 taxonomy.csv 动态确定)

    # 数据集设置 (因为是预计算好的，所以不需要音频处理参数)
    TARGET_SHAPE = (256, 256)  # 预计算频谱图的目标形状 (需要与预计算时一致)

    # 训练设置
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = 10  # 训练轮数
    batch_size = 128  # 批处理大小
    criterion = "BCEWithLogitsLoss"  # 损失函数 (多标签分类常用)

    # --- 新增：断点续练设置 ---
    resume_training = True  # 是否尝试从检查点恢复训练
    checkpoint_filename = "{model_name}_fold{fold}_latest.pth"  # 检查点文件名格式
    # --- 结束新增 ---

    # 交叉验证设置
    n_fold = 5  # 交叉验证折数
    selected_folds = [0]  # 选择训练的折数 (例如 [0, 1, 2, 3, 4] 训练所有折)

    # 优化器设置
    optimizer = "AdamW"  # 优化器类型
    lr = 1e-3  # 学习率 (AdamW 的推荐值，可以调整)
    weight_decay = 1e-5  # 权重衰减

    # 学习率调度器设置
    scheduler = "CosineAnnealingLR"  # 学习率调度器类型
    min_lr = 1e-6  # 最小学习率 (用于 CosineAnnealingLR)
    T_max = epochs  # CosineAnnealingLR 的周期 (通常设为 epochs)

    # 数据增强设置 (在 Dataset 中实现)
    aug_prob = 0.5  # 应用频谱图增强的概率
    mixup_alpha = 0.5  # Mixup 参数 (0 表示不使用 Mixup，使用可以0.5)

    def update_debug_settings(self):
        """如果 debug=True, 则减少 epochs 和 folds"""
        if self.debug:
            self.epochs = 2
            self.selected_folds = [0]
            self.batch_size = 16  # Debug 时减小 batch size


# --- 工具函数 ---
def set_seed(seed=42):
    """设置随机种子以保证可复现性"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def calculate_auc(targets, outputs):
    """计算多标签分类的平均 AUC"""
    num_classes = targets.shape[1]
    aucs = []

    # 计算概率 (Sigmoid)
    probs = 1 / (1 + np.exp(-outputs))

    for i in range(num_classes):
        # 检查该类别是否有正样本
        if (
            np.sum(targets[:, i]) > 0 and np.sum(1 - targets[:, i]) > 0
        ):  # 需要正负样本才能计算 AUC
            try:
                class_auc = roc_auc_score(targets[:, i], probs[:, i])
                aucs.append(class_auc)
            except ValueError as e:
                # print(f"计算类别 {i} 的 AUC 时出错: {e}") # 可以取消注释以调试
                pass  # 如果某个类别无法计算 AUC，则跳过

    return np.mean(aucs) if aucs else 0.0  # 如果没有可计算的 AUC，返回 0


# --- !!! 修改：将索引构建移出类外作为辅助函数 (适配 HDF5) !!! ---
def build_sample_index(hdf5_path):
    """打开 HDF5 文件，读取所有顶层 keys (假设 keys 直接对应样本名)。"""
    available_keys = []
    print(f"正在从 HDF5 文件建立样本索引: {hdf5_path}...")
    try:
        with h5py.File(hdf5_path, "r") as f:
            # 假设样本数据直接存储在 HDF5 文件的根目录下，以样本名为 key
            available_keys = list(f.keys())
        print(f"从 HDF5 文件成功读取 {len(available_keys)} 个 keys。")
    except Exception as e:
        print(f"读取 HDF5 文件 {hdf5_path} 时出错: {e}")
        raise  # 如果无法读取索引，则抛出错误
    return available_keys


# --- 数据集类 (BirdCLEFDatasetFromBatches) ---
class BirdCLEFDatasetFromBatches(Dataset):
    """
    从单个 HDF5 文件加载梅尔频谱图的数据集类。
    接收 HDF5 文件路径和可用的样本 keys。
    """

    # --- 修改：接收 hdf5_path 和 available_keys ---
    def __init__(self, df, cfg, mode="train", hdf5_path=None, available_keys=None):
        """
        Args:
            df (pd.DataFrame): 包含样本信息 (filename, primary_label 等) 的 DataFrame。
            cfg (CFG): 配置对象。
            mode (str): 'train' 或 'valid'/'test'。
            hdf5_path (str, optional): HDF5 文件的完整路径。
            available_keys (list, optional): HDF5 文件中包含的样本 keys 列表。
        """
        self.df = df.copy()
        self.cfg = cfg
        self.mode = mode
        self.hdf5_path = hdf5_path  # <--- 存储 HDF5 文件路径
        self.available_keys = (
            set(available_keys) if available_keys is not None else set()
        )  # <--- 存储可用 keys

        # --- 检查输入 ---
        if self.hdf5_path is None or not os.path.exists(self.hdf5_path):
            raise FileNotFoundError(
                f"错误：HDF5 文件未提供或不存在于路径 {self.hdf5_path}"
            )
        if not self.available_keys:
            print("警告：提供的 available_keys 为空。")

        # 加载分类信息
        taxonomy_df = pd.read_csv(self.cfg.taxonomy_csv)
        self.species_ids = taxonomy_df["primary_label"].tolist()
        self.num_classes = len(self.species_ids)
        self.label_to_idx = {label: idx for idx, label in enumerate(self.species_ids)}

        # --- 根据 HDF5 文件中的 keys 过滤 DataFrame ---
        self._filter_df_by_keys()

        # 检查传入的 df 是否确实有 samplename (过滤后检查)
        if "samplename" not in self.df.columns:
            raise ValueError("错误: DataFrame (过滤后) 必须包含 'samplename' 列！")

        if cfg.debug and mode == "train":  # Debug 模式下减少训练数据量
            sample_size = min(1000, len(self.df))
            self.df = self.df.sample(sample_size, random_state=cfg.seed).reset_index(
                drop=True
            )
            print(f"Debug模式：使用 {len(self.df)} 个训练样本")

    # --- 移除 _build_index 方法 ---
    # def _build_index(self): ... # 不再需要

    # --- 修改：根据 HDF5 keys 过滤 DataFrame ---
    def _filter_df_by_keys(self, key_column="samplename"):
        """使用 HDF5 文件中的可用 keys 过滤 DataFrame。"""
        original_len = len(self.df)
        if key_column in self.df.columns:
            # 使用 self.available_keys 进行过滤
            self.df = self.df[
                self.df[key_column].isin(self.available_keys)
            ].reset_index(drop=True)
            filtered_len = len(self.df)
            if filtered_len < original_len:
                print(
                    f"过滤完成: 从 {original_len} 个样本中移除了 {original_len - filtered_len} 个在 HDF5 文件中找不到 key 的样本。剩余 {filtered_len} 个样本。"
                )
            if filtered_len == 0:
                print(
                    f"警告: 过滤后数据集为空！请检查 '{key_column}' 列与 HDF5 文件 key 是否匹配。"
                )
        else:
            print(
                f"警告: DataFrame 中缺少用于过滤的列 '{key_column}'。跳过基于 HDF5 keys 的过滤。"
            )

    def __len__(self):
        return len(self.df)

    # --- 移除 _load_batch 方法 ---
    # def _load_batch(self, batch_path): ... # 不再需要

    # --- 修改：从 HDF5 文件读取数据 ---
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        samplename = row["samplename"]

        spec = None
        if samplename in self.available_keys:
            try:
                # 在 __getitem__ 中打开 HDF5 文件以兼容多进程 DataLoader
                # 注意：这可能会有性能开销，如果非常慢，需要考虑其他策略（如在 worker_init_fn 中打开）
                with h5py.File(self.hdf5_path, "r") as hf:
                    if samplename in hf:
                        spec = hf[samplename][:]  # 读取数据
                    else:
                        # 理论上不应发生，因为已经过滤过
                        print(
                            f"严重警告: key '{samplename}' 在 available_keys 中但不在 HDF5 文件内！"
                        )
                        spec = np.zeros(self.cfg.TARGET_SHAPE, dtype=np.float32)

            except Exception as e:
                print(f"从 HDF5 文件读取样本 {samplename} 时出错: {e}")
                spec = np.zeros(self.cfg.TARGET_SHAPE, dtype=np.float32)
        else:
            # 理论上不应该发生，因为我们已经根据 HDF5 keys 过滤了 df
            print(f"警告: 样本 {samplename} 在 HDF5 可用 keys 中找不到！返回空频谱图。")
            spec = np.zeros(self.cfg.TARGET_SHAPE, dtype=np.float32)

        # 确保频谱图是正确的形状和类型
        if spec is not None and spec.shape != self.cfg.TARGET_SHAPE:
            try:
                spec = cv2.resize(
                    spec, self.cfg.TARGET_SHAPE, interpolation=cv2.INTER_LINEAR
                )
            except Exception as e:
                print(f"错误: 调整样本 {samplename} 大小时出错 ({e})。返回空频谱图。")
                spec = np.zeros(self.cfg.TARGET_SHAPE, dtype=np.float32)
        elif spec is None:  # 如果读取失败则创建零数组
            spec = np.zeros(self.cfg.TARGET_SHAPE, dtype=np.float32)

        spec = torch.tensor(spec.astype(np.float32)).unsqueeze(0)  # 添加通道维度

        # 应用数据增强 (仅训练模式)
        if self.mode == "train" and random.random() < self.cfg.aug_prob:
            spec = self.apply_spec_augmentations(spec)

        # 编码标签 (应用新的权重逻辑)
        target = self.encode_label(
            row["primary_label"], row.get("secondary_labels")
        )  # 使用 .get 处理可wo能不存在的列

        return {
            "melspec": spec,
            "target": torch.tensor(target, dtype=torch.float32),
            "samplename": samplename,  # 或其他你需要的元数据
        }

    def apply_spec_augmentations(self, spec):
        """对频谱图应用增强 (例如 Time/Frequency Masking)"""
        # 1. 时间掩码 (水平条纹) - XY masking中的Y方向
        if random.random() < 0.5:
            num_masks = random.randint(1, 3)
            for _ in range(num_masks):
                width = random.randint(5, 20)
                start = random.randint(0, spec.shape[2] - width)
                spec[0, :, start : start + width] = 0

        # 2. 频率掩码 (垂直条纹) - XY masking中的X方向
        if random.random() < 0.5:
            num_masks = random.randint(1, 3)
            for _ in range(num_masks):
                height = random.randint(5, 20)
                start = random.randint(0, spec.shape[1] - height)
                spec[0, start : start + height, :] = 0

        # 3. 随机亮度/对比度调整
        if random.random() < 0.5:
            gain = random.uniform(0.8, 1.2)
            bias = random.uniform(-0.1, 0.1)
            spec = spec * gain + bias
            spec = torch.clamp(spec, 0, 1)

        # 4. 水平cutmix (根据2024年第一名方案添加)
        if random.random() < 0.3:  # 30%的概率应用
            cut_width = random.randint(5, int(spec.shape[2] * 0.3))  # 最多切30%宽度
            cut_start = random.randint(0, spec.shape[2] - cut_width)

            # 将切出的部分水平镜像翻转
            spec[0, :, cut_start : cut_start + cut_width] = torch.flip(
                spec[0, :, cut_start : cut_start + cut_width], dims=[-1]
            )

        return spec

    def encode_label(self, primary_label, secondary_labels=None):
        """
        将主标签和次要标签编码为目标向量。
        如果存在次要标签，主标签权重0.5，剩余0.5平均分配给次要标签。
        """
        target = np.zeros(self.num_classes, dtype=np.float32)
        valid_secondary = []

        # 解析次要标签
        # 修复 Linter Error: 确保列表格式正确
        if (
            secondary_labels is not None
            and secondary_labels != [""]
            and not pd.isna(secondary_labels)
        ):
            if isinstance(secondary_labels, str):
                try:
                    # 尝试解析字符串形式的列表
                    parsed_labels = eval(secondary_labels)
                    if isinstance(parsed_labels, list):
                        secondary_labels = parsed_labels
                    else:
                        secondary_labels = []  # 解析结果不是列表，视为空
                except:
                    secondary_labels = []  # 解析失败则视为空

            if isinstance(secondary_labels, list):
                # 筛选出有效的次要标签
                valid_secondary = [
                    l for l in secondary_labels if l in self.label_to_idx
                ]

        # 根据是否有有效的次要标签来分配权重
        if primary_label in self.label_to_idx:
            primary_idx = self.label_to_idx[primary_label]
            if valid_secondary:
                # 有次要标签：主标签权重 0.5
                target[primary_idx] = 0.5
                # 剩余 0.5 平均分配给次要标签
                # 确保除数不为零
                if len(valid_secondary) > 0:
                    sec_weight = 0.5 / len(valid_secondary)
                else:
                    sec_weight = 0  # 不应该发生，但作为保险

                for label in valid_secondary:
                    # 注意：如果次要标签和主标签相同，这里会覆盖主标签的0.5权重
                    # 如果不希望覆盖，可以用 max(target[...], sec_weight) 或其他逻辑
                    target[
                        self.label_to_idx[label]
                    ] += sec_weight  # 使用 += 避免覆盖主标签权重（如果次要标签包含主标签）
                # 修正可能存在的重复标签累加问题（例如主标签也在次要里）
                target[primary_idx] = max(
                    target[primary_idx], 0.5
                )  # 确保主标签权重至少为0.5
                # 归一化（可选，但推荐，以防权重总和略超1）
                # current_sum = target.sum()
                # if current_sum > 1e-6: # 避免除以零
                #     target = target / current_sum

            else:
                # 没有次要标签：主标签权重 1.0
                target[primary_idx] = 1.0

        elif valid_secondary:  # 如果主标签无效，但有次要标签
            print(
                f"警告: 主标签 '{primary_label}' 无效，但存在有效的次要标签。仅分配次要标签权重。"
            )
            # 可以选择将所有权重 (1.0) 分配给次要标签
            if len(valid_secondary) > 0:
                sec_weight = 1.0 / len(valid_secondary)
            else:
                sec_weight = 0
            for label in valid_secondary:
                target[self.label_to_idx[label]] = sec_weight

        return target


# --- 模型类 (BirdCLEFModel) ---
class BirdCLEFModel(nn.Module):
    """
    使用 timm 库创建的 EfficientNet B0 模型。
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # 动态获取类别数
        taxonomy_df = pd.read_csv(cfg.taxonomy_csv)
        self.num_classes = len(taxonomy_df)
        self.cfg.num_classes = self.num_classes  # 更新 CFG 中的 num_classes

        self.backbone = timm.create_model(
            cfg.model_name,
            pretrained=cfg.pretrained,
            in_chans=cfg.in_channels,
            drop_rate=0.2,  # 可以调整
            drop_path_rate=0.2,  # 可以调整
        )

        # 获取 backbone 输出特征维度并替换分类器
        if hasattr(self.backbone, "classifier"):
            backbone_out = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
        elif hasattr(self.backbone, "fc"):
            backbone_out = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            # 尝试通用的 get_classifier() 方法
            try:
                backbone_out = self.backbone.get_classifier().in_features
                self.backbone.reset_classifier(0, "")  # 移除分类器
            except AttributeError:
                # 如果以上都不行，可能需要针对特定模型结构进行调整
                # 或者检查 timm 的文档
                raise ValueError(
                    f"无法自动确定模型 {cfg.model_name} 的输出特征维度或移除分类器。"
                )

        self.pooling = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.classifier = nn.Linear(backbone_out, self.num_classes)  # 最终分类层

        # Mixup 相关 (如果启用)
        self.mixup_enabled = hasattr(cfg, "mixup_alpha") and cfg.mixup_alpha > 0
        if self.mixup_enabled:
            self.mixup_alpha = cfg.mixup_alpha

    def forward(self, x, targets=None):
        """模型前向传播"""
        # Mixup 处理 (如果启用且在训练模式)
        if self.training and self.mixup_enabled and targets is not None:
            mixed_x, targets_a, targets_b, lam = self.mixup_data(x, targets)
            x = mixed_x
        else:
            targets_a, targets_b, lam = None, None, None  # 确保定义了这些变量

        # === 修改：显式调用 forward_features ===
        features = self.backbone.forward_features(x)
        # 现在 features 的形状应该是 (B, C, H, W), 例如 (B, 1280, 8, 8)

        # 如果 backbone 输出是字典 (某些 timm 模型会这样，虽然 forward_features 通常不会)
        if isinstance(features, dict):
            features = features["features"]  # 或其他合适的 key

        # 应用池化和展平
        pooled_features = self.pooling(features).flatten(1)  # 形状变为 (B, C)
        logits = self.classifier(
            pooled_features
        )  # 通过分类器得到 logits (C 应该等于 1280)

        # 如果启用了 Mixup，计算混合损失
        if self.training and self.mixup_enabled and targets is not None:
            # 确保 mixup_criterion 定义在类中
            loss = self.mixup_criterion(
                F.binary_cross_entropy_with_logits,  # 使用 nn.functional
                logits,
                targets_a,
                targets_b,
                lam,
            )
            return logits, loss

        # 如果没有 Mixup 或在评估模式，只返回 logits
        return logits

    # --- Mixup 辅助函数 (如果启用 Mixup) ---
    def mixup_data(self, x, targets):
        """应用 Mixup"""
        if self.mixup_alpha > 0:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        else:
            lam = 1.0

        batch_size = x.size(0)
        indices = torch.randperm(batch_size).to(x.device)

        mixed_x = lam * x + (1 - lam) * x[indices]
        targets_a, targets_b = targets, targets[indices]
        return mixed_x, targets_a, targets_b, lam

    def mixup_criterion(self, criterion, pred, y_a, y_b, lam):
        """计算 Mixup 损失"""
        return lam * criterion(pred, y_a, reduction="mean") + (1 - lam) * criterion(
            pred, y_b, reduction="mean"
        )


# --- 训练与验证循环 ---
def train_one_epoch(
    model, loader, optimizer, criterion, device, scheduler=None, cfg=None
):
    """训练一个 epoch"""
    model.train()
    losses = []
    all_targets = []
    all_outputs = []

    pbar = tqdm(enumerate(loader), total=len(loader), desc="训练中")
    for step, batch in pbar:
        inputs = batch["melspec"].to(device)
        targets = batch["target"].to(device)

        optimizer.zero_grad()

        # 处理 Mixup (如果模型返回 logits 和 loss)
        if hasattr(cfg, "mixup_alpha") and cfg.mixup_alpha > 0:
            logits, loss = model(inputs, targets)
        else:
            logits = model(inputs)
            loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()

        # 如果使用 OneCycleLR，则每个 step 更新 scheduler
        if scheduler is not None and cfg.scheduler == "OneCycleLR":
            scheduler.step()

        losses.append(loss.item())
        all_outputs.append(logits.detach().cpu().numpy())
        all_targets.append(targets.detach().cpu().numpy())

        pbar.set_postfix(
            {
                "loss": np.mean(losses[-10:]) if losses else 0,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

    # 计算 epoch 的平均损失和 AUC
    avg_loss = np.mean(losses)
    all_outputs = np.concatenate(all_outputs)
    all_targets = np.concatenate(all_targets)
    auc = calculate_auc(all_targets, all_outputs)  # 现在调用补全的函数
    return avg_loss, auc  # 返回平均损失和 AUC


def validate(model, loader, criterion, device):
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

            logits = model(inputs)
            loss = criterion(logits, targets)

            losses.append(loss.item())
            all_outputs.append(logits.detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())

            pbar.set_postfix({"loss": np.mean(losses[-10:]) if losses else 0})

    # 计算验证集的平均损失和 AUC
    avg_loss = np.mean(losses)
    all_outputs = np.concatenate(all_outputs)
    all_targets = np.concatenate(all_targets)
    auc = calculate_auc(all_targets, all_outputs)  # 现在调用补全的函数
    return avg_loss, auc  # 返回平均损失和 AUC


# --- 主训练函数 ---
def run_training(cfg):
    """执行完整的训练流程 (包括交叉验证)"""
    set_seed(cfg.seed)

    # --- 优化：构建 HDF5 文件路径并获取 keys ---
    hdf5_filepath = os.path.join(cfg.INPUT_SPEC_DIR, cfg.HDF5_FILENAME)
    print(f"目标 HDF5 文件路径: {hdf5_filepath}")

    if not os.path.exists(hdf5_filepath):
        raise FileNotFoundError(f"指定的 HDF5 文件不存在: {hdf5_filepath}")

    # 构建全局索引 (从 HDF5 文件获取 keys)
    global_available_keys = build_sample_index(hdf5_filepath)

    if not global_available_keys:
        raise ValueError("未能从 HDF5 文件中加载 keys 或构建索引！")
    print(f"全局索引构建完成，包含 {len(global_available_keys)} 个唯一样本 key。")

    # --- !!! 关键步骤：解析 key 以获取原始文件名 !!! ---
    # (这部分逻辑保持不变，但现在基于 global_available_keys)
    def parse_key_to_filename_example1(key):
        # ... (你的解析逻辑保持不变) ...
        parts = key.split("_chunk_")[0]
        if "-" not in parts:
            return None
        dirname, basename = parts.split("-", 1)
        return f"{dirname}/{basename}.ogg"

    parsed_data = []
    for key in tqdm(global_available_keys, desc="解析 Keys"):
        try:
            original_filename = parse_key_to_filename_example1(key)
            if original_filename:
                parsed_data.append(
                    {"samplename": key, "original_filename_parsed": original_filename}
                )
        except Exception as e:
            print(f"解析 key '{key}' 时出错: {e}")

    if not parsed_data:
        raise ValueError("解析 key 失败，无法创建 key DataFrame。请检查解析逻辑！")

    key_df = pd.DataFrame(parsed_data)
    # ... (加载 original_train_df, 合并 df 的逻辑保持不变) ...
    original_train_df = pd.read_csv(cfg.train_csv)
    df = pd.merge(
        key_df,
        original_train_df,
        left_on="original_filename_parsed",
        right_on="filename",
        how="left",
    )
    # ... (检查 missing_labels 和 primary_label 的逻辑保持不变) ...
    missing_labels = df["primary_label"].isnull().sum()
    if missing_labels > 0:
        print(f"警告: 合并后发现 {missing_labels} 行缺少 primary_label。")
    if "primary_label" not in df.columns or df["primary_label"].isnull().any():
        raise ValueError("错误: 合并后 DataFrame 缺少 'primary_label' 或存在空值...")

    # --- (交叉验证设置，分层/非分层逻辑保持不变) ---
    if cfg.debug:
        cfg.update_debug_settings()
        print("Debug 模式已启用。")
    if df["primary_label"].nunique() < cfg.n_fold:
        print(
            f"警告: 不同主标签数 ({df['primary_label'].nunique()}) 少于折数 ({cfg.n_fold})..."
        )
        from sklearn.model_selection import KFold

        kf = KFold(n_splits=cfg.n_fold, shuffle=True, random_state=cfg.seed)
        split_iterator = kf.split(df)
    else:
        skf = StratifiedKFold(n_splits=cfg.n_fold, shuffle=True, random_state=cfg.seed)
        split_iterator = skf.split(df, df["primary_label"])

    oof_auc_scores = []

    for fold, (train_idx, val_idx) in enumerate(split_iterator):
        if fold not in cfg.selected_folds:
            continue

        print(f'\n{"="*30} Fold {fold} {"="*30}')
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)

        # --- 修改：创建 Dataset 时传递 HDF5 路径和 keys ---
        print("创建训练数据集 (从 HDF5)...")
        train_dataset = BirdCLEFDatasetFromBatches(
            train_df,
            cfg,
            mode="train",
            hdf5_path=hdf5_filepath,
            available_keys=global_available_keys,
        )
        print("创建验证数据集 (从 HDF5)...")
        val_dataset = BirdCLEFDatasetFromBatches(
            val_df,
            cfg,
            mode="valid",
            hdf5_path=hdf5_filepath,
            available_keys=global_available_keys,
        )

        # ... (检查数据集是否为空，创建 DataLoader, 初始化模型, 加载检查点等逻辑保持不变) ...
        if len(train_dataset) == 0 or len(val_dataset) == 0:
            print(f"错误: Fold {fold} 的训练或验证数据集在过滤后为空。跳过此 Fold。")
            continue

        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.batch_size,
            shuffle=True,  # <--- 训练时通常需要 shuffle
            num_workers=cfg.num_workers,
            pin_memory=True,
            drop_last=True,
            # worker_init_fn=worker_init_fn # 如果 HDF5 读取慢，可以考虑此项
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.batch_size * 2,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )

        model = BirdCLEFModel(cfg).to(cfg.device)
        optimizer = get_optimizer(model, cfg)
        criterion = get_criterion(cfg)
        scheduler = get_scheduler(optimizer, cfg)

        start_epoch = 0
        best_val_auc = 0.0
        checkpoint_path = os.path.join(
            cfg.OUTPUT_DIR,
            cfg.checkpoint_filename.format(model_name=cfg.model_name, fold=fold),
        )

        if cfg.resume_training and os.path.exists(checkpoint_path):
            # ... (检查点加载逻辑不变) ...
            try:
                checkpoint = torch.load(checkpoint_path, map_location=cfg.device)
                model.load_state_dict(checkpoint["model_state_dict"])
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                if (
                    scheduler
                    and "scheduler_state_dict" in checkpoint
                    and checkpoint["scheduler_state_dict"]
                ):
                    try:
                        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                    except Exception as scheduler_load_error:
                        print(
                            f"警告：加载 Scheduler 状态时出错: {scheduler_load_error}"
                        )
                start_epoch = checkpoint["epoch"] + 1
                best_val_auc = checkpoint.get("best_val_auc", 0.0)
                print(
                    f"恢复成功，从 Epoch {start_epoch} 开始。之前最佳 AUC: {best_val_auc:.4f}"
                )
                del checkpoint
                gc.collect()
                if cfg.device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                print(f"加载检查点失败: {e}。从头开始训练。")
                start_epoch = 0
                best_val_auc = 0.0
        else:
            if cfg.resume_training:
                print(f"未找到检查点 {checkpoint_path} 或无效。")
            print(f"从 Epoch 0 开始训练。")
            start_epoch = 0
            best_val_auc = 0.0

        best_epoch = start_epoch - 1

        for epoch in range(start_epoch, cfg.epochs):
            # ... (Epoch 训练、验证、保存检查点和最佳模型的逻辑保持不变) ...
            print(f"\nEpoch {epoch+1}/{cfg.epochs}")
            epoch_start_time = time.time()
            train_loss, train_auc = train_one_epoch(
                model, train_loader, optimizer, criterion, cfg.device, scheduler, cfg
            )
            val_loss, val_auc = validate(model, val_loader, criterion, cfg.device)
            if scheduler is not None:
                if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_auc)
                elif cfg.scheduler != "OneCycleLR":
                    scheduler.step()

            epoch_time = time.time() - epoch_start_time
            print(f"耗时: {epoch_time:.2f}s")
            print(f"训练损失: {train_loss:.4f}, 训练 AUC: {train_auc:.4f}")
            print(f"验证损失: {val_loss:.4f}, 验证 AUC: {val_auc:.4f}")

            latest_checkpoint_path = os.path.join(
                cfg.OUTPUT_DIR,
                cfg.checkpoint_filename.format(model_name=cfg.model_name, fold=fold),
            )
            save_dict = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_auc": best_val_auc,
                "current_val_auc": val_auc,
            }
            if scheduler is not None:
                save_dict["scheduler_state_dict"] = scheduler.state_dict()
            torch.save(save_dict, latest_checkpoint_path)

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch + 1
                print(
                    f"*** Fold {fold} 新最佳 AUC: {best_val_auc:.4f} at epoch {best_epoch} ***"
                )
                best_model_path = os.path.join(
                    cfg.OUTPUT_DIR, f"{cfg.model_name}_fold{fold}_best.pth"
                )
                torch.save(model.state_dict(), best_model_path)
                print(f"已保存最佳模型权重到: {best_model_path}")

        print(
            f"\nFold {fold} 训练完成。最佳验证 AUC: {best_val_auc:.4f} (Epoch {best_epoch if best_epoch > 0 else 'N/A'})"
        )
        oof_auc_scores.append(best_val_auc)

        print(f"Fold {fold} 结束，清理内存...")
        del (
            model,
            train_dataset,
            val_dataset,
            train_loader,
            val_loader,
            optimizer,
            criterion,
        )
        if scheduler is not None:
            del scheduler
        gc.collect()
        if cfg.device == "cuda":
            torch.cuda.empty_cache()

    # --- (打印 OOF AUC 结果逻辑保持不变) ---
    if oof_auc_scores:
        mean_oof_auc = np.mean(oof_auc_scores)
        print(f'\n{"="*30} 训练结束 {"="*30}')
        print(
            f"所有选定 Folds ({cfg.selected_folds}) 的 OOF AUC 分数: {oof_auc_scores}"
        )
        print(f"平均 OOF AUC: {mean_oof_auc:.4f}")
    else:
        print("\n没有 Fold 被训练或完成，无法计算 OOF AUC。")


# --- Helper Functions (get_optimizer, get_scheduler, get_criterion 保持不变) ---
def get_optimizer(model, cfg):
    """根据配置返回优化器实例"""
    if cfg.optimizer == "AdamW":
        optimizer = optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
    elif cfg.optimizer == "Adam":
        optimizer = optim.Adam(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
    # 可以根据需要添加 SGD 等其他优化器选项
    # elif cfg.optimizer == 'SGD':
    #     optimizer = optim.SGD(
    #         model.parameters(),
    #         lr=cfg.lr,
    #         momentum=0.9,
    #         weight_decay=cfg.weight_decay
    #     )
    else:
        raise ValueError(f"不支持的优化器: {cfg.optimizer}")
    return optimizer


def get_scheduler(optimizer, cfg):
    """根据配置返回学习率调度器实例"""
    if cfg.scheduler == "CosineAnnealingLR":
        scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.T_max, eta_min=cfg.min_lr
        )
    elif cfg.scheduler == "ReduceLROnPlateau":
        scheduler = lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",  # 通常监控验证集 AUC，所以用 max
            factor=0.5,  # 学习率衰减因子
            patience=2,  # 多少个 epoch AUC 没有提升则降低学习率
            min_lr=cfg.min_lr,
            verbose=True,
        )
    # 可以根据需要添加 StepLR 等其他调度器选项
    # elif cfg.scheduler == 'StepLR':
    #     scheduler = lr_scheduler.StepLR(
    #         optimizer,
    #         step_size=cfg.epochs // 3,
    #         gamma=0.5
    #     )
    elif cfg.scheduler == "OneCycleLR":
        # OneCycleLR 需要在每个 step 更新，特殊处理
        # 初始化在主训练循环中进行
        scheduler = None
    elif cfg.scheduler is None:
        scheduler = None
    else:
        raise ValueError(f"不支持的调度器: {cfg.scheduler}")
    return scheduler


def get_criterion(cfg):
    """根据配置返回损失函数实例"""
    if cfg.criterion == "BCEWithLogitsLoss":
        criterion = nn.BCEWithLogitsLoss()
    # 可以根据需要添加 CrossEntropyLoss 等其他损失函数选项
    # elif cfg.criterion == 'CrossEntropyLoss':
    #     criterion = nn.CrossEntropyLoss()
    else:
        raise ValueError(f"不支持的损失函数: {cfg.criterion}")
    return criterion


# --- 主程序入口 (保持不变) ---
if __name__ == "__main__":
    print("初始化配置...")
    cfg = CFG()
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    print("开始训练流程...")
    run_training(cfg)
    print("训练流程结束。")
