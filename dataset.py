import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import librosa
import cv2

import pickle
import random


class Config:
    def __init__(self):
        # 其他配置参数...
        self.FS = 32000  # 采样率
        self.taxonomy_csv = "/kaggle/input/birdclef-2025/taxonomy.csv"
        self.train_datadir = "/kaggle/input/birdclef-2025/train_audio"
        self.voice_data_path = (
            "/kaggle/input/humen-voice/train_voice_data.pkl"  # 人声数据文件路径
        )

        # 预计算相关参数
        self.INPUT_SPEC_DIR = "/kaggle/input/zwy-bird"  # 预计算频谱图输入目录
        self.OUTPUT_DIR = "/kaggle/working/"  # 新batch的输出目录
        self.BATCH_SIZE = 5000  # 每个batch包含的频谱图数量
        # 预计算频谱图路径 - 只从input文件夹读取
        self.PRECOMPUTED_SPEC_PATH = (
            "/kaggle/input/precomputed_melspec/precomputed_melspec.npy"
        )
        # 保存的路径 - 只能保存到working目录
        self.SAVE_SPEC_PATH = "/kaggle/working/precomputed_melspec.npy"
        self.LOAD_DATA = False  # 设置为False以触发预计算

        # 音频处理参数
        self.TARGET_SHAPE = (256, 256)  # 目标频谱图形状 (高, 宽)，最终调整为此尺寸
        self.N_FFT = 1024  # FFT（快速傅里叶变换）窗口大小，影响频率分辨率
        self.HOP_LENGTH = 512  # 帧移（相邻 FFT 窗口之间的样本数），影响时间分辨率
        self.N_MELS = 128  # 梅尔滤波器的数量，决定频谱图的高度（频率轴维度）
        self.FMIN = 50  # 计算梅尔频谱时的最低频率 (Hz)
        self.FMAX = 14000  # 计算梅尔频谱时的最高频率 (Hz)

        # 人声数据相关配置
        self.voice_data = None  # 初始化为None
        self.use_10sec_chunks = True

        # 调试模式
        self.debug = True
        self.seed = 42

        # 添加数据增强相关参数
        self.aug_prob = 0.5  # 应用数据增强的概率，与 EfficientNet 代码中默认值相同


# 创建配置对象
cfg = Config()
with open(cfg.voice_data_path, "rb") as f:
    voice_timestamps = pickle.load(f)
    print("成功加载人声时间戳数据")
# 将加载的人声时间戳数据赋值给cfg.voice_data
cfg.voice_data = voice_timestamps


class BirdCLEFDataset(Dataset):
    def __init__(self, df, cfg, spectrograms=None, mode="train"):
        """
        增强版鸟类声音数据集类

        Args:
            df: 包含音频文件信息的DataFrame
            cfg: 配置对象
            spectrograms: 预计算的频谱图字典 (可选)
            mode: 'train', 'valid', 或 'test'
        """
        self.df = df.copy()  # 创建副本以避免修改原始df
        self.cfg = cfg
        self.mode = mode
        self.spectrograms = spectrograms

        # 加载分类学信息
        taxonomy_df = pd.read_csv(self.cfg.taxonomy_csv)
        self.species_ids = taxonomy_df["primary_label"].tolist()
        self.num_classes = len(self.species_ids)
        self.label_to_idx = {label: idx for idx, label in enumerate(self.species_ids)}

        # 确保路径列存在
        if "filepath" not in self.df.columns:
            self.df["filepath"] = self.df.filename.apply(
                lambda x: os.path.join(self.cfg.train_datadir, x)
            )

        # 为每个样本创建唯一标识符
        if "samplename" not in self.df.columns:
            self.df["samplename"] = self.df.filename.map(
                lambda x: x.split("/")[0] + "-" + x.split("/")[-1].split(".")[0]
            )

        # 处理人声过滤（如果有人声检测结果）
        if hasattr(cfg, "voice_data") and cfg.voice_data is not None:
            print("应用人声过滤...")
            self.voice_data = cfg.voice_data
        else:
            self.voice_data = None

        # 准备10秒段落（每个由两个5秒chunk组成）
        if (
            mode == "train"
            and hasattr(cfg, "use_10sec_chunks")
            and cfg.use_10sec_chunks
        ):
            print("准备10秒训练段...")
            self._prepare_10sec_chunks()

        # 处理频谱图 - 在限制数据集大小之前先处理频谱图
        if self.spectrograms is None:  # 如果没有传入预计算的频谱图
            if cfg.LOAD_DATA and os.path.exists(cfg.PRECOMPUTED_SPEC_PATH):
                # 尝试从input目录加载预计算频谱图
                try:
                    print(f"尝试加载预计算频谱图从 {cfg.PRECOMPUTED_SPEC_PATH}...")
                    self.spectrograms = np.load(
                        cfg.PRECOMPUTED_SPEC_PATH, allow_pickle=True
                    ).item()
                    print(f"成功加载 {len(self.spectrograms)} 个预计算频谱图")
                except Exception as e:
                    print(f"加载预计算频谱图时出错: {e}")
                    self.spectrograms = None
            else:
                # 如果PRECOMPUTED_SPEC_PATH不存在或LOAD_DATA为False
                print(f"预计算频谱图文件不存在或未启用加载，将计算并保存频谱图...")
                # 注意：这里使用完整的df进行预计算
                self.spectrograms = self._precompute_spectrograms(self.df)

        # Debug模式下减少数据量 - 移到频谱图处理之后
        if cfg.debug:
            print(
                f"Debug模式：从 {len(self.df)} 个样本中抽样 {min(1000, len(self.df))} 个"
            )
            self.df = self.df.sample(
                min(1000, len(self.df)), random_state=cfg.seed
            ).reset_index(drop=True)

        # # 报告与预计算频谱图的匹配情况
        # if self.spectrograms:
        #     sample_names = set(self.df["samplename"])
        #     loaded_names = set(self.spectrograms.keys())

        #     # 显示两个集合的交集大小
        #     intersection = sample_names.intersection(loaded_names)
        #     print(f"数据集样本名称与加载的频谱图有 {len(intersection)} 个交集")

        #     # 如果交集为空，打印一些样本名称进行对比
        #     if len(intersection) == 0:
        #         print("数据集中的前5个样本名称:", list(sample_names)[:5])
        #         print("加载的频谱图中的前5个键:", list(loaded_names)[:5])

        #     found_samples = sum(1 for name in sample_names if name in self.spectrograms)
        #     print(f"找到 {found_samples} 个匹配的频谱图，共 {len(self.df)} 个样本")

    def _prepare_10sec_chunks(self):
        """准备10秒的音频段（2个相邻的5秒chunk）"""
        new_rows = []
        grouped = self.df.groupby("filename")

        for filename, group in grouped:
            # 获取音频长度
            try:
                audio_path = group.iloc[0]["filepath"]
                audio_length = librosa.get_duration(path=audio_path)

                # 创建10秒的滑动窗口（每次移动5秒）
                for start_time in range(0, int(audio_length) - 10 + 1, 5):
                    chunk_row = group.iloc[0].copy()
                    chunk_row["chunk_start"] = start_time
                    chunk_row["chunk_end"] = start_time + 10
                    new_rows.append(chunk_row)

            except Exception as e:
                print(f"处理文件 {filename} 时出错: {e}")

        if new_rows:
            self.df = pd.DataFrame(new_rows)
            print(f"创建了 {len(self.df)} 个10秒段")

    def _process_audio_chunk(self, filepath, start_time=0, duration=5):
        """处理单个音频片段，返回梅尔频谱图"""
        try:
            # 使用指定的起始位置和持续时间加载音频
            audio_data, sr = librosa.load(
                filepath, sr=self.cfg.FS, offset=start_time, duration=duration
            )

            # 如果音频太短，循环填充
            if len(audio_data) < duration * self.cfg.FS:
                n_repeat = int(np.ceil(duration * self.cfg.FS / len(audio_data)))
                audio_data = np.tile(audio_data, n_repeat)[
                    : int(duration * self.cfg.FS)
                ]

            # 过滤人声（如果有人声数据）
            if self.voice_data and filepath in self.voice_data:
                audio_data = self._filter_voice(
                    audio_data, filepath, start_time, duration
                )

            # 生成梅尔频谱图
            mel_spec = self._audio_to_melspec(audio_data)

            # 调整大小以匹配目标形状
            if mel_spec.shape != self.cfg.TARGET_SHAPE:
                mel_spec = cv2.resize(
                    mel_spec, self.cfg.TARGET_SHAPE, interpolation=cv2.INTER_LINEAR
                )

            return mel_spec.astype(np.float32)

        except Exception as e:
            print(
                f"处理 {filepath} 的 {start_time}-{start_time+duration}秒片段时出错: {e}"
            )
            return None

    def _filter_voice(self, audio_data, filepath, start_time, duration):
        """移除音频中的人声部分"""
        # 获取当前时间片段内的人声时间戳
        voice_timestamps = self.voice_data.get(filepath, [])
        relevant_voices = [
            v
            for v in voice_timestamps
            if (v["start"] < start_time + duration and v["end"] > start_time)
        ]

        if not relevant_voices:
            return audio_data

        # 创建一个掩码，0表示保留，1表示人声
        mask = np.zeros_like(audio_data)
        sr = self.cfg.FS

        for v in relevant_voices:
            # 转换为相对于当前片段的样本索引
            rel_start = max(0, int((v["start"] - start_time) * sr))
            rel_end = min(len(audio_data), int((v["end"] - start_time) * sr))

            if rel_start < rel_end:
                # 创建淡入淡出效果（避免突变）
                fade_len = min(int(0.1 * sr), (rel_end - rel_start) // 2)
                if fade_len > 0:
                    # 淡入
                    mask[rel_start : rel_start + fade_len] = np.linspace(0, 1, fade_len)
                    # 中间部分
                    mask[rel_start + fade_len : rel_end - fade_len] = 1
                    # 淡出
                    mask[rel_end - fade_len : rel_end] = np.linspace(1, 0, fade_len)
                else:
                    mask[rel_start:rel_end] = 1

        # 应用掩码（将人声部分设为很小的值或用环境噪声替换）
        filtered_audio = audio_data * (1 - mask)
        return filtered_audio

    def _audio_to_melspec(self, audio_data):
        """将音频数据转换为梅尔频谱图"""
        if np.isnan(audio_data).any():
            mean_signal = np.nanmean(audio_data)
            audio_data = np.nan_to_num(audio_data, nan=mean_signal)

        mel_spec = librosa.feature.melspectrogram(
            y=audio_data,
            sr=self.cfg.FS,
            n_fft=self.cfg.N_FFT,
            hop_length=self.cfg.HOP_LENGTH,
            n_mels=self.cfg.N_MELS,
            fmin=self.cfg.FMIN,
            fmax=self.cfg.FMAX,
            power=2.0,
        )

        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (
            mel_spec_db.max() - mel_spec_db.min() + 1e-8
        )

        return mel_spec_norm

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        spec = None

        # 检查是否有10秒段信息
        has_chunks = hasattr(row, "chunk_start") and hasattr(row, "chunk_end")

        # 1. 尝试从预计算频谱图加载
        if (
            not has_chunks
            and self.spectrograms
            and row["samplename"] in self.spectrograms
        ):
            spec = self.spectrograms[row["samplename"]]

        # 2. 处理10秒段
        elif has_chunks:
            spec = self._process_audio_chunk(
                row["filepath"], start_time=row["chunk_start"], duration=10  # 10秒段
            )

        # 3. 处理常规5秒段
        elif not self.cfg.LOAD_DATA:
            if hasattr(row, "start_time") and hasattr(row, "duration"):
                spec = self._process_audio_chunk(
                    row["filepath"],
                    start_time=row["start_time"],
                    duration=row["duration"],
                )
            else:
                # 获取音频长度
                audio_length = librosa.get_duration(path=row["filepath"])
                # 计算中心5秒的起始位置（如果音频长度>5秒）
                if audio_length > 5:
                    start_time = (audio_length - 5) / 2
                else:
                    start_time = 0
                # 从中心提取5秒
                spec = self._process_audio_chunk(row["filepath"], start_time=start_time)

        # 如果以上方法都失败，创建一个空的频谱图
        if spec is None:
            spec = np.zeros(self.cfg.TARGET_SHAPE, dtype=np.float32)
            if self.mode == "train":  # 只在训练时显示警告
                print(f"警告: 未找到 {row['samplename']} 的频谱图，无法生成")

        # 转换为张量并添加通道维度
        spec = torch.tensor(spec, dtype=torch.float32).unsqueeze(0)

        # 应用数据增强（仅训练模式）
        if self.mode == "train" and random.random() < self.cfg.aug_prob:
            spec = self.apply_spec_augmentations(spec)

        # 编码标签
        target = self.encode_label(row["primary_label"])

        # 处理次要标签
        if "secondary_labels" in row and row["secondary_labels"] not in [
            [""],
            None,
            np.nan,
        ]:
            if isinstance(row["secondary_labels"], str):
                secondary_labels = eval(row["secondary_labels"])
            else:
                secondary_labels = row["secondary_labels"]

            # 如果有次要标签，根据2024年第一名方案，主标签权重0.5，其余0.5平分给次要标签
            if secondary_labels and len(secondary_labels) > 0:
                valid_secondary = [
                    l for l in secondary_labels if l in self.label_to_idx
                ]
                if valid_secondary:
                    # 将主标签权重设为0.5
                    main_idx = self.label_to_idx[row["primary_label"]]
                    target[main_idx] = 0.5

                    # 剩余0.5平均分配给次要标签
                    sec_weight = 0.5 / len(valid_secondary)
                    for label in valid_secondary:
                        target[self.label_to_idx[label]] = sec_weight

        return {
            "melspec": spec,
            "target": torch.tensor(target, dtype=torch.float32),
            "filename": row["filename"],
            "samplename": row["samplename"] if "samplename" in row else "",
        }

    def apply_spec_augmentations(self, spec):
        """对频谱图应用增强"""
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

    def encode_label(self, label):
        """将标签编码为one-hot向量"""
        target = np.zeros(self.num_classes)
        if label in self.label_to_idx:
            target[self.label_to_idx[label]] = 1.0
        return target

    def _precompute_spectrograms(self, df):
        """内部方法：预计算并保存频谱图，支持断点续传"""
        import time
        from tqdm import tqdm
        import glob  # 添加glob模块用于文件匹配

        # 初始化存储所有频谱图的字典
        all_spectrograms = {}
        processed_samples = set()
        errors = []

        # 1. 首先加载已有的batch文件
        input_dir = self.cfg.INPUT_SPEC_DIR
        print("检查已有的预计算频谱图...")
        last_batch_num = 0

        # 使用glob自动查找所有batch文件
        batch_files = glob.glob(f"{input_dir}/precomputed_melspec_batch*.npy")
        # 从文件名中提取batch号并排序
        batch_numbers = sorted(
            [int(f.split("batch")[-1].split(".")[0]) for f in batch_files]
        )

        if not batch_numbers:
            print("未找到任何预计算的频谱图文件")
        else:
            print(f"找到 {len(batch_numbers)} 个batch文件")

        # 按顺序加载每个batch
        for i in batch_numbers:
            batch_path = f"{input_dir}/precomputed_melspec_batch{i}.npy"
            try:
                batch_data = np.load(batch_path, allow_pickle=True).item()
                # 提取基础样本名（去掉_chunk_部分）
                base_samples = set(key.split("_chunk_")[0] for key in batch_data.keys())
                processed_samples.update(base_samples)
                last_batch_num = i
                print(f"已加载batch {i}: 包含 {len(base_samples)} 个基础样本")
            except Exception as e:
                print(f"batch {i} 不完整或不存在: {e}")
                break

        print(f"已处理 {len(processed_samples)} 个样本")
        print(f"最后完整的batch编号: {last_batch_num}")

        # 2. 筛选出未处理的样本
        df["samplename"] = df.filename.map(
            lambda x: x.split("/")[0] + "-" + x.split("/")[-1].split(".")[0]
        )
        remaining_df = df[~df["samplename"].isin(processed_samples)].reset_index(
            drop=True
        )
        print(f"剩余 {len(remaining_df)} 个样本待处理")

        if len(remaining_df) == 0:
            print("所有样本都已处理完成！")
            # 加载并返回所有处理好的频谱图
            final_spectrograms = {}
            for i in range(1, last_batch_num + 1):
                batch_path = f"{input_dir}/precomputed_melspec_batch{i}.npy"
                batch_data = np.load(batch_path, allow_pickle=True).item()
                final_spectrograms.update(batch_data)
            return final_spectrograms

        # 3. 继续处理剩余样本
        output_dir = self.cfg.OUTPUT_DIR
        output_base = "precomputed_melspec"
        start_time = time.time()

        # 从上一个batch号继续
        batch_num = last_batch_num + 1
        batch_size = 5000
        processed_count = 0
        current_spectrograms = {}

        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)

        for i, row in tqdm(
            remaining_df.iterrows(), total=len(remaining_df), desc="处理剩余音频文件"
        ):
            try:
                samplename = row["samplename"]
                filepath = row["filepath"]

                # 获取音频长度
                audio_length = librosa.get_duration(path=filepath)

                # 创建10秒的滑动窗口
                for start_time in range(0, int(audio_length) - 10 + 1, 5):
                    chunk_id = f"{samplename}_chunk_{start_time}_{start_time+10}"

                    # 处理10秒音频段
                    mel_spec = self._process_audio_chunk(filepath, start_time, 10)

                    if mel_spec is not None:
                        current_spectrograms[chunk_id] = mel_spec
                        processed_count += 1

                # 分批保存
                if len(current_spectrograms) >= batch_size:
                    batch_path = f"{output_dir}/{output_base}_batch{batch_num}.npy"
                    print(
                        f"\n保存批次 {batch_num}，包含 {len(current_spectrograms)} 个频谱图..."
                    )

                    try:
                        np.save(batch_path, current_spectrograms)
                        print(f"成功将批次 {batch_num} 保存到 {batch_path}")
                        all_spectrograms.update(current_spectrograms)
                        current_spectrograms = {}
                        batch_num += 1
                    except Exception as e:
                        print(f"保存批次 {batch_num} 时出错: {e}")
                        import traceback

                        traceback.print_exc()

            except Exception as e:
                print(f"处理 {row.get('filepath', 'unknown')} 时出错: {e}")
                errors.append((row.get("filepath", "unknown"), str(e)))

        # 保存最后一批数据
        if current_spectrograms:
            batch_path = f"{output_dir}/{output_base}_batch{batch_num}.npy"
            try:
                np.save(batch_path, current_spectrograms)
                print(
                    f"\n保存最后批次 {batch_num}，包含 {len(current_spectrograms)} 个频谱图"
                )
                all_spectrograms.update(current_spectrograms)
            except Exception as e:
                print(f"保存最后批次时出错: {e}")

        end_time = time.time()
        print(f"\n预处理完成，耗时 {end_time - start_time:.2f} 秒")
        print(f"新处理了 {processed_count} 个频谱图，失败 {len(errors)} 个")

        if errors:
            print("\n前几个错误:")
            for filepath, error_msg in errors[:5]:
                print(f"  - {filepath}: {error_msg}")

        # 合并所有频谱图
        final_spectrograms = {}
        print("\n加载并合并所有批次...")

        # 加载已有的batch
        for i in range(1, last_batch_num + 1):
            batch_path = f"{input_dir}/precomputed_melspec_batch{i}.npy"
            try:
                batch_data = np.load(batch_path, allow_pickle=True).item()
                final_spectrograms.update(batch_data)
            except Exception as e:
                print(f"加载已有batch {i} 时出错: {e}")

        # 加载新计算的batch
        for i in range(last_batch_num + 1, batch_num + 1):
            batch_path = f"{output_dir}/{output_base}_batch{i}.npy"
            try:
                batch_data = np.load(batch_path, allow_pickle=True).item()
                final_spectrograms.update(batch_data)
            except Exception as e:
                print(f"加载新batch {i} 时出错: {e}")

        print(f"最终共有 {len(final_spectrograms)} 个频谱图")
        return final_spectrograms


def collate_fn(batch):
    """自定义整理函数，处理不同大小的频谱图"""
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return {}

    result = {key: [] for key in batch[0].keys()}

    for item in batch:
        for key, value in item.items():
            result[key].append(value)

    for key in result:
        if key in ["target", "melspec"] and isinstance(result[key][0], torch.Tensor):
            try:
                result[key] = torch.stack(result[key])
            except:
                # 如果形状不一致，保持为列表
                pass

    return result


def main():
    """使用示例"""
    import pandas as pd

    # 创建配置
    cfg = Config()

    # 加载训练数据
    train_df = pd.read_csv("/kaggle/input/birdclef-2025/train.csv")

    # 加载人声数据（如果需要）
    if os.path.exists(cfg.voice_data_path):
        try:
            with open(cfg.voice_data_path, "rb") as f:
                cfg.voice_data = pickle.load(f)
                print(f"成功加载人声时间戳数据，包含 {len(cfg.voice_data)} 个文件")
        except Exception as e:
            print(f"加载人声数据时出错: {e}")

    # 创建数据集 - 频谱图的加载或计算现在在BirdCLEFDataset的__init__方法中处理
    train_dataset = BirdCLEFDataset(train_df, cfg, spectrograms=None, mode="train")

    # 示例：获取一个样本
    sample = train_dataset[0]
    print(f"样本形状: {sample['melspec'].shape}")
    print(f"标签形状: {sample['target'].shape}")

    return train_dataset.spectrograms, train_dataset


if __name__ == "__main__":
    spectrograms, dataset = main()
