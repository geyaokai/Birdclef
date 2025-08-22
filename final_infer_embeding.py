import os
import gc
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as AT
from contextlib import contextmanager
from typing import Union
import concurrent.futures
import warnings
import logging
import math
import cv2
from pathlib import Path
import joblib
import librosa
import soundfile as sf
from soundfile import SoundFile 
from torch.cuda.amp import autocast, GradScaler # 尽管代码中enabled=False，但保留
from tqdm.auto import tqdm
from glob import glob
import random
import itertools

# 忽略所有警告，使输出更干净
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.ERROR) # SEResNext模型部分会输出一些错误级别的日志

# --- 全局路径和通用配置 ---
TEST_AUDIO_DIR = '../input/birdclef-2025/test_soundscapes/'
TRAIN_AUDIO_DIR = '../input/birdclef-2025/train_audio/'
TAXONOMY_CSV = '../input/birdclef-2025/taxonomy.csv'
SAMPLE_SUBMISSION_CSV = '../input/birdclef-2025/sample_submission.csv'

# 获取所有鸟类标签
# 注意：两个模型部分获取标签的方式略有不同，但最终应该得到相同的列表
# 这里使用 nfnet 部分的获取方式，因为它是直接从train_audio目录读取
SPECIES_LABELS = sorted(os.listdir(TRAIN_AUDIO_DIR))
NUM_CLASSES = len(SPECIES_LABELS)

# --- 通用工具函数 ---

def set_seed(seed=42):
    """
    设置随机种子以保证实验的可复现性
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # torch.cuda.manual_seed 和 torch.cuda.manual_seed_all 仅在有GPU时有效
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def init_layer(layer):
    """
    初始化神经网络层的权重
    """
    nn.init.xavier_uniform_(layer.weight)
    if hasattr(layer, "bias"):
        if layer.bias is not None:
            layer.bias.data.fill_(0.0)

def init_bn(bn):
    """
    初始化 BatchNorm 层的权重和偏置
    """
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)

class AttBlockV2(nn.Module):
    """
    注意力模块 V2，用于集成模型的时间维度特征
    在两个模型中都使用了这个模块
    """
    def __init__(self, in_features: int, out_features: int, activation="linear"):
        super().__init__()

        self.activation = activation
        # 注意力层
        self.att = nn.Conv1d(
            in_channels=in_features,
            out_channels=out_features,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )
        # 分类层
        self.cla = nn.Conv1d(
            in_channels=in_features,
            out_channels=out_features,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        self.init_weights()

    def init_weights(self):
        init_layer(self.att)
        init_layer(self.cla)

    def forward(self, x):
        # x: (n_samples, n_in, n_time)
        # 注意力权重，经过 tanh 和 softmax
        norm_att = torch.softmax(torch.tanh(self.att(x)), dim=-1)
        # 经过非线性变换的分类输出
        cla = self.nonlinear_transform(self.cla(x))
        # 最终的clipwise输出是注意力权重加权的分类输出之和
        x = torch.sum(norm_att * cla, dim=2)
        return x, norm_att, cla # clipwise_output, norm_att, segmentwise_output

    def nonlinear_transform(self, x):
        """
        根据激活函数类型进行非线性变换
        """
        if self.activation == "linear":
            return x
        elif self.activation == "sigmoid":
            return torch.sigmoid(x)

def apply_power_to_low_ranked_cols(
    p: np.ndarray,
    top_k: int = 30,
    exponent: Union[int, float] = 2,
    inplace: bool = True
) -> np.ndarray:
    """
    对预测概率中排名较低的列应用幂次调整，以提升低置信度预测。
    这是来自 MYSO 的后处理技巧。
    """
    if not inplace:
        p = p.copy()

    # 识别最大值排名在 `top_k` 之外的列
    # argsort(-p.max(axis=0)) 会给出从大到小排序的列索引
    tail_cols = np.argsort(-p.max(axis=0))[top_k:]

    # 对这些列应用幂次变换
    p[:, tail_cols] = p[:, tail_cols] ** exponent
    return p

def smooth_submission(submission_path):
    """
    对提交文件进行时间平滑处理，以增强时间一致性。
    每个时间段的预测会与前后邻居的预测进行加权平均。
    """
    print(f"正在平滑提交文件: {submission_path}...")
    sub = pd.read_csv(submission_path)
    cols = sub.columns[1:] # 鸟类预测列
    
    # 提取row_id中的声景ID，用于分组
    groups = sub['row_id'].str.rsplit('_', n=1).str[0].values
    unique_groups = np.unique(groups)
    
    for group in unique_groups:
        # 获取当前声景的所有行索引
        idx = np.where(groups == group)[0]
        sub_group = sub.iloc[idx].copy()
        predictions = sub_group[cols].values
        new_predictions = predictions.copy()
        
        if predictions.shape[0] > 1:
            # 应用加权平滑
            # 第一个时间段：80% 自身 + 20% 下一个
            new_predictions[0] = (predictions[0] * 0.8) + (predictions[1] * 0.2)
            # 最后一个时间段：80% 自身 + 20% 上一个
            new_predictions[-1] = (predictions[-1] * 0.8) + (predictions[-2] * 0.2)
            # 中间时间段：20% 上一个 + 60% 自身 + 20% 下一个
            for i in range(1, predictions.shape[0]-1):
                new_predictions[i] = (predictions[i-1] * 0.2) + \
                                      (predictions[i] * 0.6) + \
                                      (predictions[i+1] * 0.2)
        
        # 将平滑后的预测值替换回原始 DataFrame
        # 使用 .loc 进行赋值以避免 SettingWithCopyWarning
        sub.loc[idx, cols] = new_predictions
    
    sub.to_csv(submission_path, index=False)
    print(f"平滑后的提交文件已保存到 {submission_path}")


# --- 模型1: nfnet 部分 ---

NFNET_MODELS_PATH = '/kaggle/input/birdclef-2025-sed-models-p/' # 预训练模型路径
NFNET_MODEL_NAMES = [f'sed{i}.pth' for i in range(3)] # 具体模型文件

# 音频处理参数
NFNET_WAV_SEC = 5 # 每个处理的音频片段时长
NFNET_SAMPLE_RATE = 32000 # 采样率
NFNET_MIN_SEGMENT = NFNET_SAMPLE_RATE * NFNET_WAV_SEC

# Mel Spectrogram 参数
NFNET_N_FFT = 1024
NFNET_WIN_LENGTH = 1024
NFNET_HOP_LENGTH = 512
NFNET_F_MIN = 50
NFNET_F_MAX = 16000
NFNET_N_MELS = 128 # Mel Spectrogram 的维度

# NFNet 的 Mel Spectrogram 变换器
nfnet_mel_spectrogram_transform = AT.MelSpectrogram(
    sample_rate=NFNET_SAMPLE_RATE,
    n_fft=NFNET_N_FFT,
    win_length=NFNET_WIN_LENGTH,
    hop_length=NFNET_HOP_LENGTH,
    center=True,
    f_min=NFNET_F_MIN,
    f_max=NFNET_F_MAX,
    pad_mode="reflect",
    power=2.0,
    norm='slaney',
    n_mels=NFNET_N_MELS,
    mel_scale="htk",
)

def nfnet_normalize_std(spec, eps=1e-6):
    """
    NFNet 模型使用的标准化方法：均值归一化和标准差归一化
    """
    mean = torch.mean(spec)
    std = torch.std(spec)
    return torch.where(std == 0, spec - mean, (spec - mean) / (std + eps))

def nfnet_audio_to_mel(filepath: str):
    """
    加载音频文件，将其转换为单声道，并切分成12个5秒的片段，
    然后为每个片段生成 Mel Spectrogram。
    """
    waveform, sample_rate = torchaudio.load(filepath, backend="soundfile")
    len_wav = waveform.shape[1]
    waveform = waveform[0,:].reshape(1, len_wav) # 立体声转单声道，或单声道保持单声道

    melspecs = []
    # BirdCLEF 音频通常是 60 秒，所以切分成 12 个 5 秒片段
    for i in range(12):
        # 提取 5 秒片段
        waveform_chunk = waveform[:, i * NFNET_SAMPLE_RATE * NFNET_WAV_SEC : (i + 1) * NFNET_SAMPLE_RATE * NFNET_WAV_SEC]
        
        # 确保片段长度足够，如果不够则pad 0
        if waveform_chunk.shape[1] < NFNET_SAMPLE_RATE * NFNET_WAV_SEC:
            pad_len = NFNET_SAMPLE_RATE * NFNET_WAV_SEC - waveform_chunk.shape[1]
            waveform_chunk = F.pad(waveform_chunk, (0, pad_len))

        # 生成 Mel Spectrogram
        melspec = nfnet_mel_spectrogram_transform(waveform_chunk)
        melspec = torch.log(melspec + 1e-6) # 对数变换
        melspec = nfnet_normalize_std(melspec) # 标准化
        melspec = torch.unsqueeze(melspec, dim=0) # 增加批次维度
        
        melspecs.append(melspec)
    return torch.vstack(melspecs) # 将所有片段堆叠成一个批次

class TimmSED(nn.Module):
    """
    基于 Timm 库的 SED (Sound Event Detection) 模型
    使用 nfnet 作为骨干网络
    """
    def __init__(self, base_model_name: str, pretrained=False, num_classes=24, in_channels=1, n_mels=24):
        super().__init__()

        self.bn0 = nn.BatchNorm2d(n_mels) # 输入的 BatchNorm

        # 使用 timm 创建骨干网络
        base_model = timm.create_model(
            base_model_name, pretrained=pretrained, in_chans=in_channels)
        # 移除骨干网络的最后两层（通常是分类头）
        layers = list(base_model.children())[:-2]
        self.encoder = nn.Sequential(*layers)

        # 获取骨干网络的输出特征维度
        in_features = base_model.num_features

        # 全连接层和注意力模块
        self.fc1 = nn.Linear(in_features, in_features, bias=True)
        self.att_block2 = AttBlockV2(in_features, num_classes, activation="sigmoid")

        self.init_weight()

    def init_weight(self):
        init_bn(self.bn0)
        init_layer(self.fc1)
        
    def forward(self, input_data):
        # input_data: (batch_size, channels, freq, time)
        # nfnet 模型输入期望 3 通道，所以将单通道复制 3 次
        x = input_data.transpose(2,3) # (batch_size, 1, time, freq)
        x = torch.cat((x,x,x),1) # (batch_size, 3, time, freq)
        x = x.transpose(2, 3) # (batch_size, 3, freq, time) - 适配 timm 模型输入 (N, C, H, W)

        x = self.encoder(x) # 骨干网络编码

        x = torch.mean(x, dim=2) # 全局平均池化 (batch_size, features, time)

        # 空间平滑（max pooling + avg pooling）
        x1 = F.max_pool1d(x, kernel_size=3, stride=1, padding=1)
        x2 = F.avg_pool1d(x, kernel_size=3, stride=1, padding=1)
        x = x1 + x2

        x = x.transpose(1, 2) # (batch_size, time, features)
        x = F.relu_(self.fc1(x)) # 全连接层 + ReLU
        x = x.transpose(1, 2) # (batch_size, features, time)

        # 注意力模块计算
        (clipwise_output, norm_att, segmentwise_output) = self.att_block2(x)
        # logit 是未经过 sigmoid 的原始分数
        logit = torch.sum(norm_att * self.att_block2.cla(x), dim=2)

        output_dict = {
            'logit': logit, # 对应 `clipwise_output` 的原始对数几率
        }
        return output_dict

def nfnet_prediction_single_file(filepath: str, models, pred_dict, species_labels, debug: bool):
    """
    处理单个音频文件的 nfnet 模型预测逻辑。
    """
    file_id = Path(filepath).stem
    full_path = TEST_AUDIO_DIR + file_id + '.ogg'
    
    # 调试模式下，如果文件不存在，则从训练集加载
    if debug and not os.path.exists(full_path):
        full_path = '../input/birdclef-2025/train_soundscapes/' + file_id + '.ogg'

    with torch.inference_mode(): # 禁用梯度计算，只进行推理
        sig_chunks = nfnet_audio_to_mel(full_path) # 获取 Mel Spectrogram 片段

        ensemble_outputs = None
        for model in models:
            model.eval() # 设置为评估模式
            # 将输入数据移动到模型所在的设备 (CPU)
            sig_chunks = sig_chunks.to(torch.device('cpu')) 
            p = model(sig_chunks) # 获取模型输出
            p = torch.sigmoid(p['logit']).detach().cpu().numpy() # 转换为概率并移动到 CPU
            p = apply_power_to_low_ranked_cols(p, top_k=30, exponent=2) # 应用幂次调整

            if ensemble_outputs is None:
                ensemble_outputs = p
            else:
                ensemble_outputs += p
            
        ensemble_outputs /= len(models) # 平均多个模型输出

        # 填充预测字典
        for i in range(ensemble_outputs.shape[0]): # 遍历每个 5 秒片段
            chunk_end_time = (i + 1) * NFNET_WAV_SEC
            row_id = f"{file_id}_{chunk_end_time}"
            pred_dict['row_id'].append(row_id)
            for j, bird_label in enumerate(species_labels):
                pred_dict[bird_label].append(ensemble_outputs[i, j])
    
    # 垃圾回收
    gc.collect()

def run_nfnet_pipeline(file_list: list, debug: bool = False, output_filename: str = "submission_nfnet.csv"):
    """
    执行 NFNet 模型推理的完整流程。
    """
    print("\n--- 启动 NFNet 模型推理 ---")

    # 加载模型
    nfnet_models = []
    # nfnet 模型骨干网络名称和输入通道数
    base_model_name = 'eca_nfnet_l0' 
    in_channels = 3 # 模型输入是 3 通道 (通过复制单通道实现)

    for i, model_name in enumerate(NFNET_MODEL_NAMES):
        model_path = os.path.join(NFNET_MODELS_PATH, model_name)
        print(f"加载 NFNet 模型: {model_path}")
        model = TimmSED(base_model_name=base_model_name,
                        pretrained=False, # 从checkpoint加载，所以pretrained=False
                        num_classes=NUM_CLASSES,
                        in_channels=in_channels,
                        n_mels=NFNET_N_MELS)
        # 加载模型权重到 CPU
        model.load_state_dict(torch.load(model_path, weights_only=True, map_location=torch.device('cpu')))
        model.eval() # 设置为评估模式
        nfnet_models.append(model)
    print(f"NFNet 模型加载完成。共 {len(nfnet_models)} 个模型。")

    # 初始化预测结果字典
    nfnet_pred_results = {'row_id': []}
    for species_code in SPECIES_LABELS:
        nfnet_pred_results[species_code] = []
    
    start_time_nfnet = time.time()
    # 使用线程池并行处理音频文件
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        # map 函数会并行执行 nfnet_prediction_single_file
        # executor.map 返回一个迭代器，list() 强制它完成所有任务
        list(executor.map(lambda f: nfnet_prediction_single_file(f, nfnet_models, nfnet_pred_results, SPECIES_LABELS, debug), file_list))
    end_time_nfnet = time.time()

    total_time_nfnet_min = (end_time_nfnet - start_time_nfnet) / 60
    print(f"NFNet 模型推理完成。耗时: {total_time_nfnet_min:.2f} 分钟。")

    # 创建并保存提交文件
    nfnet_submission_df = pd.DataFrame(nfnet_pred_results, columns = ['row_id'] + SPECIES_LABELS)
    nfnet_submission_df.to_csv(output_filename, index=False)    
    print(f"NFNet 初始提交文件已保存到 {output_filename}")

    # 平滑处理
    smooth_submission(output_filename)
    return output_filename

# --- 模型2: seresnext 部分 ---

class CFG:
    """
    SEResNext 模型的配置类
    """
    seed = 42
    print_freq = 100
    num_workers = 4 # 线程池工作线程数，与 nfnet 一致

    stage = 'train_bce' # 训练阶段标识

    # 数据路径
    train_datadir = TRAIN_AUDIO_DIR
    train_csv = '../input/birdclef-2025/train.csv'
    test_soundscapes = TEST_AUDIO_DIR
    submission_csv = SAMPLE_SUBMISSION_CSV
    taxonomy_csv = TAXONOMY_CSV
    
    # 预训练模型路径 (单个模型)
    model_files = ['/kaggle/input/bird2025-sed-ckpt/sedmodel.pth']
 
    model_name = 'seresnext26t_32x4d' # 骨干网络名称
    pretrained = False # 从 checkpoint 加载，所以设置为 False
    in_channels = 1 # 模型的输入通道数
    
    SR = 32000 # 采样率
    target_duration = 5 # 推理时每个片段的实际预测时长
    train_duration = 10 # 模型训练时使用的片段时长 (推理时会从10秒中提取5秒中心部分)
    
    device = 'cpu' # 推理设备，这里统一使用 CPU

    # Mel Spectrogram 参数 (SEResNext 模型特有)
    n_mels = 128
    hop_length = 512
    f_min = 50
    f_max = 16000
    n_fft = 1024
    normal = 80 # 特征标准化参数 (通常是 (spec + 80) / 80)

    # 推理 duration 参数
    infer_duration = 5 # 推理时实际关注的持续时间
    duration_train = 10 # 训练时使用的持续时间


# SEResNext 模型的图像处理函数（Delta 特征）
# 尽管原始代码中没有直接使用 image_delta (in_channels=1)，但为了保持一致性保留
def image_delta(x):
    """
    计算 Mel Spectrogram 的一阶和二阶差分，并堆叠成 3 通道。
    """
    x_delta = torchaudio.transforms.ComputeDeltas(requires_grad=False)(x)
    x_delta2 = torchaudio.transforms.ComputeDeltas(order=2, requires_grad=False)(x)
    x = torch.cat((x, x_delta, x_delta2), dim=1) # (batch, 3, mel_bins, time_frames)
    return x

class BirdCLEFModel(nn.Module):
    """
    SEResNext 模型的封装类
    """
    def __init__(self, cfg_dict): # cfg_dict 是从 checkpoint 中加载的配置字典
        super().__init__()
        self.cfg = cfg_dict
        
        # 类别数量
        self.num_classes = NUM_CLASSES

        # 批标准化层
        self.bn0 = nn.BatchNorm2d(self.cfg['n_mels'])
        
        # 骨干网络
        self.backbone = timm.create_model(
            self.cfg['model_name'],
            pretrained=False, # 始终从 checkpoint 加载，所以这里是 False
            in_chans=self.cfg['in_channels'], # 输入通道数，这里是 1
            drop_rate=0.2,
            drop_path_rate=0.2,
        )

        # 移除骨干网络的分类头
        layers = list(self.backbone.children())[:-2]
        self.encoder = nn.Sequential(*layers)
        
        # 根据骨干网络类型确定输出特征维度
        if "efficientnet" in self.cfg['model_name']:
            backbone_out = self.backbone.classifier.in_features
        elif "eca" in self.cfg['model_name']:
            backbone_out = self.backbone.head.fc.in_features
        elif "res" in self.cfg['model_name']: # seresnext 属于 res 系列
            backbone_out = self.backbone.fc.in_features
        else:
            backbone_out = self.backbone.num_features
            
        # 全连接层和注意力模块
        self.fc1 = nn.Linear(backbone_out, backbone_out, bias=True)
        self.att_block = AttBlockV2(backbone_out, self.num_classes, activation="sigmoid")

        # Mel Spectrogram 和 AmplitudeToDB 变换器
        self.melspec_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.cfg['SR'],
            hop_length=self.cfg['hop_length'],
            n_mels=self.cfg['n_mels'],
            f_min=self.cfg['f_min'],
            f_max=self.cfg['f_max'],
            n_fft=self.cfg['n_fft'],
            pad_mode="constant",
            norm="slaney",
            onesided=True,
            mel_scale="htk",
        )
        self.db_transform = torchaudio.transforms.AmplitudeToDB(
            stype="power", top_db=80 # top_db=80 对应 cfg['normal'] == 80
        )

    def extract_feature(self, x):
        """
        从 Mel Spectrogram 中提取特征
        """
        # (batch_size, channels, freq, frames) -> (batch_size, channels, frames, freq)
        x = x.permute((0, 1, 3, 2)) 
        frames_num = x.shape[2] # 时间帧数
        
        # 调整维度以应用 BatchNorm
        x = x.transpose(1, 3) # (batch_size, freq, frames, channels)
        x = self.bn0(x) # 批标准化
        x = x.transpose(1, 3) # 恢复维度 (batch_size, channels, frames, freq)
        
        x = x.transpose(2, 3) # (batch_size, channels, freq, frames) - 适配 timm 模型输入
        x = self.encoder(x) # 骨干网络编码
        
        # 全局平均池化
        x = torch.mean(x, dim=2) # (batch_size, channels, frames)
        
        # 通道平滑 (Max pool + Avg pool)
        x1 = F.max_pool1d(x, kernel_size=3, stride=1, padding=1)
        x2 = F.avg_pool1d(x, kernel_size=3, stride=1, padding=1)
        x = x1 + x2
        
        # Dropout (训练时启用，推理时禁用)
        x = F.dropout(x, p=0.5, training=self.training)
        x = x.transpose(1, 2) # (batch_size, frames, channels)
        x = F.relu_(self.fc1(x)) # 全连接层 + ReLU
        x = x.transpose(1, 2) # (batch_size, channels, frames)
        x = F.dropout(x, p=0.5, training=self.training)
        return x, frames_num
        
    @torch.cuda.amp.autocast(enabled=False) # 禁用自动混合精度
    def transform_to_spec(self, audio):
        """
        将音频波形转换为 Mel Spectrogram。
        """
        audio = audio.float() # 确保数据类型为 float
        
        spec = self.melspec_transform(audio) # Mel Spectrogram
        spec = self.db_transform(spec) # 转换为 dB

        # 标准化
        if self.cfg['normal'] == 80:
            spec = (spec + 80) / 80
        # elif self.cfg['normal'] == 255:
        #     spec = spec / 255
        else:
            raise NotImplementedError
                
        # if self.cfg['in_channels'] == 3: # 这里模型训练时是 in_channels=1，所以不会执行
        #     spec = image_delta(spec)
        
        return spec

    def forward(self, x):
        """
        常规前向传播（用于训练或直接 clipwise 预测）
        """
        with torch.no_grad(): # 在推理模式下禁用梯度计算
            x = self.transform_to_spec(x)

        x, frames_num = self.extract_feature(x)
        
        (clipwise_output, norm_att, segmentwise_output) = self.att_block(x)
        # logit 是未经过 sigmoid 的原始分数
        logit = torch.sum(norm_att * self.att_block.cla(x), dim=2)
        # segmentwise_logit = self.att_block.cla(x).transpose(1, 2)
        # segmentwise_output = segmentwise_output.transpose(1, 2)

        return torch.logit(clipwise_output) # 返回 logit (即 clipwise_output 经过 sigmoid 后的 logit)

    def infer(self, x, tta_delta=2):
        """
        推理模式下的前向传播，包含时间增强 (TTA)
        """
        with torch.no_grad():
            x = self.transform_to_spec(x)
        x, _ = self.extract_feature(x) # 提取特征
        
        time_att = torch.tanh(self.att_block.att(x)) # 仅计算注意力部分，不 softmax
        feat_time = x.size(-1) # 特征图的时间维度大小
        
        # 计算主推理窗口的起始和结束索引
        start = (
            feat_time / 2 - feat_time * (self.cfg['infer_duration'] / self.cfg['duration_train']) / 2
        )
        end = start + feat_time * (self.cfg['infer_duration'] / self.cfg['duration_train'])
        start = int(start)
        end = int(end)
        
        pred = self.attention_infer(start, end, x) # 主预测
        
        # TTA: 稍微偏移的窗口预测
        start_minus = max(0, start - tta_delta)
        end_minus = end - tta_delta
        pred_minus = self.attention_infer(start_minus, end_minus, x)

        start_plus = start + tta_delta
        end_plus = min(feat_time, end + tta_delta)
        pred_plus = self.attention_infer(start_plus, end_plus, x)

        # 加权平均 TTA 结果
        pred = 0.5 * pred + 0.25 * pred_minus + 0.25 * pred_plus
        return pred
        
    def attention_infer(self, start, end, x):
        """
        从指定时间窗口的特征中进行注意力推理。
        注意：这里直接返回了 segmentwise_output 的最大值作为 clipwise_output，
              与 AttBlockV2 的 `torch.sum(norm_att * cla, dim=2)` 逻辑不同，
              这是 SEResNext 模型的特定推理策略。
        """
        feat = x[:, :, start:end]
        # 直接使用分类层输出，然后取最大值
        framewise_pred = torch.sigmoid(self.att_block.cla(feat))
        framewise_pred_max = framewise_pred.max(dim=2)[0] # 在时间维度取最大值
        return framewise_pred_max

def seresnext_load_audio_segments(path: str, cfg: CFG):
    """
    加载音频文件，并将其切分成多个 10 秒（训练时长）的重叠片段，
    以便模型可以从这些片段中预测中心的 5 秒。
    """
    # 使用 soundfile.SoundFile 以避免 librosa 可能引入的警告
    with sf.SoundFile(path, 'r') as f:
        audio = f.read(dtype="float32")
        orig_sr = f.samplerate

    # 确保采样率一致
    if orig_sr != cfg.SR:
        # 如果需要重采样，这里应该加入重采样逻辑，但通常数据集会保证一致
        pass # 目前假设采样率已经一致

    # 将音频数据复制三份，处理边缘效应
    audio = np.concatenate([audio, audio, audio]) 
    
    audios = []
    # 5秒片段的采样点数
    target_audio_length = cfg.SR * cfg.target_duration 
    # 10秒片段的采样点数 (模型训练时的输入长度)
    train_audio_length = cfg.SR * cfg.train_duration

    # 计算 5 秒片段的起始点
    # BirdCLEF 音频通常是 60 秒，所以会生成 12 个 5 秒片段
    for i in range(0, len(audio) // 3 * 3, target_audio_length): # 遍历 5 秒的步长，并确保在原始音频范围
        # 计算当前 5 秒片段的中心点
        current_center_idx = i + target_audio_length // 2
        
        # 计算 10 秒训练片段的起始和结束索引
        # 考虑到三份复制的音频，起始点在中间一份的 train_audio_length / 2 处开始
        start_index = int(current_center_idx - train_audio_length / 2) + len(audio) // 3
        end_index = int(current_center_idx + train_audio_length / 2) + len(audio) // 3
        
        # 提取 10 秒片段
        y = audio[start_index:end_index].astype(np.float32)

        # 如果片段长度不够，则填充零
        if len(y) < train_audio_length:
            pad_len = train_audio_length - len(y)
            y = np.pad(y, (0, pad_len), 'constant')
        
        audios.append(y)
        
        # 如果这是原始音频的最后一个 5 秒片段，则跳出循环，避免重复
        if (i + target_audio_length) >= len(audio) // 3:
            break

    return audios # 返回一系列 10 秒的音频片段

def predict_on_spectrogram_seresnext(audio_path, models, cfg: CFG, species_labels: list):
    """
    SEResNext 模型处理单个音频文件并预测鸟类存在。
    """
    audio_path = str(audio_path)
    predictions = []
    row_ids = []
    soundscape_id = Path(audio_path).stem

    # print(f"Processing {soundscape_id}") # 避免多线程输出过多
    
    # 加载和切分音频片段
    audio_segments = seresnext_load_audio_segments(audio_path, cfg)
    
    for segment_idx, audio_input in enumerate(audio_segments):
        # 计算当前 5 秒片段的结束时间
        end_time_sec = (segment_idx + 1) * cfg.target_duration
        row_id = f"{soundscape_id}_{end_time_sec}"
        row_ids.append(row_id)
        
        # 准备模型输入：增加批次和通道维度
        mel_spec_input = torch.tensor(audio_input, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        # 移动到指定设备 (CPU)
        mel_spec_input = mel_spec_input.to(torch.device(cfg.device))
        
        # 模型推理
        if len(models) == 1:
            with torch.no_grad():
                outputs = models[0].infer(mel_spec_input) # SEResNext 模型有自己的 infer 方法
                final_preds = outputs.squeeze().cpu().numpy() # 移动到 CPU 并转为 numpy
        else:
            segment_preds = []
            for model in models:
                with torch.no_grad():
                    outputs = model.infer(mel_spec_input)
                    probs = outputs.squeeze().cpu().numpy()
                    segment_preds.append(probs)
            # 多个模型结果取平均
            final_preds = np.mean(segment_preds, axis=0)
                
        predictions.append(final_preds)

    # 堆叠所有片段的预测结果
    predictions = np.stack(predictions,axis=0)
    
    return row_ids, predictions

def run_seresnext_inference_pipeline(cfg: CFG, debug: bool = False, output_filename: str = "submission_seresnext.csv"):
    """
    执行 SEResNext 模型推理的完整流程。
    """
    print("\n--- 启动 SEResNext 模型推理 ---")
    
    # 加载模型
    seresnext_models = []
    model_files = cfg.model_files # SEResNext 模型通常只有一个 checkpoint
    
    if not model_files:
        print(f"警告: 在 {cfg.model_files} 未找到模型文件！")
        return None
    
    print(f"找到共 {len(model_files)} 个模型文件。")
    
    for i, model_path in enumerate(model_files):
        try:
            print(f"加载 SEResNext 模型: {model_path}")
            # 加载 checkpoint，其中包含模型配置
            checkpoint = torch.load(model_path, map_location=torch.device(cfg.device))
            cfg_temp = checkpoint['cfg'] # 从 checkpoint 中获取模型训练时的配置
            cfg_temp['device'] = cfg.device # 使用当前推理的设备配置
            
            model = BirdCLEFModel(cfg_temp) # 使用加载的配置初始化模型
            model.load_state_dict(checkpoint['model_state_dict']) # 加载模型权重
            model = model.to(torch.device(cfg.device)) # 移动模型到指定设备
            model.eval() # 设置为评估模式
            model.zero_grad() # 清零梯度
            # model.half().float() # 原始代码有这行，可能是为了混合精度，但这里enabled=False
            
            seresnext_models.append(model)
        except Exception as e:
            print(f"加载模型 {model_path} 时出错: {e}")
            raise # 抛出异常中断执行

    print(f"SEResNext 模型加载完成。使用: {'单个模型' if len(seresnext_models) == 1 else f'集成 {len(seresnext_models)} 个模型'}")

    # 获取测试文件列表
    test_files = list(Path(cfg.test_soundscapes).glob('*.ogg'))
    if debug or len(test_files) == 0:
        # 调试模式或无测试文件时，从训练集加载少量文件
        print("调试模式: 从训练集加载少量声景文件进行推理。")
        test_files = sorted(glob(str(Path('/kaggle/input/birdclef-2025/train_soundscapes') / '*.ogg')))[:10]
    
    print(f"找到 {len(test_files)} 个测试声景文件。")

    all_row_ids = []
    all_predictions = []

    start_time_seresnext = time.time()
    # 使用线程池并行处理音频文件
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.num_workers) as executor:
        results = list(
            executor.map(
                predict_on_spectrogram_seresnext,
                test_files,
                itertools.repeat(seresnext_models),
                itertools.repeat(cfg),
                itertools.repeat(SPECIES_LABELS)
            )
        )

    for rids, preds in results:
        all_row_ids.extend(rids)
        all_predictions.extend(preds)
    
    end_time_seresnext = time.time()
    total_time_seresnext_min = (end_time_seresnext - start_time_seresnext) / 60
    print(f"SEResNext 模型推理完成。耗时: {total_time_seresnext_min:.2f} 分钟。")

    # 创建提交文件
    print("正在创建 SEResNext 提交 DataFrame...")
    submission_dict = {'row_id': all_row_ids}
    for i, species in enumerate(SPECIES_LABELS):
        submission_dict[species] = [pred[i] for pred in all_predictions]

    submission_df = pd.DataFrame(submission_dict)
    submission_df.set_index('row_id', inplace=True)

    # 确保列顺序与 sample_submission 一致，并处理缺失列
    sample_sub = pd.read_csv(cfg.submission_csv, index_col='row_id')
    missing_cols = set(sample_sub.columns) - set(submission_df.columns)
    if missing_cols:
        print(f"警告: 提交文件中缺少 {len(missing_cols)} 个物种列，将填充为 0。")
        for col in missing_cols:
            submission_df[col] = 0.0
    submission_df = submission_df[sample_sub.columns]
    submission_df = submission_df.reset_index()
    
    submission_df.to_csv(output_filename, index=False)
    print(f"SEResNext 初始提交文件已保存到 {output_filename}")

    # 平滑处理
    smooth_submission(output_filename)
    return output_filename

# --- 主执行流程 ---

def main():
    start_global_time = time.time()
    print("---------------------------------------")
    print(" 欢迎来到 BirdCLEF 2025 加权混合推理脚本 ")
    print("---------------------------------------")

    # 设置随机种子
    set_seed(42)
    print("已设置随机种子为 42。")
    print(f"共有 {NUM_CLASSES} 种鸟类需要预测。")

    # 定义测试文件列表
    # 在实际提交时，file_list 应该直接来自 test_soundscapes 目录
    # 在 Kaggle 环境中，如果 test_soundscapes 为空，会使用 train_soundscapes
    # 这里的 debug 模式用于本地测试，在提交时会设置为 False
    is_debug_mode = len(os.listdir(TEST_AUDIO_DIR)) == 0
    if is_debug_mode:
        print("检测到测试目录为空，进入调试模式。将使用训练集中的少量文件进行推理。")
        debug_st_num = 0
        debug_num = 10 # 调试模式下处理 10 个文件
        
        # 获取所有训练声景文件，并选择部分用于调试
        temp_file_list = [f for f in sorted(os.listdir('../input/birdclef-2025/train_soundscapes/'))]
        temp_file_list = [file.split('.')[0] for file in temp_file_list if file.endswith('.ogg')]
        test_file_list_processed = temp_file_list[debug_st_num : debug_st_num + debug_num]
    else:
        print("检测到测试目录非空，运行完整推理模式。")
        test_file_list_raw = [f for f in sorted(os.listdir(TEST_AUDIO_DIR))]
        test_file_list_processed = [file.split('.')[0] for file in test_file_list_raw if file.endswith('.ogg')]
    
    print(f"总计需要处理的声景文件数: {len(test_file_list_processed)}")

    # 1. 运行 NFNet 模型推理
    nfnet_output_csv = run_nfnet_pipeline(test_file_list_processed, debug=is_debug_mode, output_filename="submission_nfnet.csv")

    # 2. 运行 SEResNext 模型推理
    seresnext_cfg = CFG() # 实例化 SEResNext 的配置
    seresnext_output_csv = run_seresnext_inference_pipeline(seresnext_cfg, debug=is_debug_mode, output_filename="submission_seresnext.csv")

    # 3. 执行最终加权混合
    print("\n--- 启动最终加权混合 ---")
    
    # 混合权重：seresnext: 75%, nfnet: 25% (与 Summary 中描述一致)
    blend_weights = [0.75, 0.25] 

    df_seresnext = pd.read_csv(seresnext_output_csv)
    df_nfnet = pd.read_csv(nfnet_output_csv)

    # 为了混合，需要重命名列以避免冲突
    # 将 df_seresnext 的鸟类列名改为 '鸟类名 0'
    df_seresnext = df_seresnext.rename(columns={TARGET : f'{TARGET} 0' for TARGET in SPECIES_LABELS})
    # 将 df_nfnet 的鸟类列名改为 '鸟类名 1'
    df_nfnet = df_nfnet.rename(columns={TARGET : f'{TARGET} 1' for TARGET in SPECIES_LABELS})

    # 根据 'row_id' 合并两个 DataFrame
    final_submission_df = pd.merge(df_seresnext, df_nfnet, on=['row_id'])

    # 对每个鸟类进行加权平均
    for i, target_bird in enumerate(SPECIES_LABELS):
        col_seresnext = f'{target_bird} 0'
        col_nfnet = f'{target_bird} 1'
        # 计算最终预测值
        final_submission_df[target_bird] = (final_submission_df[col_seresnext] * blend_weights[0]) + \
                                            (final_submission_df[col_nfnet] * blend_weights[1])
                 
    # 删除临时列
    for target_bird in SPECIES_LABELS:
        del final_submission_df[f'{target_bird} 0']
        del final_submission_df[f'{target_bird} 1']
        
    # 保存最终提交文件
    final_output_filename = "submission.csv"
    final_submission_df.to_csv(final_output_filename, index=False)
    print(f"最终混合提交文件已保存到 {final_output_filename}")

    end_global_time = time.time()
    total_script_time_min = (end_global_time - start_global_time) / 60
    print(f"\n全部推理和混合过程完成！总耗时: {total_script_time_min:.2f} 分钟。")
    print("---------------------------------------")


if __name__ == "__main__":
    main()