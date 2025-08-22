# BirdCLEF 2025 音频分类项目

本项目旨在利用深度学习技术对鸟类音频进行分类，以参与 BirdCLEF 2025 竞赛。项目采用 PyTorch 框架进行模型训练，使用 HDF5 文件存储预计算的梅尔频谱图以提高数据加载效率，并通过 OpenVINO 对模型进行优化以加速推理过程。

## 主要功能和脚本

该项目包含以下主要脚本和模块：

**1. 数据准备与处理:**

*   `dataset.py`: 定义了核心的 PyTorch `Dataset` 类 (`BirdCLEFDataset`)。
    *   负责加载音频文件或预计算的频谱图。
    *   执行音频预处理，包括计算梅尔频谱图。
    *   包含可选的人声过滤逻辑。
    *   实现数据增强（如 Time/Frequency Masking, CutMix）。
    *   支持从分批的 `.npy` 文件或单个 HDF5 文件加载数据。
    *   处理主标签和次要标签编码。
*   `convert_npy_to_hdf5.py`: 将多个预计算的梅尔频谱图 `.npy` batch 文件合并为一个 HDF5 文件 (`all_spectrograms.h5`)，方便训练时快速读取。
*   `test_data_path.py`: 一个辅助脚本，用于检查指定的数据路径下是否存在预期的 `.npy` batch 文件。
*   `animal-sound-denoising-and-u-net-training.ipynb`: (可选) Jupyter Notebook，演示了如何：
    *   使用 `noisereduce` 库进行噪声消除。
    *   训练一个 U-Net 模型 (`unet_denoiser_best_model.h5`) 对频谱图进行去噪。此 U-Net 模型可被 `[Train]-effb0-focal copy.py` 脚本使用。
*   `bc25-separation-voice-from-data.ipynb`: (可选) Jupyter Notebook，用于从训练音频数据中分离和识别人声片段。这可能用于生成人声时间戳数据 (`train_voice_data.pkl`)，该数据可在 `dataset.py` 中用于过滤掉包含人声的音频片段。
*   `EDA_batches.py`: (当前为空) 用于探索性数据分析 (EDA) 的占位脚本。


**2. 模型训练:**

*   `[Train]-effb0.py`: 主要的 PyTorch 训练脚本。
    *   使用 `efficientnet_b0` 模型架构 (通过 `timm` 库加载)。
    *   从 HDF5 文件加载预计算的频谱图数据。
    *   支持 K-Fold 交叉验证。
    *   实现了断点续练功能 (保存/加载 `_latest.pth`)。
    *   保存验证集上性能最佳的模型 (`_best.pth`)。
    *   使用 `BCEWithLogitsLoss` 作为损失函数。
    *   支持 Mixup 数据增强。
    *   包含多种优化器 (AdamW) 和学习率调度器 (CosineAnnealingLR) 选项。
*   `[Train]-effb0-focal copy.py`: `[Train]-effb0.py` 的一个变体版本。
    *   集成了 U-Net 去噪：在 `Dataset` 加载频谱图后，使用预训练的 U-Net 模型 (`unet_denoiser_best_model.h5`) 对其进行去噪处理。
    *   使用 `FocalLoss` 代替 `BCEWithLogitsLoss` 作为损失函数。

**3. 模型转换:**

*   `convertmodel.py`: 将训练好的 PyTorch 模型检查点 (`.pth`) 转换为更适合推理的格式。
    *   PyTorch (`.pth`) -> ONNX (`.onnx`)
    *   ONNX (`.onnx`) -> OpenVINO Intermediate Representation (IR) (`.xml` + `.bin`)

**4. 推理:**

*   `[Infer].py`: 使用 OpenVINO 进行高效推理的脚本。
    *   加载转换后的 OpenVINO IR 模型。
    *   处理测试集音频文件 (`test_soundscapes/`)：
        *   按指定窗口和步长分割音频。
        *   为每个音频块计算梅尔频谱图。
    *   执行模型推理，支持多模型集成（对不同 Fold 的模型结果进行平均）。
    *   支持测试时增强 (TTA)，如水平/垂直翻转频谱图。
    *   生成符合竞赛格式的提交文件 (`submission.csv`)。
    *   应用时间平滑后处理步骤，以提高预测的连续性。

## 工作流程

典型的项目工作流程如下：

1.  **(可选)** 运行 `animal-sound-denoising-and-u-net-training.ipynb` 训练 U-Net 去噪模型 (如果计划使用 `[Train]-effb0-focal copy.py`)。
2.  **(如果需要从头处理)** 运行 `dataset.py` 中的预计算逻辑（或已集成在训练脚本中的类似功能）生成梅尔频谱图，并可能保存为 `.npy` batch 文件。
3.  运行 `convert_npy_to_hdf5.py` 将所有 `.npy` batch 文件合并为 `all_spectrograms.h5`。
4.  修改 `[Train]-effb0.py` 或 `[Train]-effb0-focal copy.py` 中的 `CFG` 类配置（特别是输入 HDF5 文件路径、输出目录等）。
5.  运行选择的训练脚本 (`[Train]-effb0.py` 或 `[Train]-effb0-focal copy.py`) 来训练模型。这将生成 `.pth` 检查点文件。
6.  修改 `convertmodel.py` 中的 `CFG_Inference` 配置（主要是包含 `.pth` 文件的目录）。
7.  运行 `convertmodel.py` 将训练好的 `.pth` 文件转换为 ONNX 和 OpenVINO 格式。
8.  修改 `[Infer].py` 中的 `CFG_Inference` 配置（指定 OpenVINO 模型目录、测试音频目录等）。
9.  运行 `[Infer].py` 使用 OpenVINO 模型进行推理，生成最终的 `submission.csv` 文件。

## 主要依赖项

本项目依赖于以下主要的 Python 库：

*   `torch`: PyTorch 深度学习框架。
*   `timm`: PyTorch 图像模型库 (用于 EfficientNet)。
*   `openvino-dev`: OpenVINO 开发工具和运行时。
*   `librosa`: 音频分析库。
*   `soundfile`: 音频文件读写 (特别是 OGG)。
*   `numpy`: 数值计算。
*   `pandas`: 数据处理和 CSV 文件操作。
*   `h5py`: HDF5 文件读写。
*   `noisereduce`: (可选) 音频降噪。
*   `tensorflow` & `keras`: (可选, 用于 U-Net 模型训练/加载)。
*   `scikit-learn`: 用于交叉验证和评估指标 (AUC)。
*   `opencv-python`: 图像处理 (用于频谱图缩放)。
*   `tqdm`: 进度条显示。
*   `matplotlib`, `seaborn`: (可选) 数据可视化。

## 配置

请务必检查并根据你的环境修改各个脚本中的配置类（通常命名为 `CFG` 或 `CFG_Inference`），特别是以下路径设置：

*   输入数据路径 (训练 CSV, HDF5 文件, 测试音频)。
*   模型文件路径 (PyTorch checkpoints, ONNX, OpenVINO IR)。
*   输出目录 (保存训练好的模型、日志、提交文件)。

## 注意事项

*   U-Net 去噪是一个可选步骤，主要集成在 `[Train]-effb0-focal copy.py` 中。如果使用此脚本，请确保已训练并提供了 U-Net 模型文件 (`.h5`)。
*   训练和推理流程高度依赖于预计算的梅尔频谱图数据，这些数据应存储在 HDF5 文件中。
*   脚本中的文件路径可能需要根据你的具体环境（例如本地机器或 Kaggle 环境）进行调整。
