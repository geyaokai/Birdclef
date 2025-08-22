import os
import glob
import numpy as np
import h5py
from tqdm import tqdm
import sys

# --- 配置 ---
# !!! 修改为你包含所有 batch npy 文件的目录 !!!
# 例如: "/kaggle/input/zwy-bird/"
INPUT_NPY_DIR = "kaggle/input/zwy-bird/"

# 输出 HDF5 文件的路径 (建议放在 kaggle/working/ 下)
OUTPUT_HDF5_PATH = "kaggle/working/all_spectrograms.h5"

# HDF5 数据集名称 (这里我们用 samplename 直接作为 dataset 名称)
# HDF5 内部压缩选项 (可选, 'gzip' 是常用选项)
COMPRESSION = "gzip"
# --- 结束配置 ---


def convert_npy_batches_to_hdf5(npy_dir, hdf5_path, compression=None):
    """
    将指定目录下的 precomputed_melspec_batch*.npy 文件合并到一个 HDF5 文件中。

    Args:
        npy_dir (str): 包含 .npy batch 文件的目录路径。
        hdf5_path (str): 要创建的 HDF5 文件的路径。
        compression (str, optional): HDF5 内部压缩算法 (如 'gzip')。默认为 None (不压缩)。
    """
    npy_files = sorted(
        glob.glob(os.path.join(npy_dir, "precomputed_melspec_batch*.npy"))
    )

    if not npy_files:
        print(
            f"错误: 在目录 '{npy_dir}' 下未找到任何 'precomputed_melspec_batch*.npy' 文件。"
        )
        sys.exit(1)  # 退出脚本

    print(f"找到 {len(npy_files)} 个 .npy batch 文件。")
    print(f"将转换并保存到 HDF5 文件: {hdf5_path}")

    total_samples = 0
    skipped_duplicates = 0
    error_count = 0

    try:
        # 使用 'w' 模式创建或覆盖 HDF5 文件
        with h5py.File(hdf5_path, "w") as hf:
            print("开始处理 .npy 文件并写入 HDF5...")
            # 遍历所有 .npy 文件
            for npy_file in tqdm(npy_files, desc="处理 Batch 文件"):
                try:
                    # 加载 .npy 文件中的字典
                    data_dict = np.load(npy_file, allow_pickle=True).item()

                    # 直接遍历字典
                    for samplename, spec_array in data_dict.items():
                        if samplename in hf:
                            skipped_duplicates += 1
                            continue

                        try:
                            # 将每个频谱图作为一个 dataset 存入 HDF5 文件
                            # 使用 samplename 作为 dataset 的名字
                            # 确保 spec_array 是 numpy array
                            if not isinstance(spec_array, np.ndarray):
                                print(
                                    f"\n警告: 样本 '{samplename}' 的数据不是 numpy array (类型: {type(spec_array)})，尝试转换..."
                                )
                                spec_array = np.array(spec_array)

                            hf.create_dataset(
                                samplename, data=spec_array, compression=compression
                            )
                            total_samples += 1
                        except Exception as write_e:
                            print(
                                f"\n错误: 写入样本 '{samplename}' (来自文件 {npy_file}) 到 HDF5 时出错: {write_e}"
                            )
                            error_count += 1

                except Exception as load_e:
                    print(f"\n错误: 加载或处理文件 '{npy_file}' 时出错: {load_e}")
                    error_count += 1

    except Exception as file_e:
        print(f"\n错误: 创建或写入 HDF5 文件 '{hdf5_path}' 时发生严重错误: {file_e}")
        sys.exit(1)  # 退出脚本

    print("\n--- 转换完成 ---")
    print(f"成功处理了 {len(npy_files)} 个 .npy 文件。")
    print(f"总共写入了 {total_samples} 个唯一样本到 HDF5 文件。")
    if skipped_duplicates > 0:
        print(f"跳过了 {skipped_duplicates} 个重复的样本名。")
    if error_count > 0:
        print(f"过程中遇到了 {error_count} 个加载或写入错误。")
    print(f"HDF5 文件已保存到: {hdf5_path}")


if __name__ == "__main__":
    # 确保输入目录存在
    if not os.path.isdir(INPUT_NPY_DIR):
        print(f"错误: 输入目录 '{INPUT_NPY_DIR}' 不存在或不是一个目录。")
        sys.exit(1)

    # 确保输出目录存在 (如果 HDF5 文件路径包含目录)
    output_dir = os.path.dirname(OUTPUT_HDF5_PATH)
    if output_dir and not os.path.exists(output_dir):
        print(f"创建输出目录: {output_dir}")
        os.makedirs(output_dir)

    convert_npy_batches_to_hdf5(
        INPUT_NPY_DIR, OUTPUT_HDF5_PATH, compression=COMPRESSION
    )
