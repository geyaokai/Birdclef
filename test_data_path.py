# -*- coding: utf-8 -*-
"""
用于测试数据路径是否包含预期的 batch npy 文件。
"""
import glob
import os

# --- 请将此路径修改为你要测试的实际路径 ---
data_dir = "/kaggle/input/zwy_bird/"
pattern = "precomputed_melspec_batch*.npy"
file_path_pattern = os.path.join(data_dir, pattern)

print(f"正在检查路径: {data_dir}")
print(f"使用匹配模式: {file_path_pattern}")

# 检查目录是否存在
if not os.path.isdir(data_dir):
    print(f"\n错误：目录不存在 -> {data_dir}")
else:
    print(f"\n目录存在 -> {data_dir}")
    # 查找匹配的文件
    found_files = glob.glob(file_path_pattern)

    if not found_files:
        print(f"\n错误：在目录下未找到任何匹配 '{pattern}' 的文件。")
        # 列出目录下的所有内容以帮助调试
        try:
            print("\n尝试列出目录下的所有内容：")
            all_contents = os.listdir(data_dir)
            if not all_contents:
                print(f" -> 目录 '{data_dir}' 为空。")
            else:
                print(f" -> 目录 '{data_dir}' 下的所有内容 ({len(all_contents)} 项):")
                for item in sorted(all_contents)[:20]:  # 最多显示前20项
                    print(f"    - {item}")
                if len(all_contents) > 20:
                    print("      ... (等)")
        except Exception as e:
            print(f" -> 尝试列出目录内容时出错: {e}")
    else:
        print(f"\n成功找到 {len(found_files)} 个匹配的文件:")
        # 只打印前几个文件名作为示例
        for f in sorted(found_files)[:10]:
            print(f"  - {os.path.basename(f)}")
        if len(found_files) > 10:
            print(f"  ... (以及其他 {len(found_files) - 10} 个文件)")

print("\n检查完成。")
