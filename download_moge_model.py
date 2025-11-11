#!/usr/bin/env python3
"""
下载 MoGe 模型到本地
====================================
从 HuggingFace 下载完整的 MoGe 模型并保存到本地目录
"""

import argparse
import os

parser = argparse.ArgumentParser(description='下载 MoGe 模型到本地')
parser.add_argument(
    '--model_name',
    type=str,
    default='Ruicheng/moge-2-vitl-normal',
    help='HuggingFace 模型名称'
)
parser.add_argument(
    '--save_dir',
    type=str,
    default='./Ruicheng/moge-2-vitl-normal-full',
    help='保存模型的本地目录'
)
args = parser.parse_args()

print("=" * 80)
print("下载 MoGe 模型到本地")
print("=" * 80)
print()
print(f"模型名称: {args.model_name}")
print(f"保存目录: {args.save_dir}")
print()

# 导入 MoGe
try:
    from moge.model.v2 import MoGeModel
    print("✅ MoGe 库导入成功")
except ImportError as e:
    print(f"❌ MoGe 库导入失败: {e}")
    print("请安装: pip install git+https://github.com/microsoft/MoGe.git")
    exit(1)

# 下载模型
print()
print(f"正在从 HuggingFace 下载模型...")
print(f"这可能需要几分钟，请耐心等待...")
print()

try:
    model = MoGeModel.from_pretrained(args.model_name)
    print(f"✅ 模型下载成功")
except Exception as e:
    print(f"❌ 模型下载失败: {e}")
    exit(1)

# 保存到本地
print()
print(f"正在保存模型到: {args.save_dir}")

try:
    os.makedirs(os.path.dirname(args.save_dir), exist_ok=True)
    model.save_pretrained(args.save_dir)
    print(f"✅ 模型已保存到: {args.save_dir}")
except Exception as e:
    print(f"❌ 模型保存失败: {e}")
    exit(1)

# 验证
print()
print("验证保存的文件:")
if os.path.exists(args.save_dir):
    files = os.listdir(args.save_dir)
    for f in files:
        size = os.path.getsize(os.path.join(args.save_dir, f))
        print(f"  - {f} ({size / 1024 / 1024:.2f} MB)")
else:
    print(f"  ❌ 目录不存在: {args.save_dir}")

print()
print("=" * 80)
print("完成！")
print("=" * 80)
print()
print("现在你可以使用以下命令加载本地模型:")
print(f"  python test_moge_simple.py --model_path {args.save_dir}")
print()
