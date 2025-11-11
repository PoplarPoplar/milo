"""
测试 MoGe 集成
验证 MoGe 是否正确安装并可以使用
"""
import torch
import numpy as np
from PIL import Image
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

def test_moge_import():
    """测试 MoGe 是否可以导入"""
    print("=" * 60)
    print("测试 1: MoGe 导入")
    print("=" * 60)
    try:
        from regularization.depth.moge import (
            load_moge, 
            apply_moge, 
            normalize_depth_for_loss,
            MOGE_AVAILABLE
        )
        print("✅ MoGe 模块导入成功")
        
        if MOGE_AVAILABLE:
            print("✅ MoGe 库可用")
            return True
        else:
            print("❌ MoGe 库未安装")
            print("   请运行: pip install git+https://github.com/microsoft/MoGe.git")
            return False
    except Exception as e:
        print(f"❌ MoGe 模块导入失败: {e}")
        return False


def test_moge_model_loading():
    """测试 MoGe 模型加载"""
    print("\n" + "=" * 60)
    print("测试 2: MoGe 模型加载")
    print("=" * 60)
    try:
        from regularization.depth.moge import load_moge
        
        print("正在加载 MoGe 模型...")
        model = load_moge(
            model_name='microsoft/MoGe',
            device='cpu'  # 使用 CPU 避免 GPU 内存问题
        )
        print("✅ MoGe 模型加载成功")
        return True, model
    except Exception as e:
        print(f"❌ MoGe 模型加载失败: {e}")
        return False, None


def test_moge_inference(model):
    """测试 MoGe 推理"""
    print("\n" + "=" * 60)
    print("测试 3: MoGe 推理")
    print("=" * 60)
    try:
        from regularization.depth.moge import apply_moge, normalize_depth_for_loss
        
        # 创建测试图像
        test_image = torch.rand(256, 256, 3)  # 小尺寸测试
        print(f"测试图像尺寸: {test_image.shape}")
        
        # 推理
        print("正在进行深度估计...")
        depth = apply_moge(model, test_image, max_resolution=256)
        
        print(f"✅ 深度估计成功")
        print(f"   输出尺寸: {depth.shape}")
        print(f"   深度范围: [{depth.min():.4f}, {depth.max():.4f}]")
        
        # 归一化
        normalized_depth = normalize_depth_for_loss(depth)
        print(f"   归一化深度范围: [{normalized_depth.min():.4f}, {normalized_depth.max():.4f}]")
        
        return True
    except Exception as e:
        print(f"❌ MoGe 推理失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_regularizer_integration():
    """测试正则化器集成"""
    print("\n" + "=" * 60)
    print("测试 4: 正则化器集成")
    print("=" * 60)
    try:
        from regularization.regularizer.depth_order import (
            initialize_depth_order_supervision,
            initialize_depth_order_supervision_moge,
            compute_depth_order_regularization
        )
        print("✅ 深度顺序正则化器导入成功")
        print("   - initialize_depth_order_supervision (DAv2)")
        print("   - initialize_depth_order_supervision_moge (MoGe)")
        print("   - compute_depth_order_regularization")
        return True
    except Exception as e:
        print(f"❌ 正则化器导入失败: {e}")
        return False


def test_config_file():
    """测试配置文件"""
    print("\n" + "=" * 60)
    print("测试 5: 配置文件")
    print("=" * 60)
    
    config_path = os.path.join(
        os.path.dirname(__file__), 
        '..', 'milo', 'configs', 'depth_order', 'moge.yaml'
    )
    
    if os.path.exists(config_path):
        print(f"✅ MoGe 配置文件存在: {config_path}")
        
        # 尝试加载配置
        try:
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            print("   配置内容:")
            for key, value in config.items():
                print(f"     {key}: {value}")
            
            # 检查必需字段
            required_fields = ['depth_estimator', 'moge_model_name']
            missing_fields = [f for f in required_fields if f not in config]
            
            if missing_fields:
                print(f"⚠️  缺少必需字段: {missing_fields}")
                return False
            else:
                print("✅ 配置文件格式正确")
                return True
                
        except Exception as e:
            print(f"❌ 配置文件加载失败: {e}")
            return False
    else:
        print(f"❌ 配置文件不存在: {config_path}")
        return False


def main():
    """主测试函数"""
    print("\n" + "🔧" * 30)
    print("MoGe 集成测试")
    print("🔧" * 30 + "\n")
    
    results = {}
    
    # 测试 1: 导入
    results['import'] = test_moge_import()
    
    if not results['import']:
        print("\n" + "=" * 60)
        print("⚠️  MoGe 未安装，跳过后续测试")
        print("=" * 60)
        print("\n安装命令:")
        print("  pip install git+https://github.com/microsoft/MoGe.git")
        return
    
    # 测试 2: 模型加载
    success, model = test_moge_model_loading()
    results['model_loading'] = success
    
    if not success:
        print("\n" + "=" * 60)
        print("⚠️  模型加载失败，跳过推理测试")
        print("=" * 60)
    else:
        # 测试 3: 推理
        results['inference'] = test_moge_inference(model)
    
    # 测试 4: 正则化器集成
    results['regularizer'] = test_regularizer_integration()
    
    # 测试 5: 配置文件
    results['config'] = test_config_file()
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    for test_name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{test_name.ljust(20)}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 所有测试通过！MoGe 集成成功！")
        print("\n现在可以使用 MoGe 进行训练：")
        print("  python train.py ... --depth_order --depth_order_config moge")
    else:
        print("⚠️  部分测试失败，请检查上述错误信息")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
