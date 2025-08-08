"""
QuaRot 使用示例

演示如何使用 QuaRot 对模型进行量化的完整例子。
"""

import torch
import torch.nn as nn
from typing import Optional

# 导入核心模块
from core.hadamard import HadamardTransform, random_hadamard_matrix
from core.rotation import WeightRotation, LayerNormFusion
from core.quantization import QuantizationConfig, WeightQuantizer, ActivationQuantizer
from quarot_pipeline import QuaRotPipeline, create_quarot_model


def example_hadamard_transform():
    """示例1: Hadamard 变换的基本使用"""
    print("=" * 50)
    print("示例1: Hadamard 变换")
    print("=" * 50)
    
    # 创建输入张量
    batch_size, seq_len, hidden_dim = 2, 128, 512
    x = torch.randn(batch_size, seq_len, hidden_dim)
    
    # 方法1: 使用 HadamardTransform 类
    transform = HadamardTransform(size=hidden_dim, randomized=True)
    x_transformed = transform.forward(x)
    x_recovered = transform.inverse(x_transformed)
    
    print(f"输入形状: {x.shape}")
    print(f"变换后形状: {x_transformed.shape}")
    print(f"恢复误差: {(x - x_recovered).abs().max().item():.6f}")
    
    # 方法2: 直接生成随机 Hadamard 矩阵
    H = random_hadamard_matrix(hidden_dim)
    x_transformed_2 = torch.matmul(x, H.T)
    
    print(f"随机 Hadamard 矩阵形状: {H.shape}")
    print(f"矩阵正交性检验: {torch.allclose(torch.matmul(H, H.T), torch.eye(hidden_dim))}")
    print()


def example_weight_rotation():
    """示例2: 权重旋转"""
    print("=" * 50)
    print("示例2: 权重旋转")
    print("=" * 50)
    
    # 创建模拟的线性层
    hidden_dim = 512
    linear = nn.Linear(hidden_dim, hidden_dim)
    
    # 保存原始权重
    original_weight = linear.weight.data.clone()
    
    # 应用权重旋转
    rotation = WeightRotation(hidden_dim)
    rotation.rotate_linear_weight(linear, pre_rotate=True, post_rotate=True)
    
    print(f"原始权重形状: {original_weight.shape}")
    print(f"旋转后权重形状: {linear.weight.shape}")
    print(f"权重变化范围: {(linear.weight - original_weight).abs().max().item():.4f}")
    
    # 验证旋转保持了权重的 Frobenius 范数
    original_norm = original_weight.norm('fro')
    rotated_norm = linear.weight.norm('fro')
    print(f"原始 Frobenius 范数: {original_norm:.4f}")
    print(f"旋转后 Frobenius 范数: {rotated_norm:.4f}")
    print(f"范数保持: {torch.allclose(original_norm, rotated_norm, rtol=1e-3)}")
    print()


def example_quantization():
    """示例3: 量化操作"""
    print("=" * 50)
    print("示例3: 量化操作")
    print("=" * 50)
    
    # 创建量化配置
    config = QuantizationConfig(
        w_bits=4,
        a_bits=4,
        a_clip_ratio=0.9,
        kv_clip_ratio=0.95
    )
    
    # 权重量化
    weight = torch.randn(512, 512)
    weight_quantizer = WeightQuantizer(config)
    w_q, w_scale, w_zero = weight_quantizer.quantize(weight)
    
    print(f"原始权重范围: [{weight.min():.4f}, {weight.max():.4f}]")
    print(f"量化权重范围: [{w_q.min():.0f}, {w_q.max():.0f}]")
    print(f"量化 scale 形状: {w_scale.shape}")
    
    # 激活量化
    batch_size, seq_len, hidden_dim = 2, 128, 512
    activation = torch.randn(batch_size, seq_len, hidden_dim)
    act_quantizer = ActivationQuantizer(config)
    a_q, a_scale = act_quantizer(activation)
    
    print(f"\n激活形状: {activation.shape}")
    print(f"量化激活形状: {a_q.shape}")
    print(f"Per-token scale 形状: {a_scale.shape}")
    
    # 计算量化误差
    from core.quantization import dequantize_symmetric
    w_deq = dequantize_symmetric(w_q, w_scale)
    quantization_error = (weight - w_deq).abs().mean()
    print(f"\n权重量化平均误差: {quantization_error:.6f}")
    print()


def example_simple_model():
    """示例4: 简单模型的完整 QuaRot 流程"""
    print("=" * 50)
    print("示例4: 简单模型量化")
    print("=" * 50)
    
    # 创建一个简单的 transformer 块
    class SimpleTransformerBlock(nn.Module):
        def __init__(self, hidden_dim=512, n_heads=8):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.n_heads = n_heads
            self.head_dim = hidden_dim // n_heads
            
            # Layer norms
            self.input_layernorm = nn.LayerNorm(hidden_dim)
            self.post_attention_layernorm = nn.LayerNorm(hidden_dim)
            
            # Attention
            self.self_attn = nn.ModuleDict({
                'q_proj': nn.Linear(hidden_dim, hidden_dim),
                'k_proj': nn.Linear(hidden_dim, hidden_dim),
                'v_proj': nn.Linear(hidden_dim, hidden_dim),
                'o_proj': nn.Linear(hidden_dim, hidden_dim)
            })
            
            # FFN
            self.mlp = nn.ModuleDict({
                'up_proj': nn.Linear(hidden_dim, hidden_dim * 4),
                'gate_proj': nn.Linear(hidden_dim, hidden_dim * 4),
                'down_proj': nn.Linear(hidden_dim * 4, hidden_dim)
            })
    
    # 创建模型
    model = SimpleTransformerBlock()
    
    # 统计原始参数
    total_params = sum(p.numel() for p in model.parameters())
    param_size_mb = total_params * 4 / 1024 / 1024  # FP32
    
    print(f"模型参数量: {total_params:,}")
    print(f"原始模型大小: {param_size_mb:.2f} MB (FP32)")
    
    # QuaRot 量化配置
    model_config = {
        'hidden_dim': 512,
        'n_heads': 8,
        'head_dim': 64,
        'n_layers': 1,
        'device': 'cpu',
        'dtype': torch.float32
    }
    
    quant_config = QuantizationConfig(
        w_bits=4,
        a_bits=4,
        k_bits=4,
        v_bits=4
    )
    
    # 应用 QuaRot
    pipeline = QuaRotPipeline(quant_config, model_config)
    
    # Stage 1: 准备模型
    print("\nStage 1: 准备模型...")
    
    # 1a. 融合 layer norm
    ln = model.input_layernorm
    linear_layers = [
        model.self_attn['q_proj'],
        model.self_attn['k_proj'],
        model.self_attn['v_proj']
    ]
    LayerNormFusion.fuse_ln_linear(ln, linear_layers)
    
    # 1b. 旋转权重
    rotation = WeightRotation(model_config['hidden_dim'])
    rotation.rotate_attention_weights(
        model.self_attn['q_proj'],
        model.self_attn['k_proj'],
        model.self_attn['v_proj'],
        model.self_attn['o_proj']
    )
    
    print("✓ LayerNorm 融合完成")
    print("✓ 权重旋转完成")
    
    # Stage 2: 量化
    print("\nStage 2: 量化模型...")
    
    # 简化的权重量化
    weight_quantizer = WeightQuantizer(quant_config)
    for name, param in model.named_parameters():
        if 'weight' in name and param.dim() == 2:
            w_q, scale, _ = weight_quantizer.quantize(param.data)
            print(f"  量化 {name}: {param.shape} -> INT4")
    
    # 量化后模型大小
    quantized_size_mb = total_params * 4 / 8 / 1024 / 1024  # 4-bit
    compression_ratio = param_size_mb / quantized_size_mb
    
    print(f"\n量化后模型大小: {quantized_size_mb:.2f} MB (INT4)")
    print(f"压缩比: {compression_ratio:.1f}x")
    print(f"内存节省: {(1 - quantized_size_mb/param_size_mb)*100:.1f}%")
    print()


def example_outlier_removal():
    """示例5: 展示异常值消除效果"""
    print("=" * 50)
    print("示例5: 异常值消除效果")
    print("=" * 50)
    
    # 创建带有异常值的激活
    hidden_dim = 512
    batch_size, seq_len = 2, 128
    
    # 正常激活
    activation = torch.randn(batch_size, seq_len, hidden_dim) * 0.1
    
    # 添加异常值 (outliers)
    outlier_dims = [0, 10, 100, 200]  # 异常值维度
    for dim in outlier_dims:
        activation[:, :, dim] *= 100  # 放大100倍作为异常值
    
    print(f"原始激活统计:")
    print(f"  均值: {activation.mean():.4f}")
    print(f"  标准差: {activation.std():.4f}")
    print(f"  最大值: {activation.max():.4f}")
    print(f"  最小值: {activation.min():.4f}")
    
    # 应用 Hadamard 变换
    H = random_hadamard_matrix(hidden_dim)
    activation_rotated = torch.matmul(activation, H.T)
    
    print(f"\n旋转后激活统计:")
    print(f"  均值: {activation_rotated.mean():.4f}")
    print(f"  标准差: {activation_rotated.std():.4f}")
    print(f"  最大值: {activation_rotated.max():.4f}")
    print(f"  最小值: {activation_rotated.min():.4f}")
    
    # 计算每个维度的最大值
    max_per_dim_original = activation.abs().max(dim=0)[0].max(dim=0)[0]
    max_per_dim_rotated = activation_rotated.abs().max(dim=0)[0].max(dim=0)[0]
    
    print(f"\n异常值分析:")
    print(f"  原始最大维度值: {max_per_dim_original.max():.4f}")
    print(f"  旋转后最大维度值: {max_per_dim_rotated.max():.4f}")
    print(f"  异常值降低比例: {(1 - max_per_dim_rotated.max()/max_per_dim_original.max())*100:.1f}%")
    
    # 可视化异常值分布
    import numpy as np
    
    original_outlier_count = (max_per_dim_original > 1.0).sum().item()
    rotated_outlier_count = (max_per_dim_rotated > 1.0).sum().item()
    
    print(f"\n异常维度数量 (>1.0):")
    print(f"  原始: {original_outlier_count}/{hidden_dim}")
    print(f"  旋转后: {rotated_outlier_count}/{hidden_dim}")
    print()


def main():
    """运行所有示例"""
    print("\n" + "=" * 50)
    print(" QuaRot 核心方法使用示例")
    print("=" * 50 + "\n")
    
    # 运行各个示例
    example_hadamard_transform()
    example_weight_rotation()
    example_quantization()
    example_simple_model()
    example_outlier_removal()
    
    print("=" * 50)
    print("所有示例运行完成!")
    print("=" * 50)


if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)
    
    # 运行示例
    main()