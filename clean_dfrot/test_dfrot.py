#!/usr/bin/env python3
"""
测试DFRot实现的简单脚本
"""

import torch
import numpy as np
import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rotation_utils import get_orthogonal_matrix, random_hadamard_matrix
from quant_utils import Quantizer, identify_massive_activations
from optimize_procrustes import orthogonal_procrustes, optimize_rotation_matrix
from hadamard_utils import fast_hadamard_transform, HadamardTransform


def test_rotation_matrices():
    """测试旋转矩阵生成"""
    print("Testing rotation matrices...")
    
    n = 64
    
    # 测试随机正交矩阵
    Q_random = get_orthogonal_matrix(n, mode="random")
    I = Q_random @ Q_random.T
    error = torch.norm(I - torch.eye(n)) / n
    print(f"  Random orthogonal matrix: orthogonality error = {error:.6f}")
    assert error < 1e-5, "Random orthogonal matrix not orthogonal"
    
    # 测试Hadamard矩阵
    Q_had = get_orthogonal_matrix(n, mode="hadamard")
    I = Q_had @ Q_had.T
    error = torch.norm(I - torch.eye(n)) / n
    print(f"  Hadamard matrix: orthogonality error = {error:.6f}")
    assert error < 1e-5, "Hadamard matrix not orthogonal"
    
    print("  ✓ Rotation matrices test passed")


def test_quantization():
    """测试量化功能"""
    print("\nTesting quantization...")
    
    # 创建测试数据
    x = torch.randn(100, 64) * 2
    
    # 测试4-bit量化
    quantizer = Quantizer(n_bits=4, symmetric=False)
    x_quant = quantizer.quant_dequant(x)
    
    error = torch.norm(x - x_quant) / torch.norm(x)
    print(f"  4-bit quantization error: {error:.4f}")
    
    # 测试massive activation识别
    x_massive = torch.randn(10, 64)
    x_massive[0] = x_massive[0] * 100  # 创建一个massive activation
    
    mask = identify_massive_activations(x_massive.unsqueeze(0), n_bits=4)
    print(f"  Identified {mask.sum().item()} massive activations")
    
    print("  ✓ Quantization test passed")


def test_procrustes():
    """测试Procrustes优化"""
    print("\nTesting Procrustes optimization...")
    
    # 创建测试数据
    n, d = 100, 64
    X = torch.randn(n, d)
    
    # 创建一个已知的旋转矩阵
    R_true = get_orthogonal_matrix(d, mode="random")
    Y = X @ R_true
    
    # 添加噪声
    Y += torch.randn_like(Y) * 0.1
    
    # 求解Procrustes问题
    R_solved = orthogonal_procrustes(X, Y)
    
    # 检查恢复误差
    error = torch.norm(R_solved - R_true, 'fro') / d
    print(f"  Procrustes recovery error: {error:.4f}")
    
    # 检查正交性
    I = R_solved @ R_solved.T
    orth_error = torch.norm(I - torch.eye(d)) / d
    print(f"  Orthogonality error: {orth_error:.6f}")
    assert orth_error < 1e-5, "Procrustes result not orthogonal"
    
    print("  ✓ Procrustes test passed")


def test_dfrot_optimization():
    """测试DFRot优化算法"""
    print("\nTesting DFRot optimization...")
    
    # 创建测试数据
    n_tokens = 500
    hidden_dim = 128
    X = torch.randn(n_tokens, hidden_dim)
    
    # 添加一些massive activations
    X[:5] = X[:5] * 50
    
    # 优化旋转矩阵
    R = optimize_rotation_matrix(
        X,
        gamma=100.0,
        n_bits=4,
        iterations=20,
        init_mode="hadamard",
        verbose=False
    )
    
    # 验证正交性
    I = R @ R.T
    error = torch.norm(I - torch.eye(hidden_dim)) / hidden_dim
    print(f"  Optimized matrix orthogonality error: {error:.6f}")
    assert error < 1e-4, "Optimized matrix not orthogonal"
    
    # 计算量化误差改进
    quantizer = Quantizer(n_bits=4, symmetric=False)
    
    # 原始量化误差
    X_quant_orig = quantizer.quant_dequant(X)
    error_orig = torch.norm(X - X_quant_orig) / torch.norm(X)
    
    # 旋转后量化误差
    X_rotated = X @ R
    X_quant_rot = quantizer.quant_dequant(X_rotated)
    error_rot = torch.norm(X_rotated - X_quant_rot) / torch.norm(X_rotated)
    
    improvement = (error_orig - error_rot) / error_orig * 100
    print(f"  Original error: {error_orig:.4f}")
    print(f"  Rotated error: {error_rot:.4f}")
    print(f"  Improvement: {improvement:.2f}%")
    
    print("  ✓ DFRot optimization test passed")


def test_hadamard_transform():
    """测试Hadamard变换"""
    print("\nTesting Hadamard transform...")
    
    # 测试2的幂维度
    for n in [32, 64, 128]:
        x = torch.randn(10, n)
        transform = HadamardTransform(n)
        
        y = transform(x)
        x_rec = transform.inverse(y)
        
        error = torch.norm(x - x_rec) / torch.norm(x)
        print(f"  n={n}: inverse error = {error:.6f}")
        assert error < 1e-5, f"Hadamard transform failed for n={n}"
    
    print("  ✓ Hadamard transform test passed")


def test_integration():
    """集成测试：完整的DFRot流程"""
    print("\nTesting full DFRot pipeline...")
    
    # 模拟一个小型模型的权重和激活
    batch_size = 2
    seq_len = 16
    hidden_dim = 64
    
    # 创建模拟数据
    activations = torch.randn(batch_size * seq_len, hidden_dim)
    weights = torch.randn(hidden_dim, hidden_dim)
    
    # Step 1: 优化旋转矩阵
    R = optimize_rotation_matrix(
        activations,
        gamma=50.0,
        n_bits=4,
        iterations=10,
        init_mode="hadamard",
        verbose=False
    )
    
    # Step 2: 应用旋转
    activations_rotated = activations @ R
    weights_rotated = R.T @ weights @ R
    
    # Step 3: 量化
    quantizer = Quantizer(n_bits=4, symmetric=False)
    act_quant = quantizer.quant_dequant(activations_rotated)
    weight_quant = quantizer.quant_dequant(weights_rotated)
    
    # Step 4: 计算输出
    output_orig = activations @ weights
    output_quant = act_quant @ weight_quant
    
    # 反旋转输出
    output_quant = output_quant @ R.T
    
    # 计算误差
    error = torch.norm(output_orig - output_quant) / torch.norm(output_orig)
    print(f"  End-to-end quantization error: {error:.4f}")
    
    print("  ✓ Integration test passed")


def main():
    """运行所有测试"""
    print("=" * 60)
    print("DFRot Implementation Test Suite")
    print("=" * 60)
    
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    try:
        test_rotation_matrices()
        test_quantization()
        test_procrustes()
        test_hadamard_transform()
        test_dfrot_optimization()
        test_integration()
        
        print("\n" + "=" * 60)
        print("✓ All tests passed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()