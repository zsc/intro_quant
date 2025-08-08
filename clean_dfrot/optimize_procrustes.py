import torch
import numpy as np
from typing import Optional, Tuple
from rotation_utils import get_orthogonal_matrix
from quant_utils import Quantizer, identify_massive_activations


def orthogonal_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """求解正交Procrustes问题
    
    找到最优正交矩阵R使得 ||X @ R - Y||_F 最小
    
    Args:
        X: 源矩阵 [n, d]
        Y: 目标矩阵 [n, d]
    
    Returns:
        R: 最优正交矩阵 [d, d]
    """
    # 计算相关矩阵
    C = X.T @ Y
    
    # SVD分解
    U, S, Vt = torch.linalg.svd(C, full_matrices=False)
    
    # 最优旋转矩阵
    R = U @ Vt
    
    return R


def compute_quantization_error(X: torch.Tensor, R: torch.Tensor, 
                              n_bits: int = 4, symmetric: bool = False) -> float:
    """计算旋转后的量化误差"""
    quantizer = Quantizer(n_bits, symmetric=symmetric)
    
    # 旋转
    X_rotated = X @ R
    
    # 量化-反量化
    X_quant = quantizer.quant_dequant(X_rotated)
    
    # 计算误差
    error = torch.norm(X_rotated - X_quant, p='fro').item()
    
    return error


def optimize_rotation_matrix(X_cal: torch.Tensor, 
                           gamma: float = 100.0,
                           n_bits: int = 4,
                           iterations: int = 100,
                           init_mode: str = "hadamard",
                           verbose: bool = True) -> torch.Tensor:
    """优化旋转矩阵以最小化量化误差（DFRot核心算法）
    
    Args:
        X_cal: 校准数据 [n_tokens, hidden_dim]
        gamma: massive activation的权重
        n_bits: 量化位数
        iterations: 迭代次数
        init_mode: 初始化模式 ("hadamard" or "random")
        verbose: 是否打印进度
    
    Returns:
        R: 优化后的旋转矩阵 [hidden_dim, hidden_dim]
    """
    n_tokens, hidden_dim = X_cal.shape
    device = X_cal.device
    dtype = X_cal.dtype
    
    # 初始化旋转矩阵
    R = get_orthogonal_matrix(hidden_dim, mode=init_mode).to(device).to(dtype)
    
    # 识别massive activation tokens
    massive_mask = identify_massive_activations(X_cal.unsqueeze(0), n_bits).squeeze(0)
    n_massive = massive_mask.sum().item()
    
    if verbose:
        print(f"Found {n_massive}/{n_tokens} massive activation tokens ({n_massive/n_tokens*100:.2f}%)")
    
    # 构造加权数据集
    X_weighted = X_cal.clone()
    X_weighted[massive_mask] *= gamma
    
    # 量化器
    quantizer = Quantizer(n_bits, symmetric=False)
    
    best_error = float('inf')
    best_R = R.clone()
    
    for iteration in range(iterations):
        # Step 1: 计算当前旋转后的量化结果
        X_rotated = X_weighted @ R
        
        # 逐token量化（动态量化）
        X_quantized = []
        for i in range(n_tokens):
            token = X_rotated[i:i+1]
            scale, zero_point = quantizer.find_params(token)
            q = quantizer.quantize(token, scale, zero_point)
            dq = quantizer.dequantize(q, scale, zero_point)
            X_quantized.append(dq)
        
        X_quantized = torch.cat(X_quantized, dim=0)
        
        # Step 2: Procrustes优化求解增量旋转
        R_delta = orthogonal_procrustes(X_rotated, X_quantized)
        
        # Step 3: 更新旋转矩阵
        R_new = R @ R_delta
        
        # Step 4: 评估新旋转矩阵的误差
        error_old = torch.norm(X_rotated - X_quantized, p='fro').item()
        
        X_rotated_new = X_weighted @ R_new
        X_quantized_new = []
        for i in range(n_tokens):
            token = X_rotated_new[i:i+1]
            scale, zero_point = quantizer.find_params(token)
            q = quantizer.quantize(token, scale, zero_point)
            dq = quantizer.dequantize(q, scale, zero_point)
            X_quantized_new.append(dq)
        X_quantized_new = torch.cat(X_quantized_new, dim=0)
        
        error_new = torch.norm(X_rotated_new - X_quantized_new, p='fro').item()
        
        # Step 5: 判断是否接受更新
        if error_new < error_old - 0.1:  # 有足够改进才更新
            R = R_new
            if error_new < best_error:
                best_error = error_new
                best_R = R.clone()
            
            if verbose and iteration % 10 == 0:
                print(f"Iteration {iteration}: error = {error_new:.4f} (improved from {error_old:.4f})")
        else:
            if verbose:
                print(f"Converged at iteration {iteration}")
            break
        
        # 确保正交性（数值稳定性）
        if iteration % 20 == 0:
            U, S, Vt = torch.linalg.svd(R, full_matrices=False)
            R = U @ Vt
    
    # 验证最终结果
    if verbose:
        # 计算原始数据的量化误差
        error_original = compute_quantization_error(X_cal, torch.eye(hidden_dim, device=device, dtype=dtype), n_bits)
        
        # 计算优化后的量化误差
        error_optimized = compute_quantization_error(X_cal, best_R, n_bits)
        
        print(f"\nOptimization complete:")
        print(f"  Original quantization error: {error_original:.4f}")
        print(f"  Optimized quantization error: {error_optimized:.4f}")
        print(f"  Improvement: {(error_original - error_optimized) / error_original * 100:.2f}%")
        
        # 分别计算massive和normal tokens的改进
        X_massive = X_cal[massive_mask]
        X_normal = X_cal[~massive_mask]
        
        if len(X_massive) > 0:
            error_massive_orig = compute_quantization_error(X_massive, torch.eye(hidden_dim, device=device, dtype=dtype), n_bits)
            error_massive_opt = compute_quantization_error(X_massive, best_R, n_bits)
            print(f"  Massive tokens improvement: {(error_massive_orig - error_massive_opt) / error_massive_orig * 100:.2f}%")
        
        if len(X_normal) > 0:
            error_normal_orig = compute_quantization_error(X_normal, torch.eye(hidden_dim, device=device, dtype=dtype), n_bits)
            error_normal_opt = compute_quantization_error(X_normal, best_R, n_bits)
            print(f"  Normal tokens improvement: {(error_normal_orig - error_normal_opt) / error_normal_orig * 100:.2f}%")
    
    return best_R


def optimize_rotation_for_layer(calibration_data: torch.Tensor,
                               layer_idx: int,
                               gamma: float = 100.0,
                               n_bits: int = 4,
                               init_mode: str = "hadamard") -> torch.Tensor:
    """为特定层优化旋转矩阵
    
    Args:
        calibration_data: 该层的校准激活值
        layer_idx: 层索引
        gamma: massive activation权重
        n_bits: 量化位数
        init_mode: 初始化模式
    
    Returns:
        优化后的旋转矩阵
    """
    print(f"\nOptimizing rotation matrix for layer {layer_idx}")
    print(f"Calibration data shape: {calibration_data.shape}")
    
    # 展平为2D: [n_tokens, hidden_dim]
    if len(calibration_data.shape) > 2:
        calibration_data = calibration_data.view(-1, calibration_data.shape[-1])
    
    # 优化旋转矩阵
    R = optimize_rotation_matrix(
        calibration_data,
        gamma=gamma,
        n_bits=n_bits,
        iterations=100,
        init_mode=init_mode,
        verbose=True
    )
    
    return R


def save_rotation_matrices(rotation_matrices: dict, save_path: str):
    """保存旋转矩阵"""
    torch.save(rotation_matrices, save_path)
    print(f"Saved rotation matrices to {save_path}")


def load_rotation_matrices(load_path: str) -> dict:
    """加载旋转矩阵"""
    rotation_matrices = torch.load(load_path)
    print(f"Loaded rotation matrices from {load_path}")
    return rotation_matrices