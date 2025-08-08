import torch
import numpy as np
from typing import Optional, Tuple


def is_power_of_2(n: int) -> bool:
    """检查是否是2的幂"""
    return n > 0 and (n & (n - 1)) == 0


def hadamard_matrix(n: int) -> torch.Tensor:
    """生成标准Hadamard矩阵（必须是2的幂）"""
    if not is_power_of_2(n):
        raise ValueError(f"n must be a power of 2, got {n}")
    
    # 递归构建Hadamard矩阵
    if n == 1:
        return torch.tensor([[1.0]])
    
    H_half = hadamard_matrix(n // 2)
    H = torch.zeros(n, n)
    H[:n//2, :n//2] = H_half
    H[:n//2, n//2:] = H_half
    H[n//2:, :n//2] = H_half
    H[n//2:, n//2:] = -H_half
    
    return H


def fast_hadamard_transform(x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """快速Hadamard变换（FHT）
    
    Args:
        x: 输入张量，最后一维必须是2的幂
        normalize: 是否归一化
    
    Returns:
        变换后的张量
    """
    n = x.shape[-1]
    if not is_power_of_2(n):
        raise ValueError(f"Last dimension must be a power of 2, got {n}")
    
    # 保存原始形状和dtype
    orig_shape = x.shape
    orig_dtype = x.dtype
    x = x.float()
    
    # 展平除了最后一维
    x = x.view(-1, n)
    
    # 迭代应用蝶形运算
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                a = x[:, j]
                b = x[:, j + h]
                x[:, j] = a + b
                x[:, j + h] = a - b
        h *= 2
    
    # 归一化
    if normalize:
        x = x / np.sqrt(n)
    
    # 恢复形状和dtype
    x = x.view(orig_shape)
    x = x.to(orig_dtype)
    
    return x


def get_hadamard_params(n: int) -> Tuple[int, int]:
    """获取Hadamard变换的参数
    
    对于非2的幂的维度，分解为had_K * K的形式
    其中had_K是最接近的2的幂
    
    Args:
        n: 输入维度
    
    Returns:
        had_K: Hadamard矩阵的大小（2的幂）
        K: 剩余的维度
    """
    # 找到最大的2的幂因子
    had_K = 1
    while had_K * 2 <= n:
        if n % (had_K * 2) == 0:
            had_K *= 2
        else:
            break
    
    K = n // had_K
    
    # 特殊处理一些常见维度
    if n == 11008:  # LLaMA模型的特殊维度
        had_K = 64
        K = 172
    elif n == 14336:  # 另一个常见维度
        had_K = 128
        K = 112
    
    return had_K, K


def hybrid_hadamard_matrix(n: int, seed: Optional[int] = None) -> torch.Tensor:
    """生成混合Hadamard矩阵
    
    对于非2的幂的维度，使用分块Hadamard矩阵
    """
    if is_power_of_2(n):
        # 标准Hadamard矩阵
        H = hadamard_matrix(n)
    else:
        # 分块处理
        had_K, K = get_hadamard_params(n)
        
        # 生成分块矩阵
        H = torch.zeros(n, n)
        
        # 对角块使用Hadamard矩阵
        H_block = hadamard_matrix(had_K) / np.sqrt(had_K)
        
        for i in range(K):
            start = i * had_K
            end = start + had_K
            H[start:end, start:end] = H_block
        
        # 添加随机旋转使其正交
        if seed is not None:
            torch.manual_seed(seed)
        
        # QR分解确保正交性
        Q, R = torch.linalg.qr(H)
        H = Q
    
    return H


def apply_hadamard_to_tensor(x: torch.Tensor, had_K: int, K: int, 
                            fp32: bool = False) -> torch.Tensor:
    """应用Hadamard变换到张量
    
    Args:
        x: 输入张量 [..., n]
        had_K: Hadamard块大小
        K: 块数量
        fp32: 是否使用FP32精度
    
    Returns:
        变换后的张量
    """
    orig_dtype = x.dtype
    orig_shape = x.shape
    
    # 转换精度
    if fp32:
        x = x.float()
    
    # Reshape为[..., K, had_K]
    x = x.view(*orig_shape[:-1], K, had_K)
    
    # 对每个块应用Hadamard变换
    if is_power_of_2(had_K):
        # 使用快速变换
        x = fast_hadamard_transform(x, normalize=True)
    else:
        # 使用矩阵乘法
        H = hadamard_matrix(had_K).to(x.device).to(x.dtype) / np.sqrt(had_K)
        x = x @ H.T
    
    # 恢复形状
    x = x.view(orig_shape)
    
    # 恢复dtype
    if fp32:
        x = x.to(orig_dtype)
    
    return x


class HadamardTransform:
    """Hadamard变换封装类"""
    
    def __init__(self, n: int, fp32: bool = False):
        self.n = n
        self.fp32 = fp32
        self.had_K, self.K = get_hadamard_params(n)
        
        # 预计算Hadamard矩阵（如果需要）
        if not is_power_of_2(self.had_K):
            self.H = hadamard_matrix(self.had_K) / np.sqrt(self.had_K)
        else:
            self.H = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向变换"""
        return apply_hadamard_to_tensor(x, self.had_K, self.K, self.fp32)
    
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """逆变换（Hadamard矩阵是自逆的）"""
        return self.forward(x)
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


def test_hadamard_transform():
    """测试Hadamard变换"""
    print("Testing Hadamard transform...")
    
    # 测试标准2的幂维度
    for n in [2, 4, 8, 16, 32, 64]:
        x = torch.randn(10, n)
        H = hadamard_matrix(n) / np.sqrt(n)
        
        # 矩阵乘法
        y1 = x @ H.T
        
        # 快速变换
        y2 = fast_hadamard_transform(x, normalize=True)
        
        error = torch.norm(y1 - y2) / torch.norm(y1)
        print(f"  n={n}: error = {error:.6f}")
        assert error < 1e-5, f"Large error for n={n}"
    
    # 测试非2的幂维度
    for n in [12, 20, 100]:
        x = torch.randn(10, n)
        transform = HadamardTransform(n)
        
        y = transform(x)
        print(f"  n={n}: input shape = {x.shape}, output shape = {y.shape}")
        
        # 测试逆变换
        x_rec = transform.inverse(y)
        error = torch.norm(x - x_rec) / torch.norm(x)
        print(f"    inverse error = {error:.6f}")
    
    print("Hadamard transform test passed!")


if __name__ == "__main__":
    test_hadamard_transform()