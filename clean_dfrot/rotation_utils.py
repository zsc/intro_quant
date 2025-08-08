import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple


def random_orthogonal_matrix(n: int, seed: Optional[int] = None) -> torch.Tensor:
    """生成随机正交矩阵"""
    if seed is not None:
        torch.manual_seed(seed)
    
    A = torch.randn(n, n)
    Q, R = torch.linalg.qr(A)
    return Q


def random_hadamard_matrix(n: int, seed: Optional[int] = None) -> torch.Tensor:
    """生成随机Hadamard矩阵
    
    对于2的幂次，使用标准Hadamard矩阵；
    否则使用随机正交矩阵近似
    """
    if seed is not None:
        torch.manual_seed(seed)
    
    def is_power_of_2(x):
        return x > 0 and (x & (x - 1)) == 0
    
    if is_power_of_2(n):
        # 标准Hadamard矩阵
        H = torch.tensor([[1.0]], dtype=torch.float32)
        while H.shape[0] < n:
            H = torch.cat([
                torch.cat([H, H], dim=1),
                torch.cat([H, -H], dim=1)
            ], dim=0)
        
        # 随机置换行和列
        perm_rows = torch.randperm(n)
        perm_cols = torch.randperm(n)
        H = H[perm_rows][:, perm_cols]
        
        # 随机符号
        signs = torch.sign(torch.randn(n))
        H = H * signs.unsqueeze(0)
        
        return H / np.sqrt(n)
    else:
        # 对于非2的幂，使用随机正交矩阵
        return random_orthogonal_matrix(n, seed)


def get_orthogonal_matrix(n: int, mode: str = "random", seed: Optional[int] = None) -> torch.Tensor:
    """获取正交矩阵
    
    Args:
        n: 矩阵维度
        mode: 模式，可选 "random", "hadamard"
        seed: 随机种子
    """
    if mode == "random":
        return random_orthogonal_matrix(n, seed)
    elif mode == "hadamard":
        return random_hadamard_matrix(n, seed)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def fuse_layernorm_into_linear(layernorm: nn.LayerNorm, linear: nn.Linear) -> None:
    """将LayerNorm融合到线性层中
    
    W_new = W * layernorm.weight
    b_new = b * layernorm.weight + layernorm.bias
    """
    with torch.no_grad():
        # 融合权重
        linear.weight.data = linear.weight.data * layernorm.weight.data.unsqueeze(0)
        
        # 融合偏置
        if linear.bias is not None and layernorm.bias is not None:
            linear.bias.data = linear.bias.data * layernorm.weight.data + layernorm.bias.data
        elif layernorm.bias is not None:
            linear.bias = nn.Parameter(layernorm.bias.data.clone())
        
        # 重置LayerNorm为恒等变换
        layernorm.weight.data.fill_(1.0)
        if layernorm.bias is not None:
            layernorm.bias.data.fill_(0.0)


def rotate_linear_layer(linear: nn.Linear, Q_in: Optional[torch.Tensor] = None, 
                        Q_out: Optional[torch.Tensor] = None) -> None:
    """旋转线性层的权重
    
    如果提供Q_in: W_new = W @ Q_in
    如果提供Q_out: W_new = Q_out^T @ W
    """
    with torch.no_grad():
        W = linear.weight.data
        
        if Q_out is not None:
            W = Q_out.T @ W
        
        if Q_in is not None:
            W = W @ Q_in
        
        linear.weight.data = W


def rotate_embedding(embedding: nn.Embedding, Q: torch.Tensor) -> None:
    """旋转嵌入层
    
    E_new = E @ Q
    """
    with torch.no_grad():
        embedding.weight.data = embedding.weight.data @ Q


def rotate_attention_block(q_proj: nn.Linear, k_proj: nn.Linear, 
                          v_proj: nn.Linear, o_proj: nn.Linear,
                          Q: torch.Tensor) -> None:
    """旋转注意力块
    
    输入旋转: W_q/k/v = W @ Q
    输出旋转: W_o = Q^T @ W
    """
    rotate_linear_layer(q_proj, Q_in=Q)
    rotate_linear_layer(k_proj, Q_in=Q)
    rotate_linear_layer(v_proj, Q_in=Q)
    rotate_linear_layer(o_proj, Q_out=Q)


def rotate_mlp_block(up_proj: nn.Linear, gate_proj: nn.Linear, 
                     down_proj: nn.Linear, Q: torch.Tensor,
                     hadamard: Optional[torch.Tensor] = None) -> None:
    """旋转MLP块
    
    输入旋转: W_up/gate = W @ Q
    输出旋转: W_down = Q^T @ W
    如果提供hadamard: W_down = Q^T @ W @ hadamard
    """
    rotate_linear_layer(up_proj, Q_in=Q)
    rotate_linear_layer(gate_proj, Q_in=Q)
    
    if hadamard is not None:
        # 先应用输出旋转，再应用Hadamard
        with torch.no_grad():
            W = down_proj.weight.data
            W = Q.T @ W @ hadamard
            down_proj.weight.data = W
    else:
        rotate_linear_layer(down_proj, Q_out=Q)


class RotationConfig:
    """旋转配置"""
    def __init__(self, mode: str = "hadamard", seed: int = 42):
        self.mode = mode
        self.seed = seed
        self.rotation_matrices = {}
    
    def get_rotation_matrix(self, n: int, layer_idx: Optional[int] = None) -> torch.Tensor:
        """获取或生成旋转矩阵"""
        key = (n, layer_idx) if layer_idx is not None else n
        
        if key not in self.rotation_matrices:
            self.rotation_matrices[key] = get_orthogonal_matrix(n, self.mode, self.seed)
        
        return self.rotation_matrices[key]