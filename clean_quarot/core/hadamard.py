"""
Core Hadamard transformation utilities for QuaRot.

This module implements the Hadamard transforms used to remove outliers
from activations and weights through orthogonal rotations.
"""

import torch
import numpy as np
from typing import Optional, Tuple


def is_pow2(n: int) -> bool:
    """Check if n is a power of 2."""
    return n > 0 and (n & (n - 1)) == 0


def get_hadamard_matrix(n: int, device='cpu') -> torch.Tensor:
    """
    Generate a Hadamard matrix of size n.
    
    For n = 2^k, uses recursive Walsh-Hadamard construction.
    For other n, uses Kronecker product decomposition.
    
    Args:
        n: Size of the Hadamard matrix
        device: Device to place the matrix on
        
    Returns:
        Hadamard matrix of shape (n, n)
    """
    if n == 1:
        return torch.tensor([[1.0]], device=device)
    
    if n == 2:
        return torch.tensor([[1.0, 1.0], 
                            [1.0, -1.0]], device=device) / np.sqrt(2)
    
    if is_pow2(n):
        # Recursive Walsh-Hadamard construction: H_n = H_2 ⊗ H_{n/2}
        h_small = get_hadamard_matrix(n // 2, device)
        h2 = torch.tensor([[1.0, 1.0], 
                          [1.0, -1.0]], device=device) / np.sqrt(2)
        return torch.kron(h2, h_small)
    
    # For non-power-of-2, factorize n = 2^k * m
    k = 0
    m = n
    while m % 2 == 0:
        k += 1
        m = m // 2
    
    if k > 0:
        # Use Kronecker product: H_n = H_{2^k} ⊗ H_m
        h_pow2 = get_hadamard_matrix(2**k, device)
        # For m, we need a known Hadamard matrix size
        # This is a simplified version - in practice would need a table
        if m == 1:
            h_m = torch.tensor([[1.0]], device=device)
        elif m == 3:
            # No Hadamard matrix exists for size 3
            raise ValueError(f"No Hadamard matrix exists for size {n}")
        else:
            # Placeholder - would need comprehensive Hadamard matrix table
            raise NotImplementedError(f"Hadamard matrix for size {m} not implemented")
        return torch.kron(h_pow2, h_m)
    
    raise ValueError(f"Cannot construct Hadamard matrix for size {n}")


def random_hadamard_matrix(n: int, device='cpu', dtype=torch.float32) -> torch.Tensor:
    """
    Generate a randomized Hadamard matrix.
    
    Creates H' = H @ diag(random_signs) where random_signs are ±1.
    This maintains orthogonality while adding randomization.
    
    Args:
        n: Size of the matrix
        device: Device to place the matrix on
        dtype: Data type of the matrix
        
    Returns:
        Randomized Hadamard matrix of shape (n, n)
    """
    H = get_hadamard_matrix(n, device).to(dtype)
    
    # Generate random signs
    signs = torch.randint(0, 2, (n,), device=device, dtype=dtype) * 2 - 1
    
    # Apply randomization: H' = H @ diag(signs)
    H_random = H * signs.unsqueeze(0)
    
    return H_random


def fast_hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """
    Apply fast Hadamard transform to input tensor.
    
    Uses O(n log n) algorithm for power-of-2 dimensions.
    
    Args:
        x: Input tensor with last dimension being power of 2
        scale: Scaling factor (default 1.0)
        
    Returns:
        Transformed tensor of same shape
    """
    n = x.shape[-1]
    if not is_pow2(n):
        raise ValueError(f"Fast Hadamard transform requires power-of-2 dimension, got {n}")
    
    # Flatten batch dimensions
    original_shape = x.shape
    x = x.reshape(-1, n)
    
    # Iterative butterfly operations
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                a = x[:, j]
                b = x[:, j + h]
                x[:, j] = a + b
                x[:, j + h] = a - b
        h *= 2
    
    # Apply scaling
    x = x * (scale / np.sqrt(n))
    
    # Restore original shape
    return x.reshape(original_shape)


def apply_hadamard_to_tensor(x: torch.Tensor, had_matrix: torch.Tensor, 
                            dim: int = -1) -> torch.Tensor:
    """
    Apply Hadamard matrix multiplication to a tensor along specified dimension.
    
    Args:
        x: Input tensor
        had_matrix: Hadamard matrix
        dim: Dimension to apply transformation (default -1)
        
    Returns:
        Transformed tensor
    """
    # Move dimension to last position if needed
    if dim != -1 and dim != len(x.shape) - 1:
        perm = list(range(len(x.shape)))
        perm[dim], perm[-1] = perm[-1], perm[dim]
        x = x.permute(perm)
        
    # Apply transformation
    x_transformed = torch.matmul(x, had_matrix.T)
    
    # Restore dimension order if needed
    if dim != -1 and dim != len(x.shape) - 1:
        x_transformed = x_transformed.permute(perm)
    
    return x_transformed


def kronecker_hadamard(n_heads: int, head_dim: int, device='cpu') -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate Kronecker-structured Hadamard matrices for attention heads.
    
    Used for attention value/output projections:
    H_full = (I ⊗ H_head)(H_nheads ⊗ I)
    
    Args:
        n_heads: Number of attention heads
        head_dim: Dimension of each head
        device: Device to place matrices on
        
    Returns:
        Tuple of (per_head_hadamard, cross_head_hadamard)
    """
    if not (is_pow2(n_heads) and is_pow2(head_dim)):
        raise ValueError("Both n_heads and head_dim must be powers of 2")
    
    # Per-head Hadamard: I ⊗ H_head
    H_head = get_hadamard_matrix(head_dim, device)
    I_heads = torch.eye(n_heads, device=device)
    per_head_had = torch.kron(I_heads, H_head)
    
    # Cross-head Hadamard: H_nheads ⊗ I
    H_heads = get_hadamard_matrix(n_heads, device)
    I_head = torch.eye(head_dim, device=device)
    cross_head_had = torch.kron(H_heads, I_head)
    
    return per_head_had, cross_head_had


class HadamardTransform:
    """
    Hadamard transform wrapper with caching for efficiency.
    """
    
    def __init__(self, size: int, randomized: bool = True, device='cpu', dtype=torch.float32):
        """
        Initialize Hadamard transform.
        
        Args:
            size: Dimension size
            randomized: Whether to use randomized Hadamard
            device: Device to place matrices on
            dtype: Data type
        """
        self.size = size
        self.randomized = randomized
        self.device = device
        self.dtype = dtype
        
        # Generate and cache the matrix
        if randomized:
            self.matrix = random_hadamard_matrix(size, device, dtype)
        else:
            self.matrix = get_hadamard_matrix(size, device).to(dtype)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply forward Hadamard transform."""
        if is_pow2(self.size) and not self.randomized:
            # Use fast transform for non-randomized power-of-2
            return fast_hadamard_transform(x)
        else:
            # Use matrix multiplication
            return apply_hadamard_to_tensor(x, self.matrix)
    
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply inverse Hadamard transform.
        
        For orthogonal Hadamard matrices, H^-1 = H^T * scale
        """
        if is_pow2(self.size) and not self.randomized:
            # Fast transform is self-inverse up to scaling
            return fast_hadamard_transform(x, scale=1.0)
        else:
            # Use transposed matrix
            return apply_hadamard_to_tensor(x, self.matrix.T)