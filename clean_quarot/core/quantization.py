"""
Quantization operations for QuaRot.

This module implements Stage 2: quantization of weights, activations, and KV cache.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
import numpy as np


def symmetric_quantize(x: torch.Tensor, scale: torch.Tensor, n_bits: int = 4) -> torch.Tensor:
    """
    Symmetric quantization: maps to [-2^(n-1), 2^(n-1)-1].
    
    Args:
        x: Input tensor
        scale: Quantization scale
        n_bits: Number of bits
        
    Returns:
        Quantized tensor (integer values)
    """
    max_val = 2 ** (n_bits - 1) - 1
    min_val = -2 ** (n_bits - 1)
    
    # Round and clamp
    q = torch.clamp(torch.round(x / scale), min_val, max_val)
    return q


def asymmetric_quantize(x: torch.Tensor, scale: torch.Tensor, 
                        zero_point: torch.Tensor, n_bits: int = 4) -> torch.Tensor:
    """
    Asymmetric quantization: maps to [0, 2^n-1].
    
    Args:
        x: Input tensor
        scale: Quantization scale
        zero_point: Zero point offset
        n_bits: Number of bits
        
    Returns:
        Quantized tensor (integer values)
    """
    max_val = 2 ** n_bits - 1
    
    # Round and clamp
    q = torch.clamp(torch.round(x / scale + zero_point), 0, max_val)
    return q


def dequantize_symmetric(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize symmetric quantized values."""
    return q * scale


def dequantize_asymmetric(q: torch.Tensor, scale: torch.Tensor, 
                          zero_point: torch.Tensor) -> torch.Tensor:
    """Dequantize asymmetric quantized values."""
    return (q - zero_point) * scale


class QuantizationConfig:
    """Configuration for quantization parameters."""
    
    def __init__(self, 
                 w_bits: int = 4,
                 a_bits: int = 4,
                 k_bits: int = 4,
                 v_bits: int = 4,
                 w_clip_ratio: float = 1.0,
                 a_clip_ratio: float = 0.9,
                 kv_clip_ratio: float = 0.95,
                 w_groupsize: int = -1,
                 a_groupsize: int = -1,
                 kv_groupsize: int = 128):
        """
        Initialize quantization configuration.
        
        Args:
            w_bits: Weight quantization bits
            a_bits: Activation quantization bits
            k_bits: Key cache quantization bits
            v_bits: Value cache quantization bits
            w_clip_ratio: Weight clipping ratio
            a_clip_ratio: Activation clipping ratio (default 0.9 from paper)
            kv_clip_ratio: KV cache clipping ratio (default 0.95 from paper)
            w_groupsize: Weight quantization group size (-1 for per-channel)
            a_groupsize: Activation quantization group size (-1 for per-token)
            kv_groupsize: KV cache group size (default 128 from paper)
        """
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.k_bits = k_bits
        self.v_bits = v_bits
        self.w_clip_ratio = w_clip_ratio
        self.a_clip_ratio = a_clip_ratio
        self.kv_clip_ratio = kv_clip_ratio
        self.w_groupsize = w_groupsize
        self.a_groupsize = a_groupsize
        self.kv_groupsize = kv_groupsize


class WeightQuantizer:
    """
    Weight quantization using GPTQ or RTN.
    """
    
    def __init__(self, config: QuantizationConfig):
        """
        Initialize weight quantizer.
        
        Args:
            config: Quantization configuration
        """
        self.config = config
        self.n_bits = config.w_bits
        self.clip_ratio = config.w_clip_ratio
        self.groupsize = config.w_groupsize
    
    def find_scale_zero(self, w: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Find optimal scale and zero point for weight quantization.
        
        Args:
            w: Weight tensor [out_features, in_features]
            
        Returns:
            Tuple of (scale, zero_point) where zero_point is None for symmetric
        """
        if self.groupsize > 0:
            # Group-wise quantization
            w = w.reshape(-1, self.groupsize)
            
        # Find min/max with clipping
        w_max = w.amax(dim=-1, keepdim=True)
        w_min = w.amin(dim=-1, keepdim=True)
        
        # Apply clipping ratio
        w_range = w_max - w_min
        w_max = w_max - (1 - self.clip_ratio) * w_range / 2
        w_min = w_min + (1 - self.clip_ratio) * w_range / 2
        
        # Symmetric quantization (used in paper)
        w_abs_max = torch.maximum(w_max.abs(), w_min.abs())
        scale = w_abs_max / (2 ** (self.n_bits - 1) - 1)
        
        return scale, None
    
    def quantize(self, w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Quantize weight tensor.
        
        Args:
            w: Weight tensor
            
        Returns:
            Tuple of (quantized_weights, scale, zero_point)
        """
        scale, zero_point = self.find_scale_zero(w)
        
        if zero_point is None:
            # Symmetric quantization
            w_q = symmetric_quantize(w, scale, self.n_bits)
        else:
            # Asymmetric quantization
            w_q = asymmetric_quantize(w, scale, zero_point, self.n_bits)
        
        return w_q, scale, zero_point


class ActivationQuantizer(nn.Module):
    """
    Online activation quantization.
    """
    
    def __init__(self, config: QuantizationConfig):
        """
        Initialize activation quantizer.
        
        Args:
            config: Quantization configuration
        """
        super().__init__()
        self.config = config
        self.n_bits = config.a_bits
        self.clip_ratio = config.a_clip_ratio
        self.groupsize = config.a_groupsize
    
    def find_scale(self, x: torch.Tensor) -> torch.Tensor:
        """
        Find scale for activation quantization (per-token).
        
        Args:
            x: Activation tensor [batch, seq_len, hidden_dim]
            
        Returns:
            Scale tensor [batch, seq_len, 1]
        """
        # Reshape for per-token quantization
        batch, seq_len, hidden_dim = x.shape
        x_flat = x.reshape(batch * seq_len, hidden_dim)
        
        # Find max absolute value per token
        x_max = x_flat.abs().amax(dim=-1, keepdim=True)
        
        # Apply clipping ratio
        x_max = x_max * self.clip_ratio
        
        # Calculate scale
        scale = x_max / (2 ** (self.n_bits - 1) - 1)
        scale = scale.reshape(batch, seq_len, 1)
        
        return scale
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize activations online.
        
        Args:
            x: Input activation tensor
            
        Returns:
            Tuple of (quantized_activations, scale)
        """
        scale = self.find_scale(x)
        x_q = symmetric_quantize(x, scale, self.n_bits)
        return x_q, scale


class KVCacheQuantizer(nn.Module):
    """
    Quantization for key-value cache.
    """
    
    def __init__(self, config: QuantizationConfig):
        """
        Initialize KV cache quantizer.
        
        Args:
            config: Quantization configuration
        """
        super().__init__()
        self.config = config
        self.k_bits = config.k_bits
        self.v_bits = config.v_bits
        self.clip_ratio = config.kv_clip_ratio
        self.groupsize = config.kv_groupsize
    
    def quantize_cache(self, cache: torch.Tensor, cache_type: str = 'key') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Quantize KV cache with group-wise asymmetric quantization.
        
        Args:
            cache: Cache tensor [batch, n_heads, seq_len, head_dim]
            cache_type: 'key' or 'value'
            
        Returns:
            Tuple of (quantized_cache, scale, zero_point)
        """
        n_bits = self.k_bits if cache_type == 'key' else self.v_bits
        
        batch, n_heads, seq_len, head_dim = cache.shape
        
        # Group-wise quantization along head_dim
        if self.groupsize > 0 and head_dim > self.groupsize:
            n_groups = head_dim // self.groupsize
            cache_grouped = cache.reshape(batch, n_heads, seq_len, n_groups, self.groupsize)
            
            # Find min/max per group
            cache_max = cache_grouped.amax(dim=-1, keepdim=True)
            cache_min = cache_grouped.amin(dim=-1, keepdim=True)
        else:
            # Per-head quantization
            cache_max = cache.amax(dim=-1, keepdim=True)
            cache_min = cache.amin(dim=-1, keepdim=True)
        
        # Apply clipping
        cache_range = cache_max - cache_min
        cache_max = cache_max - (1 - self.clip_ratio) * cache_range / 2
        cache_min = cache_min + (1 - self.clip_ratio) * cache_range / 2
        
        # Asymmetric quantization parameters
        scale = (cache_max - cache_min) / (2 ** n_bits - 1)
        zero_point = torch.round(-cache_min / scale)
        
        # Quantize
        if self.groupsize > 0 and head_dim > self.groupsize:
            cache_q = asymmetric_quantize(cache_grouped, scale, zero_point, n_bits)
            cache_q = cache_q.reshape(batch, n_heads, seq_len, head_dim)
        else:
            cache_q = asymmetric_quantize(cache, scale, zero_point, n_bits)
        
        return cache_q, scale.squeeze(-1), zero_point.squeeze(-1)


class QuantizedLinear(nn.Module):
    """
    Quantized linear layer with INT4 computation.
    """
    
    def __init__(self, in_features: int, out_features: int, 
                 weight_quantizer: WeightQuantizer,
                 activation_quantizer: ActivationQuantizer,
                 bias: bool = True):
        """
        Initialize quantized linear layer.
        
        Args:
            in_features: Input dimension
            out_features: Output dimension
            weight_quantizer: Weight quantization module
            activation_quantizer: Activation quantization module
            bias: Whether to use bias
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Initialize with FP16 weights, will be quantized later
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.weight_quantizer = weight_quantizer
        self.activation_quantizer = activation_quantizer
        
        # Quantized weight storage
        self.register_buffer('weight_q', None)
        self.register_buffer('weight_scale', None)
        self.register_buffer('weight_zero', None)
        
    def quantize_weight(self):
        """Quantize and store the weight matrix."""
        self.weight_q, self.weight_scale, self.weight_zero = \
            self.weight_quantizer.quantize(self.weight.data)
        # Free the original weight
        self.weight = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with INT4 computation.
        
        Args:
            x: Input tensor [batch, seq_len, in_features]
            
        Returns:
            Output tensor [batch, seq_len, out_features]
        """
        # Quantize activations
        x_q, x_scale = self.activation_quantizer(x)
        
        # INT4 matrix multiplication
        # In practice, this would use optimized CUDA kernels
        if self.weight_q is None:
            self.quantize_weight()
        
        # Dequantize for computation (simplified version)
        # Real implementation would use INT4 GEMM kernels
        w_deq = dequantize_symmetric(self.weight_q, self.weight_scale)
        x_deq = dequantize_symmetric(x_q, x_scale)
        
        out = F.linear(x_deq, w_deq, self.bias)
        
        return out


class GPTQ:
    """
    GPTQ (Gradient-based Post-Training Quantization) implementation.
    
    Based on the paper "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"
    """
    
    def __init__(self, layer: nn.Linear, config: QuantizationConfig):
        """
        Initialize GPTQ for a layer.
        
        Args:
            layer: Linear layer to quantize
            config: Quantization configuration
        """
        self.layer = layer
        self.config = config
        self.n_bits = config.w_bits
        
        # Hessian matrix for optimization
        self.H = None
        self.nsamples = 0
        
    def add_batch(self, inp: torch.Tensor):
        """
        Add a batch of inputs to compute Hessian.
        
        Args:
            inp: Input activation tensor
        """
        if len(inp.shape) == 3:
            inp = inp.reshape(-1, inp.shape[-1])
        
        inp = inp.float()
        
        if self.H is None:
            self.H = torch.zeros((inp.shape[-1], inp.shape[-1]), device=inp.device)
        
        # Update Hessian incrementally
        self.H *= self.nsamples / (self.nsamples + inp.shape[0])
        self.nsamples += inp.shape[0]
        
        inp = inp.t()
        self.H += 2 / self.nsamples * inp.matmul(inp.t())
    
    def quantize(self, blocksize: int = 128, percdamp: float = 0.01):
        """
        Perform GPTQ quantization.
        
        Args:
            blocksize: Block size for quantization
            percdamp: Damping percentage
            
        Returns:
            Quantized weight tensor
        """
        W = self.layer.weight.data.clone()
        W = W.float()
        
        # Add damping to diagonal
        d = torch.diag(self.H)
        d += percdamp * torch.mean(d)
        H_inv = torch.inverse(self.H + torch.diag(d * percdamp))
        
        # Quantize in blocks
        for i in range(0, W.shape[1], blocksize):
            i_end = min(i + blocksize, W.shape[1])
            
            # Select block
            w_block = W[:, i:i_end]
            h_block = H_inv[i:i_end, i:i_end]
            
            # Quantize block
            scale = w_block.abs().max() / (2 ** (self.n_bits - 1) - 1)
            w_q = symmetric_quantize(w_block, scale, self.n_bits)
            
            # Update remaining weights
            if i_end < W.shape[1]:
                err = (w_block - dequantize_symmetric(w_q, scale))
                W[:, i_end:] -= err.matmul(H_inv[i:i_end, i_end:]) / torch.diag(h_block).unsqueeze(0)
            
            W[:, i:i_end] = dequantize_symmetric(w_q, scale)
        
        return W