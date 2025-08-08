"""
Weight rotation and model transformation for QuaRot.

This module implements Stage 1 of QuaRot: modifying model weights
using orthogonal rotations to eliminate outliers.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Tuple
from .hadamard import HadamardTransform, random_hadamard_matrix, kronecker_hadamard


class LayerNormFusion:
    """
    Fuses LayerNorm/RMSNorm scaling parameters into adjacent linear layers.
    This enables computational invariance for rotation matrices.
    """
    
    @staticmethod
    def fuse_ln_linear(layernorm: nn.Module, linear_layers: List[nn.Linear], 
                       scale_only: bool = True):
        """
        Fuse LayerNorm scaling into subsequent linear layers.
        
        Args:
            layernorm: LayerNorm or RMSNorm module
            linear_layers: List of linear layers to fuse into
            scale_only: If True, only fuse scaling (for RMSNorm)
        """
        # Extract scaling parameters
        if hasattr(layernorm, 'weight'):
            scale = layernorm.weight.data
        else:
            return  # No scaling to fuse
        
        # Fuse into each linear layer: W' = diag(scale) @ W
        for linear in linear_layers:
            linear.weight.data = linear.weight.data * scale.unsqueeze(0)
        
        # Reset layernorm to pure normalization (no scaling)
        if scale_only:
            # For RMSNorm, just set weight to 1
            if hasattr(layernorm, 'weight'):
                layernorm.weight.data = torch.ones_like(layernorm.weight.data)
        else:
            # For LayerNorm, also handle bias
            if hasattr(layernorm, 'weight'):
                layernorm.weight.data = torch.ones_like(layernorm.weight.data)
            if hasattr(layernorm, 'bias'):
                layernorm.bias.data = torch.zeros_like(layernorm.bias.data)


class WeightRotation:
    """
    Applies rotation transformations to model weights.
    Implements computational invariance: RMSNorm(X @ Q) = RMSNorm(X) @ Q
    """
    
    def __init__(self, hidden_dim: int, device='cpu', dtype=torch.float32):
        """
        Initialize weight rotation.
        
        Args:
            hidden_dim: Model hidden dimension
            device: Device for computation
            dtype: Data type
        """
        self.hidden_dim = hidden_dim
        self.device = device
        self.dtype = dtype
        
        # Generate global rotation matrix Q
        self.Q = random_hadamard_matrix(hidden_dim, device, dtype)
        self.Q_T = self.Q.T
    
    def rotate_linear_weight(self, linear: nn.Linear, 
                            pre_rotate: bool = True, 
                            post_rotate: bool = False):
        """
        Rotate a linear layer's weights.
        
        Args:
            linear: Linear layer to rotate
            pre_rotate: Apply Q^T from left (for input weights)
            post_rotate: Apply Q from right (for output weights)
        """
        W = linear.weight.data.to(self.dtype)
        
        if pre_rotate and post_rotate:
            # W' = Q^T @ W @ Q
            W = torch.matmul(self.Q_T, torch.matmul(W.T, self.Q).T)
        elif pre_rotate:
            # W' = Q^T @ W (for layers receiving rotated input)
            W = torch.matmul(W, self.Q_T.T)
        elif post_rotate:
            # W' = W @ Q (for layers producing rotated output)
            W = torch.matmul(W.T, self.Q).T
        
        linear.weight.data = W.to(linear.weight.dtype)
    
    def rotate_attention_weights(self, q_proj: nn.Linear, k_proj: nn.Linear, 
                                v_proj: nn.Linear, o_proj: nn.Linear):
        """
        Rotate attention projection weights.
        
        Stage 1a: Apply global rotation Q to K, Q, V input projections
        and output projection.
        """
        # Input projections receive rotated hidden states
        # W_q' = Q^T @ W_q, W_k' = Q^T @ W_k, W_v' = Q^T @ W_v
        self.rotate_linear_weight(q_proj, pre_rotate=True)
        self.rotate_linear_weight(k_proj, pre_rotate=True)
        self.rotate_linear_weight(v_proj, pre_rotate=True)
        
        # Output projection produces rotated hidden states
        # W_o' = W_o @ Q
        self.rotate_linear_weight(o_proj, post_rotate=True)
    
    def rotate_ffn_weights(self, up_proj: nn.Linear, gate_proj: Optional[nn.Linear],
                          down_proj: nn.Linear, head_dim: Optional[int] = None):
        """
        Rotate FFN weights including Hadamard for down projection.
        
        Stage 1a: Apply global rotation Q
        Stage 1b: Apply Hadamard H to down projection
        """
        # Input projections receive rotated hidden states
        # W_up' = Q^T @ W_up
        self.rotate_linear_weight(up_proj, pre_rotate=True)
        
        if gate_proj is not None:
            # W_gate' = Q^T @ W_gate
            self.rotate_linear_weight(gate_proj, pre_rotate=True)
        
        # Down projection: W_down' = H @ W_down @ Q
        # First apply global rotation
        self.rotate_linear_weight(down_proj, post_rotate=True)
        
        # Then apply Hadamard from left
        if head_dim is not None:
            H = random_hadamard_matrix(head_dim, self.device, self.dtype)
            W = down_proj.weight.data.to(self.dtype)
            W = torch.matmul(H, W)
            down_proj.weight.data = W.to(down_proj.weight.dtype)


class AttentionRotation:
    """
    Implements Stage 1c-1d: Attention-specific rotations for KV cache quantization.
    """
    
    def __init__(self, n_heads: int, head_dim: int, device='cpu', dtype=torch.float32):
        """
        Initialize attention rotation.
        
        Args:
            n_heads: Number of attention heads
            head_dim: Dimension per head
            device: Device for computation
            dtype: Data type
        """
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        
        # Generate per-head and cross-head Hadamard matrices
        self.per_head_had, self.cross_head_had = kronecker_hadamard(
            n_heads, head_dim, device
        )
    
    def rotate_value_output_projection(self, v_proj: nn.Linear, o_proj: nn.Linear):
        """
        Stage 1c: Apply Hadamard to value and output projections.
        
        This allows V and O matrices to be implicitly multiplied:
        W_v' = W_v @ (I ⊗ H_head)
        W_o' = (I ⊗ H_head) @ W_o
        """
        # Apply per-head Hadamard to V projection (from right)
        W_v = v_proj.weight.data.to(self.dtype)
        W_v = W_v.reshape(self.n_heads, self.head_dim, -1)
        
        H_head = random_hadamard_matrix(self.head_dim, self.device, self.dtype)
        for h in range(self.n_heads):
            W_v[h] = torch.matmul(H_head, W_v[h])
        
        v_proj.weight.data = W_v.reshape(-1, W_v.shape[-1]).to(v_proj.weight.dtype)
        
        # Apply per-head Hadamard to O projection (from left)
        W_o = o_proj.weight.data.to(self.dtype)
        W_o = W_o.T.reshape(-1, self.n_heads, self.head_dim)
        
        for h in range(self.n_heads):
            W_o[:, h, :] = torch.matmul(W_o[:, h, :], H_head.T)
        
        o_proj.weight.data = W_o.reshape(-1, self.n_heads * self.head_dim).T.to(o_proj.weight.dtype)
    
    def apply_cross_head_rotation(self, o_proj: nn.Linear):
        """
        Apply cross-head Hadamard rotation to output projection.
        
        Completes the full Hadamard: H_full = (I ⊗ H_head)(H_nheads ⊗ I)
        """
        W_o = o_proj.weight.data.to(self.dtype)
        
        # Reshape to separate heads
        hidden_dim = W_o.shape[0]
        W_o = W_o.reshape(hidden_dim, self.n_heads, self.head_dim)
        
        # Apply H_nheads across heads
        H_heads = random_hadamard_matrix(self.n_heads, self.device, self.dtype)
        W_o = torch.einsum('dhc,hH->dHc', W_o, H_heads)
        
        # Reshape back
        o_proj.weight.data = W_o.reshape(hidden_dim, -1).to(o_proj.weight.dtype)


class OnlineRotation(nn.Module):
    """
    Online rotation modules for activations during forward pass.
    """
    
    def __init__(self, size: int, rotation_type: str = 'hadamard'):
        """
        Initialize online rotation.
        
        Args:
            size: Dimension size
            rotation_type: Type of rotation ('hadamard', 'random_hadamard')
        """
        super().__init__()
        self.size = size
        self.rotation_type = rotation_type
        
        if rotation_type == 'hadamard':
            self.transform = HadamardTransform(size, randomized=False)
        elif rotation_type == 'random_hadamard':
            self.transform = HadamardTransform(size, randomized=True)
        else:
            raise ValueError(f"Unknown rotation type: {rotation_type}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply rotation to input tensor."""
        return self.transform.forward(x)


class QKRotationWrapper(nn.Module):
    """
    Stage 1d: Wrapper for rotating queries and keys after RoPE.
    """
    
    def __init__(self, n_heads: int, head_dim: int):
        """
        Initialize QK rotation wrapper.
        
        Args:
            n_heads: Number of attention heads
            head_dim: Dimension per head
        """
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        
        # Per-head Hadamard for Q and K
        self.had_transform = HadamardTransform(
            head_dim, randomized=True
        )
    
    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply per-head Hadamard rotation to queries and keys.
        
        Args:
            q: Query tensor [batch, seq_len, n_heads, head_dim]
            k: Key tensor [batch, seq_len, n_heads, head_dim]
            
        Returns:
            Rotated (q, k) tensors
        """
        # Apply Hadamard per head
        batch, seq_len = q.shape[:2]
        
        # Reshape for per-head processing
        q = q.reshape(batch * seq_len * self.n_heads, self.head_dim)
        k = k.reshape(batch * seq_len * self.n_heads, self.head_dim)
        
        # Apply Hadamard
        q_rot = self.had_transform.forward(q)
        k_rot = self.had_transform.forward(k)
        
        # Reshape back
        q_rot = q_rot.reshape(batch, seq_len, self.n_heads, self.head_dim)
        k_rot = k_rot.reshape(batch, seq_len, self.n_heads, self.head_dim)
        
        return q_rot, k_rot


class ModelRotator:
    """
    High-level interface for rotating an entire model.
    """
    
    def __init__(self, model: nn.Module, config: Dict):
        """
        Initialize model rotator.
        
        Args:
            model: Model to rotate
            config: Configuration dict with keys:
                - hidden_dim: Model hidden dimension
                - n_heads: Number of attention heads
                - head_dim: Dimension per head
                - device: Device for computation
                - dtype: Data type
        """
        self.model = model
        self.config = config
        
        # Initialize rotation components
        self.weight_rotation = WeightRotation(
            config['hidden_dim'],
            config.get('device', 'cpu'),
            config.get('dtype', torch.float32)
        )
        
        self.attention_rotation = AttentionRotation(
            config['n_heads'],
            config['head_dim'],
            config.get('device', 'cpu'),
            config.get('dtype', torch.float32)
        )
    
    def fuse_layer_norms(self):
        """
        Stage 1a: Fuse LayerNorm/RMSNorm scaling into linear layers.
        """
        # This would iterate through model layers and fuse norms
        # Implementation depends on specific model architecture
        pass
    
    def rotate_weights(self):
        """
        Apply all weight rotations to the model.
        """
        # This would iterate through model layers and apply rotations
        # Implementation depends on specific model architecture
        pass
    
    def add_online_rotations(self):
        """
        Add online rotation modules for activations.
        """
        # This would insert rotation modules at appropriate positions
        # Implementation depends on specific model architecture
        pass