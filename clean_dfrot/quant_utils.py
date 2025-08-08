import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class Quantizer:
    """基础量化器"""
    
    def __init__(self, n_bits: int = 4, symmetric: bool = True, 
                 per_channel: bool = False, clip_ratio: float = 1.0):
        self.n_bits = n_bits
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.clip_ratio = clip_ratio
        self.qmax = 2 ** n_bits - 1
        self.qmin = 0 if not symmetric else -(2 ** (n_bits - 1))
    
    def find_params(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """计算量化参数
        
        Returns:
            scale: 缩放因子
            zero_point: 零点（仅非对称量化时返回）
        """
        if self.per_channel:
            # 按通道计算
            axis = list(range(1, len(x.shape)))
            x_min = torch.amin(x, dim=axis, keepdim=True)
            x_max = torch.amax(x, dim=axis, keepdim=True)
        else:
            # 全局计算
            x_min = x.min()
            x_max = x.max()
        
        # 应用裁剪
        if self.clip_ratio < 1.0:
            range_val = x_max - x_min
            x_min = x_min + range_val * (1 - self.clip_ratio) / 2
            x_max = x_max - range_val * (1 - self.clip_ratio) / 2
        
        if self.symmetric:
            # 对称量化
            abs_max = torch.maximum(x_max.abs(), x_min.abs())
            scale = abs_max / (2 ** (self.n_bits - 1))
            zero_point = None
        else:
            # 非对称量化
            scale = (x_max - x_min) / self.qmax
            zero_point = -torch.round(x_min / scale)
        
        # 避免scale为0
        scale = torch.clamp(scale, min=1e-8)
        
        return scale, zero_point
    
    def quantize(self, x: torch.Tensor, scale: torch.Tensor, 
                 zero_point: Optional[torch.Tensor] = None) -> torch.Tensor:
        """量化"""
        if self.symmetric:
            q = torch.round(x / scale)
            q = torch.clamp(q, self.qmin, self.qmax // 2)
        else:
            q = torch.round(x / scale + zero_point)
            q = torch.clamp(q, self.qmin, self.qmax)
        
        return q.to(torch.int8 if self.n_bits <= 8 else torch.int16)
    
    def dequantize(self, q: torch.Tensor, scale: torch.Tensor,
                   zero_point: Optional[torch.Tensor] = None) -> torch.Tensor:
        """反量化"""
        if self.symmetric:
            return q.to(scale.dtype) * scale
        else:
            return (q.to(scale.dtype) - zero_point) * scale
    
    def quant_dequant(self, x: torch.Tensor) -> torch.Tensor:
        """量化-反量化（模拟量化）"""
        scale, zero_point = self.find_params(x)
        q = self.quantize(x, scale, zero_point)
        x_dq = self.dequantize(q, scale, zero_point)
        return x_dq


class ActQuantizer(nn.Module):
    """激活值量化器"""
    
    def __init__(self, n_bits: int = 4, symmetric: bool = False, 
                 per_token: bool = True, clip_ratio: float = 1.0):
        super().__init__()
        self.n_bits = n_bits
        self.symmetric = symmetric
        self.per_token = per_token
        self.clip_ratio = clip_ratio
        self.quantizer = Quantizer(n_bits, symmetric, per_channel=False, clip_ratio=clip_ratio)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播，执行量化-反量化"""
        if self.n_bits >= 16:
            return x
        
        # 保存原始形状
        orig_shape = x.shape
        
        if self.per_token:
            # 按token量化（每行独立）
            x_flat = x.view(-1, x.shape[-1])
            x_quant = []
            
            for i in range(x_flat.shape[0]):
                row = x_flat[i:i+1]
                x_q = self.quantizer.quant_dequant(row)
                x_quant.append(x_q)
            
            x_quant = torch.cat(x_quant, dim=0)
            x_quant = x_quant.view(orig_shape)
        else:
            # 全局量化
            x_quant = self.quantizer.quant_dequant(x)
        
        return x_quant


class WeightQuantizer:
    """权重量化器"""
    
    def __init__(self, n_bits: int = 4, symmetric: bool = True, 
                 per_channel: bool = True, groupsize: int = -1):
        self.n_bits = n_bits
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.groupsize = groupsize
        self.quantizer = Quantizer(n_bits, symmetric, per_channel)
    
    def quantize_weight(self, w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """量化权重
        
        Returns:
            q_weight: 量化后的权重
            scale: 缩放因子
            zero_point: 零点（可选）
        """
        if self.groupsize > 0:
            # 分组量化
            assert w.shape[1] % self.groupsize == 0
            w_groups = w.reshape(-1, self.groupsize)
            
            scales = []
            zero_points = [] if not self.symmetric else None
            q_weights = []
            
            for g in range(w_groups.shape[0]):
                group = w_groups[g:g+1]
                scale, zp = self.quantizer.find_params(group)
                q_w = self.quantizer.quantize(group, scale, zp)
                
                scales.append(scale)
                if zero_points is not None:
                    zero_points.append(zp)
                q_weights.append(q_w)
            
            q_weight = torch.cat(q_weights, dim=0).reshape(w.shape)
            scale = torch.cat(scales, dim=0)
            zero_point = torch.cat(zero_points, dim=0) if zero_points else None
        else:
            # 正常量化
            scale, zero_point = self.quantizer.find_params(w)
            q_weight = self.quantizer.quantize(w, scale, zero_point)
        
        return q_weight, scale, zero_point


def identify_massive_activations(x: torch.Tensor, n_bits: int = 4, 
                                threshold: float = 8.5) -> torch.Tensor:
    """识别massive activation tokens
    
    Args:
        x: 输入激活值 [batch, seq_len, hidden]
        n_bits: 量化位数
        threshold: 阈值
    
    Returns:
        mask: bool tensor标记哪些是massive activations
    """
    quantizer = Quantizer(n_bits, symmetric=False)
    
    # 展平为[n_tokens, hidden]
    x_flat = x.view(-1, x.shape[-1])
    mask = torch.zeros(x_flat.shape[0], dtype=torch.bool, device=x.device)
    
    for i in range(x_flat.shape[0]):
        token = x_flat[i:i+1]
        
        # 计算原始量化误差
        x_q = quantizer.quant_dequant(token)
        error = torch.norm(token - x_q, p=2)
        
        # Massive activation的特点：量化误差反而小
        if error < threshold:
            mask[i] = True
    
    return mask.view(x.shape[:-1])


def apply_weight_quantization(model: nn.Module, n_bits: int = 4, 
                            symmetric: bool = True, groupsize: int = -1):
    """对模型权重应用量化"""
    quantizer = WeightQuantizer(n_bits, symmetric, per_channel=True, groupsize=groupsize)
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # 量化权重
            q_weight, scale, zero_point = quantizer.quantize_weight(module.weight.data)
            
            # 存储量化参数
            module.register_buffer('weight_scale', scale)
            if zero_point is not None:
                module.register_buffer('weight_zero_point', zero_point)
            
            # 替换权重为量化版本（实际使用时需要反量化）
            module.weight.data = quantizer.quantizer.dequantize(q_weight, scale, zero_point)
            
            print(f"Quantized {name}: {module.weight.shape} to {n_bits} bits")


class QuantizedLinear(nn.Module):
    """量化线性层"""
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 w_bits: int = 4, a_bits: int = 4):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.w_bits = w_bits
        self.a_bits = a_bits
        
        # 权重和偏置
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
        
        # 量化器
        self.weight_quantizer = WeightQuantizer(w_bits, symmetric=True, per_channel=True)
        self.act_quantizer = ActQuantizer(a_bits, symmetric=False, per_token=True)
        
        # 量化参数缓存
        self.register_buffer('weight_scale', None)
        self.register_buffer('weight_zero_point', None)
        self.register_buffer('q_weight', None)
    
    def quantize_weight(self):
        """量化权重并缓存"""
        q_w, scale, zp = self.weight_quantizer.quantize_weight(self.weight.data)
        self.q_weight = q_w
        self.weight_scale = scale
        self.weight_zero_point = zp
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 量化激活值
        x_q = self.act_quantizer(x)
        
        # 获取量化权重
        if self.q_weight is None:
            self.quantize_weight()
        
        # 反量化权重
        w_dq = self.weight_quantizer.quantizer.dequantize(
            self.q_weight, self.weight_scale, self.weight_zero_point
        )
        
        # 线性变换
        out = F.linear(x_q, w_dq, self.bias)
        
        return out