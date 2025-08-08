# QuaRot 核心方法实现

这是 QuaRot (Quantization based on Rotations) 论文核心方法的清晰复现实现。QuaRot 通过正交旋转变换消除激活值中的异常值，实现端到端的4比特量化。

## 📚 项目结构

```
clean_quarot/
├── core/                      # 核心算法实现
│   ├── hadamard.py           # Hadamard 变换实现
│   ├── rotation.py           # 权重旋转和模型变换
│   └── quantization.py       # 量化操作
├── quarot_pipeline.py        # 完整流程实现
└── README.md                 # 项目文档
```

## 🎯 核心创新

QuaRot 的核心创新在于利用**计算不变性**原理，通过正交旋转消除异常值：

1. **计算不变性**: `RMSNorm(X @ Q) = RMSNorm(X) @ Q`
2. **异常值消除**: 通过 Hadamard 变换将异常值分散到所有维度
3. **端到端4比特**: 权重、激活、KV缓存全部4比特量化
4. **高效实现**: 每层仅需1.5个 Hadamard 变换

## 🚀 核心模块说明

### 1. Hadamard 变换 (`core/hadamard.py`)

实现了快速 Hadamard 变换和随机化 Hadamard 矩阵生成：

```python
from core.hadamard import HadamardTransform, random_hadamard_matrix

# 创建随机 Hadamard 矩阵
H = random_hadamard_matrix(n=4096, device='cuda')

# 快速 Hadamard 变换 (O(n log n))
transform = HadamardTransform(size=4096, randomized=True)
output = transform.forward(input_tensor)
```

**关键函数**:
- `get_hadamard_matrix()`: 生成标准 Hadamard 矩阵
- `random_hadamard_matrix()`: 生成随机化 Hadamard 矩阵
- `fast_hadamard_transform()`: O(n log n) 快速变换
- `kronecker_hadamard()`: 注意力头的 Kronecker 结构

### 2. 权重旋转 (`core/rotation.py`)

实现 Stage 1 的模型准备阶段：

```python
from core.rotation import WeightRotation, AttentionRotation, LayerNormFusion

# Stage 1a: 融合 LayerNorm
LayerNormFusion.fuse_ln_linear(layernorm, [linear1, linear2])

# Stage 1a: 全局旋转
rotation = WeightRotation(hidden_dim=4096)
rotation.rotate_attention_weights(q_proj, k_proj, v_proj, o_proj)

# Stage 1c-d: 注意力特殊处理
attn_rotation = AttentionRotation(n_heads=32, head_dim=128)
attn_rotation.rotate_value_output_projection(v_proj, o_proj)
```

**关键组件**:
- `LayerNormFusion`: 融合归一化层缩放参数
- `WeightRotation`: 应用全局旋转矩阵 Q
- `AttentionRotation`: 处理注意力的特殊旋转
- `QKRotationWrapper`: 在线 Q/K 旋转

### 3. 量化操作 (`core/quantization.py`)

实现 Stage 2 的量化阶段：

```python
from core.quantization import (
    QuantizationConfig, 
    WeightQuantizer, 
    ActivationQuantizer,
    GPTQ
)

# 配置量化参数
config = QuantizationConfig(
    w_bits=4,          # 权重4比特
    a_bits=4,          # 激活4比特
    k_bits=4,          # Key缓存4比特
    v_bits=4,          # Value缓存4比特
    a_clip_ratio=0.9,  # 激活裁剪比率
    kv_clip_ratio=0.95 # KV缓存裁剪比率
)

# 权重量化 (GPTQ)
gptq = GPTQ(linear_layer, config)
gptq.add_batch(calibration_data)
quantized_weight = gptq.quantize()

# 激活量化 (在线)
act_quantizer = ActivationQuantizer(config)
x_q, scale = act_quantizer(activations)
```

**量化策略**:
- **权重**: Per-channel 对称量化，GPTQ 优化
- **激活**: Per-token 对称量化，clip_ratio=0.9
- **KV缓存**: Group-wise 非对称量化，group_size=128

## 🔧 完整流程使用

```python
from quarot_pipeline import create_quarot_model

# 模型配置
model_config = {
    'hidden_dim': 4096,
    'n_heads': 32,
    'head_dim': 128,
    'n_layers': 32,
    'device': 'cuda',
    'dtype': torch.float16
}

# 应用 QuaRot 量化
quantized_model = create_quarot_model(
    model,                    # 原始模型
    model_config,            # 模型配置
    w_bits=4,                # 权重位数
    a_bits=4,                # 激活位数
    k_bits=4,                # Key缓存位数
    v_bits=4,                # Value缓存位数
    calibration_data=data    # 校准数据(可选)
)
```

## 📊 算法流程

### Stage 1: 模型准备

1. **LayerNorm 融合** (Stage 1a)
   - 将缩放参数 α 融入相邻权重矩阵
   - 保持纯归一化操作

2. **全局旋转** (Stage 1a)
   - 生成随机 Hadamard 矩阵 Q
   - 应用到所有权重: W' = Q^T @ W @ Q

3. **FFN 旋转** (Stage 1b)
   - 下投影添加 Hadamard: W_down' = H @ W_down @ Q
   - 在线 Hadamard 变换

4. **注意力旋转** (Stage 1c-1d)
   - V/O 投影: 头内 Hadamard
   - Q/K 旋转: Post-RoPE 在线旋转

### Stage 2: 量化

1. **权重量化** (Stage 2a)
   - GPTQ: 基于 Hessian 优化
   - RTN: 简单舍入(可选)

2. **激活量化** (Stage 2b)
   - Per-token 对称量化
   - 在线计算 scale

3. **KV缓存量化** (Stage 2c)
   - Group-wise 非对称量化
   - 支持长序列

## 🎨 关键技术细节

### 计算不变性原理

```python
# RMSNorm 的计算不变性
# RMSNorm(X) = X / ||X||
# RMSNorm(X @ Q) = (X @ Q) / ||X @ Q|| = (X / ||X||) @ Q = RMSNorm(X) @ Q
```

### Hadamard 矩阵构造

```python
# Walsh-Hadamard 递归构造
H_2 = [[1,  1],
       [1, -1]] / sqrt(2)
       
H_2n = H_2 ⊗ H_n  # Kronecker 乘积
```

### 量化公式

```python
# 对称量化
scale = max(|x|) / (2^(bits-1) - 1)
q = round(x / scale)
x_deq = q * scale

# 非对称量化
scale = (max - min) / (2^bits - 1)
zero_point = round(-min / scale)
q = round(x / scale) + zero_point
x_deq = (q - zero_point) * scale
```

## 📈 性能优势

- **精度保持**: LLaMA2-70B 仅 0.47 困惑度损失
- **推理加速**: 预填充阶段最高 3.33× 加速
- **内存节省**: 解码阶段 3.89× 内存节省
- **端到端4比特**: 无需混合精度

## 🔍 实现要点

1. **顺序关键**: 必须先融合 LayerNorm，再应用旋转
2. **精度控制**: 关键计算使用 float64，存储用原始精度
3. **内存优化**: 及时释放中间变量，分块处理大矩阵
4. **硬件优化**: 利用 TensorCore 的 INT4 GEMM 能力

## 📝 参考论文

```bibtex
@article{ashkboos2024quarot,
  title={QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs},
  author={Ashkboos, Saleh and others},
  journal={NeurIPS},
  year={2024}
}
```

## 🤝 贡献说明

本实现基于 QuaRot 论文和原始代码库的深入分析，提供了核心方法的清晰复现。主要目标是理解和展示 QuaRot 的关键创新点。

## ⚠️ 注意事项

- 本实现为教学目的，简化了部分细节
- 实际部署需要优化的 CUDA 内核
- Head 维度需要是 2 的幂次（快速 Hadamard 变换要求）
- GPTQ 需要校准数据集

## 🚧 后续工作

- [ ] 添加更多模型架构支持
- [ ] 实现优化的 CUDA 内核
- [ ] 添加混合精度策略
- [ ] 支持动态量化参数搜索