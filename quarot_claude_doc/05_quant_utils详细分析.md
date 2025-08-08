# quant_utils.py 详细功能分析

## 文件概述

`quant_utils.py` 实现了QuaRot的量化核心功能，包括激活量化、权重量化以及相关的工具函数。该文件提供了对称/非对称量化、per-token/per-channel量化等多种量化策略。

## 核心类详解

### 1. ActQuantizer (第80-179行)

```python
class ActQuantizer(torch.nn.Module)
```

**功能**：激活值量化器，支持对称和非对称的per-token量化

**核心方法**：

#### configure (第113-119行)
```python
def configure(self, bits, groupsize=-1, sym=False, clip_ratio=1.0)
```
- **bits**：量化位数（通常为4或8）
- **groupsize**：分组大小（-1表示per-token）
- **sym**：是否使用对称量化
- **clip_ratio**：裁剪比率（控制异常值处理）

#### find_params (第143-178行)
```python
def find_params(self, x)
```

**功能**：计算量化参数（scale和zero_point）

**两种模式**：
1. **Per-token量化**（groupsize=-1）：
   - 每个token独立计算scale
   - 对称：`scale = max(|x|) / (2^(bits-1) - 1)`
   - 非对称：`scale = (max - min) / (2^bits - 1)`

2. **Group-wise量化**（groupsize>0）：
   - 将每个token分成多个组
   - 每组独立计算量化参数
   - 更精细的量化控制

#### forward (第98-104行)
```python
def forward(self, x)
```
- 执行量化-反量化操作
- 保持数据类型一致性
- 16位时直接返回（无量化）

### 2. ActQuantWrapper (第180-256行)

```python
class ActQuantWrapper(torch.nn.Module)
```

**功能**：激活量化的包装器，将量化功能集成到线性层

**关键属性**：
- `module`：被包装的原始线性层
- `quantizer`：输入激活量化器
- `out_quantizer`：输出激活量化器
- `online_full_had`：是否执行完整Hadamard变换
- `online_partial_had`：是否执行部分Hadamard变换

#### forward (第216-256行)

**执行流程**：

1. **在线Hadamard变换**（如果启用）：
   ```python
   if self.online_full_had:
       x = hadamard_utils.matmul_hadU_cuda(x, self.had_K, self.K)
   elif self.online_partial_had:
       # 头间Hadamard变换
       x = hadamard_transform(x.reshape(...))
   ```

2. **输入量化**：
   ```python
   if self.quantizer.bits < 16:
       self.quantizer.find_params(x)
       x = self.quantizer(x)
   ```

3. **线性层计算**：
   ```python
   x = self.module(x)
   ```

4. **输出量化**（如果配置）：
   ```python
   if self.out_quantizer.bits < 16:
       self.out_quantizer.find_params(x)
       x = self.out_quantizer(x)
   ```

**重要特性**：
- 支持FP16/FP32 Hadamard变换
- 动态计算量化参数
- 内存优化（`free()`方法）

### 3. WeightQuantizer (第260-348行)

```python
class WeightQuantizer(torch.nn.Module)
```

**功能**：权重量化器，来自GPTQ实现

**特点**：
- 支持per-channel和per-tensor量化
- MSE优化选项（网格搜索最佳裁剪）
- 对称/非对称量化

#### configure (第269-284行)
```python
def configure(self, bits, perchannel=False, sym=True, 
              mse=False, norm=2.4, grid=100, maxshrink=.8)
```

**参数说明**：
- `perchannel`：是否per-channel量化
- `mse`：是否使用MSE优化
- `norm`：误差范数（默认2.4）
- `grid`：网格搜索密度
- `maxshrink`：最大收缩比率

#### find_params (第286-348行)

**MSE优化流程**：
1. 初始化最佳误差为无穷大
2. 网格搜索不同的裁剪比率
3. 计算每个裁剪下的量化误差
4. 选择误差最小的参数

## 核心函数详解

### 量化基础函数

#### get_minq_maxq (第8-16行)
```python
def get_minq_maxq(bits, sym)
```
- 计算量化范围
- 对称：`[-2^(bits-1), 2^(bits-1)-1]`
- 非对称：`[0, 2^bits-1]`

#### sym_quant/sym_dequant (第30-38行)
```python
def sym_quant(x, scale, maxq)
def sym_dequant(q, scale)
```
- 对称量化：`q = round(x / scale)`
- 反量化：`x = q * scale`
- 裁剪到有效范围

#### asym_quant/asym_dequant (第18-28行)
```python
def asym_quant(x, scale, zero, maxq)
def asym_dequant(q, scale, zero)
```
- 非对称量化：`q = round(x / scale) + zero`
- 反量化：`x = scale * (q - zero)`
- 支持零点偏移

### INT4打包函数

#### pack_i4 (第45-52行)
```python
def pack_i4(q)
```
**功能**：将INT4张量打包成UINT8格式

**打包策略**：
- 每个UINT8存储两个INT4值
- 低4位存储第一个值
- 高4位存储第二个值
- 使用二进制补码表示负数

#### unpack_i4 (第56-78行)
```python
def unpack_i4(x: torch.Tensor)
```
**功能**：解包UINT8格式的INT4数据

**解包流程**：
1. 提取低4位：`x0 = x & 0x0f`
2. 提取高4位：`x1 = (x & 0xf0) >> 4`
3. 处理负数（二进制补码）
4. 交错重组为原始形状

## 量化策略分析

### 1. Per-Token vs Per-Channel

**Per-Token量化**（激活）：
- 每个token独立计算scale
- 适合处理动态范围变化大的激活
- 计算开销较大但精度更高

**Per-Channel量化**（权重）：
- 每个输出通道一个scale
- 适合静态权重量化
- 存储开销小

### 2. 对称 vs 非对称

**对称量化**：
- 零点固定为0
- 范围：`[-127, 127]`（INT8）
- 实现简单，计算快

**非对称量化**：
- 可调零点
- 范围：`[0, 255]`（INT8）
- 更灵活，精度略高

### 3. Group-wise量化

```python
# 分组策略
reshaped_x = x.reshape(-1, seq_len, hidden_size // groupsize, groupsize)
```

- 在token维度内再分组
- 每组独立量化参数
- 平衡精度和存储

## 性能优化技巧

### 1. 内存管理
```python
def free(self):
    self.zero = None
    self.scale = None
```
- 及时释放量化参数
- 避免内存累积

### 2. 动态精度
```python
if self.fp32_had:
    x = x.float()
    # Hadamard transform
    x = x.to(x_dtype)
```
- 关键计算使用FP32
- 其他保持FP16

### 3. 裁剪优化
```python
xmax = torch.amax(x, dim=-1) * self.clip_ratio
```
- clip_ratio控制异常值
- 典型值：0.9-0.95

## 使用示例

### 激活量化配置
```python
# 创建量化器
quantizer = ActQuantizer()

# 配置4位对称量化
quantizer.configure(
    bits=4,
    groupsize=-1,  # per-token
    sym=True,
    clip_ratio=0.9
)

# 计算量化参数
quantizer.find_params(activation)

# 执行量化
quantized = quantizer(activation)
```

### 包装线性层
```python
# 包装原始层
wrapped = ActQuantWrapper(linear_layer)

# 配置输入量化
wrapped.quantizer.configure(bits=4, sym=True)

# 配置Hadamard
wrapped.online_full_had = True
wrapped.had_K = hadamard_matrix
```

### 权重量化
```python
# 创建权重量化器
w_quantizer = WeightQuantizer(weight.shape[0])

# 配置4位per-channel量化
w_quantizer.configure(
    bits=4,
    perchannel=True,
    sym=False,
    mse=True  # MSE优化
)

# 计算量化参数
w_quantizer.find_params(weight)
```

## 关键参数建议

| 参数 | 激活 | 权重 | KV缓存 |
|------|------|------|--------|
| bits | 4 | 4 | 4 |
| sym | True | False | False |
| groupsize | -1 | - | 128 |
| clip_ratio | 0.9 | - | 0.95 |
| perchannel | - | True | - |

## 注意事项

1. **激活量化必须在线计算**：因为激活值是动态的
2. **权重量化可以离线**：权重是静态的
3. **Hadamard变换顺序重要**：必须在量化前执行
4. **内存及时释放**：使用`free()`方法
5. **精度-性能权衡**：groupsize越小精度越高但开销越大