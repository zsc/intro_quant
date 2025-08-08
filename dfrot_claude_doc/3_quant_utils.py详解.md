# quant_utils.py 详细解析

## 文件概述
`quant_utils.py` 是DFRot项目的量化核心模块，实现了激活值和权重的量化功能，包括对称/非对称量化、打包/解包、以及处理massive activation的特殊机制。

## 核心函数详解

### 1. 基础量化函数

#### 1.1 get_minq_maxq()
```python
def get_minq_maxq(bits, sym)
```

**功能**：根据位数和对称性获取量化范围。

**返回值**：
- 对称量化：`[-2^(bits-1), 2^(bits-1)-1]`
- 非对称量化：`[0, 2^bits-1]`

#### 1.2 对称量化函数组

```python
def sym_quant(x, scale, maxq)
def sym_dequant(q, scale)
def sym_quant_dequant(x, scale, maxq)
```

**数学公式**：
- 量化：`q = clamp(round(x / scale), -maxq-1, maxq)`
- 反量化：`x = scale * q`

#### 1.3 非对称量化函数组

```python
def asym_quant(x, scale, zero, maxq)
def asym_dequant(q, scale, zero)
def asym_quant_dequant(x, scale, zero, maxq)
```

**数学公式**：
- 量化：`q = clamp(round(x / scale) + zero, 0, maxq)`
- 反量化：`x = scale * (q - zero)`

### 2. 打包与解包函数

#### 2.1 pack_i4()
```python
def pack_i4(q)
```

**功能**：将int4张量打包为uint8格式，每个uint8存储两个int4值。

**实现**：
```python
# 转换为无符号表示
q_i8 = two_compl(q.to(dtype=torch.int8), 4).to(torch.uint8)
# 打包：低4位和高4位
q_i4 = q_i8[:, 0::2] | (q_i8[:, 1::2] << 4)
```

#### 2.2 unpack_i4()
```python
def unpack_i4(x: torch.Tensor)
```

**功能**：将打包的uint8解包为int32张量。

**处理步骤**：
1. 提取低4位：`x & 0x0f`
2. 提取高4位：`(x & 0xf0) >> 4`
3. 处理符号扩展
4. 交错组合结果

## 核心类详解

### 3. ActQuantizer类

```python
class ActQuantizer(torch.nn.Module)
```

**功能**：激活值量化器，支持per-token量化和massive activation处理。

#### 3.1 主要属性
- `bits`: 量化位数
- `groupsize`: 分组大小（-1表示per-token）
- `sym`: 是否对称量化
- `clip_ratio`: 裁剪比例
- `separate_massive_activation`: 是否分离处理大激活值
- `Q`: 旋转矩阵（用于massive activation处理）

#### 3.2 configure()方法
```python
def configure(self, bits, groupsize=-1, sym=True, clip_ratio=1.0, mse=False)
```

**功能**：配置量化参数。

**MSE模式**：如果`mse=True`，使用网格搜索找到最小MSE的clip_ratio。

#### 3.3 find_params()方法
```python
def find_params(self, x, weight=False)
```

**功能**：计算量化参数（scale和zero_point）。

**关键步骤**：
1. 重塑输入以适应分组
2. 计算每组的最大/最小值
3. 应用裁剪
4. 计算scale和zero_point

**Per-token量化示例**：
```python
if self.groupsize == -1:  # per-token
    x = x.reshape(-1, x.shape[-1])
    # 计算每个token的最大最小值
    xmax = x.amax(dim=-1, keepdim=True)
    xmin = x.amin(dim=-1, keepdim=True)
```

#### 3.4 separate()方法 - Massive Activation处理
```python
def separate(self, x, quant_x)
```

**功能**：特殊处理massive activation，避免量化失真。

**算法流程**：
1. 使用旋转矩阵Q恢复原始激活值
2. 计算原始空间的量化误差
3. 识别massive activation（误差>阈值）
4. 对massive activation不进行量化

**核心逻辑**：
```python
# 恢复原始激活
origin_x = x @ self.Q.T.to(dtype=x.dtype)
# 计算量化误差
origin_quant_error = torch.norm(origin_quant_x - origin_x, dim=-1)
# 选择性量化
quant_x[origin_quant_error < 9.5] = x[origin_quant_error < 9.5]
```

#### 3.5 forward()方法
```python
def forward(self, x)
```

**功能**：执行量化-反量化操作。

**流程**：
1. 如果16位，直接返回
2. 执行量化-反量化
3. 可选处理massive activation

### 4. ActQuantWrapper类

```python
class ActQuantWrapper(torch.nn.Module)
```

**功能**：包装线性层，添加输入/输出量化功能。

#### 4.1 主要组件
- `module`: 被包装的原始模块
- `inp_quant`: 输入量化器
- `out_quant`: 输出量化器
- `online_full_had`: 是否执行在线Hadamard变换
- `online_partial_had`: 是否执行部分Hadamard变换

#### 4.2 forward()方法
```python
def forward(self, x)
```

**执行流程**：
1. 量化输入
2. 执行原始模块计算
3. 可选Hadamard变换
4. 量化输出

**Hadamard变换处理**：
```python
if self.online_full_had:
    if self.fp32_had:
        out = matmul_hadU_cuda(out.float(), self.had_K, self.K).to(dtype)
    else:
        out = matmul_hadU_cuda(out, self.had_K, self.K)
```

### 5. WeightQuantizer类

```python
class WeightQuantizer(torch.nn.Module)
```

**功能**：权重量化器，支持分组量化。

#### 5.1 configure()方法
```python
def configure(self, bits, perchannel=False, sym=True, clip_ratio=1.0, mse=False, groupsize=-1)
```

**参数说明**：
- `perchannel`: 是否按通道量化
- `groupsize`: 分组大小（-1表示不分组）
- `mse`: 是否使用MSE优化

#### 5.2 find_params()方法
```python
def find_params(self, x)
```

**分组量化逻辑**：
```python
if self.groupsize > 0:
    # 重塑为分组
    x = x.reshape(-1, self.groupsize)
    # 每组计算参数
```

#### 5.3 quantize()方法
```python
def quantize(self, x)
```

**功能**：量化权重并返回量化值、scale和zero_point。

**返回格式**：
- 对称量化：返回(q, scale, None)
- 非对称量化：返回(q, scale, zero_point)

## 关键工具函数

### 6. add_actquant()
```python
def add_actquant(module, name='', layers=None)
```

**功能**：递归地为模型的线性层添加量化包装器。

**处理逻辑**：
```python
for attr in dir(module):
    tmp = getattr(module, attr)
    if type(tmp) == nn.Linear:
        # 替换为ActQuantWrapper
        setattr(module, attr, ActQuantWrapper(tmp))
```

### 7. find_qlayers()
```python
def find_qlayers(module, layers=None, name='')
```

**功能**：查找模型中所有需要量化的层。

**返回**：层名到层对象的字典。

## 量化策略与优化

### 1. Per-token vs Per-channel
- **Per-token**：每个token独立计算量化参数（适用于激活值）
- **Per-channel**：每个通道独立计算（适用于权重）

### 2. 分组量化
- 将大矩阵分成小组
- 每组独立计算量化参数
- 平衡精度和存储

### 3. Massive Activation处理
- 识别异常大的激活值
- 选择性跳过量化
- 保持模型性能

### 4. 裁剪策略
```python
if self.clip_ratio < 1.0:
    xmax = xmax * self.clip_ratio
    xmin = xmin * self.clip_ratio
```
- 减少异常值影响
- 提高量化鲁棒性

## 使用示例

```python
# 创建激活量化器
act_quantizer = ActQuantizer()
act_quantizer.configure(bits=4, groupsize=-1, sym=False, clip_ratio=0.9)

# 计算量化参数
act_quantizer.find_params(activations)

# 执行量化
quantized = act_quantizer(activations)

# 创建权重量化器
weight_quantizer = WeightQuantizer()
weight_quantizer.configure(bits=4, perchannel=True, groupsize=128)

# 量化权重
q, scale, zero = weight_quantizer.quantize(weights)
```

## 性能优化

1. **向量化操作**：使用PyTorch的批量操作
2. **内存效率**：原地操作和及时释放
3. **精度控制**：支持FP32 Hadamard变换
4. **打包存储**：INT4打包减少内存使用

## 扩展性

模块支持：
- 自定义量化位数
- 灵活的分组策略
- 新的量化算法
- 特殊激活处理策略