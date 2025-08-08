# gptq_utils.py 详细解析

## 文件概述
`gptq_utils.py` 实现了GPTQ（Generative Pre-trained Transformer Quantization）算法，这是一种基于Hessian信息的高效权重量化方法。该模块还包含RTN（Round-to-Nearest）量化作为基准方法。

## GPTQ算法原理

GPTQ通过考虑权重之间的相关性（通过Hessian矩阵捕获），逐列优化量化误差，并使用误差补偿机制提高量化精度。

### 核心思想
1. **Hessian信息**：捕获激活值的二阶统计信息
2. **逐列量化**：按重要性顺序处理权重列
3. **误差补偿**：将量化误差传播到未量化的权重

## GPTQ类详解

### 1. 类初始化
```python
class GPTQ:
    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0
```

**关键属性**：
- `H`: Hessian矩阵，大小为[columns × columns]
- `nsamples`: 累积的样本数

### 2. add_batch() - 收集激活统计
```python
def add_batch(self, inp, out):
```

**功能**：收集输入激活值，更新Hessian矩阵。

**数学原理**：
```python
# 增量更新Hessian
self.H *= self.nsamples / (self.nsamples + tmp)
self.nsamples += tmp

# 归一化输入
inp = math.sqrt(2 / self.nsamples) * inp.float()

# 更新Hessian: H = H + inp @ inp^T
self.H += inp.matmul(inp.t())
```

**Hessian的意义**：
- H[i,j]表示第i列和第j列激活值的相关性
- 对角线元素表示各列的重要性

### 3. fasterquant() - 核心量化算法
```python
def fasterquant(self, blocksize=128, percdamp=0.01, groupsize=-1, 
                actorder=False, static_groups=False)
```

#### 3.1 预处理阶段
```python
# 获取权重
W = self.layer.weight.data.clone().float()

# 查找量化参数
if not self.quantizer.ready():
    self.quantizer.find_params(W)

# 处理死神经元
H = self.H
dead = torch.diag(H) == 0
H[dead, dead] = 1
W[:, dead] = 0
```

#### 3.2 激活顺序处理（可选）
```python
if actorder:
    # 按Hessian对角线降序排序（重要性排序）
    perm = torch.argsort(torch.diag(H), descending=True)
    W = W[:, perm]
    H = H[perm][:, perm]
    invperm = torch.argsort(perm)
```

**原理**：先量化重要的列，减少累积误差。

#### 3.3 Hessian求逆（Cholesky分解）
```python
# 添加阻尼项避免数值不稳定
damp = percdamp * torch.mean(torch.diag(H))
diag = torch.arange(self.columns, device=self.dev)
H[diag, diag] += damp

# Cholesky分解求逆
H = torch.linalg.cholesky(H)
H = torch.cholesky_inverse(H)
H = torch.linalg.cholesky(H, upper=True)
Hinv = H
```

**数学原理**：
- Cholesky分解：H = L * L^T
- 求逆更高效：H^(-1) = (L^T)^(-1) * L^(-1)

#### 3.4 分块量化主循环
```python
for i1 in range(0, self.columns, blocksize):
    i2 = min(i1 + blocksize, self.columns)
    count = i2 - i1
    
    W1 = W[:, i1:i2].clone()
    Q1 = torch.zeros_like(W1)
    Err1 = torch.zeros_like(W1)
    Losses1 = torch.zeros_like(W1)
    Hinv1 = Hinv[i1:i2, i1:i2]
```

#### 3.5 逐列量化与误差补偿
```python
for i in range(count):
    w = W1[:, i]
    d = Hinv1[i, i]
    
    # 分组量化参数更新
    if groupsize != -1:
        if (i1 + i) % groupsize == 0:
            self.quantizer.find_params(W[:, (i1 + i): (i1 + i + groupsize)])
    
    # 量化当前列
    q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
    Q1[:, i] = q
    
    # 计算损失
    Losses1[:, i] = (w - q) ** 2 / d ** 2
    
    # 误差补偿：更新剩余列
    err1 = (w - q) / d
    W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
    Err1[:, i] = err1
```

**误差补偿公式**：
```
W_j = W_j - (W_i - Q_i) / H_ii * H_ij
```
将第i列的量化误差按Hessian权重分配到后续列。

#### 3.6 块间误差传播
```python
# 更新剩余未量化的权重
W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

### 4. 分组量化支持
```python
if static_groups:
    # 预计算每组的量化参数
    groups = []
    for i in range(0, self.columns, groupsize):
        quantizer = copy.deepcopy(self.quantizer)
        quantizer.find_params(W[:, i: (i + groupsize)])
        groups.append(quantizer)
```

**两种分组策略**：
1. **静态分组**：预先计算所有组的参数
2. **动态分组**：量化时计算当前组参数

## 辅助函数详解

### 1. gptq_fwrd() - GPTQ前向处理
```python
def gptq_fwrd(model, dataloader, dev, args)
```

**功能**：对整个模型执行GPTQ量化。

**执行流程**：
```python
# 1. 准备校准数据
inps, outs, attention_masks, position_ids = prepare_calibration_input(...)

# 2. 对每层执行GPTQ
for i in range(len(layers)):
    layer = layers[i]
    
    # 2.1 收集子层
    subset = find_layers(layer)
    gptq_layers = {}
    
    # 2.2 创建GPTQ对象
    for name in subset:
        gptq_layers[name] = GPTQ(subset[name])
    
    # 2.3 收集激活统计（前向传播）
    for j in range(args.nsamples):
        outs[j] = layer(inps[j], ...)
        for name in subset:
            gptq_layers[name].add_batch(...)
    
    # 2.4 执行量化
    for name in subset:
        gptq_layers[name].fasterquant(...)
```

### 2. rtn_fwrd() - RTN量化
```python
def rtn_fwrd(model, dev, args)
```

**功能**：执行简单的Round-to-Nearest量化。

**特点**：
- 不考虑激活统计
- 直接舍入到最近量化值
- 作为GPTQ的基准对比

**实现**：
```python
for name in subset:
    # 创建量化器
    quantizer = quant_utils.WeightQuantizer()
    quantizer.configure(...)
    
    # 查找参数并量化
    quantizer.find_params(subset[name].weight.data)
    subset[name].weight.data = quantizer.quantize(subset[name].weight.data)
```

## 关键优化技术

### 1. 分块处理
```python
blocksize = 128  # 默认块大小
```
- 减少内存使用
- 提高缓存效率
- 支持大模型量化

### 2. 阻尼项（Damping）
```python
damp = percdamp * torch.mean(torch.diag(H))
H[diag, diag] += damp
```
- 提高数值稳定性
- 避免奇异矩阵
- 默认1%的阻尼

### 3. 激活顺序（Act Order）
- 按重要性排序权重列
- 减少累积误差
- 提高量化质量

## 使用示例

### GPTQ量化
```python
# 准备数据加载器
trainloader = data_utils.get_loaders(
    cal_dataset="c4",
    nsamples=128,
    seed=0,
    model=model_name,
    seqlen=2048
)

# 执行GPTQ
quantizers = gptq_fwrd(
    model=model,
    dataloader=trainloader,
    dev="cuda",
    args=args
)
```

### RTN量化
```python
# 直接量化，无需校准数据
quantizers = rtn_fwrd(
    model=model,
    dev="cuda",
    args=args
)
```

## 性能分析

### 时间复杂度
- Hessian计算：O(n² × samples)
- Cholesky分解：O(n³)
- 量化循环：O(n² / blocksize)

### 内存复杂度
- Hessian矩阵：O(n²)
- 权重缓存：O(rows × columns)

## GPTQ vs RTN对比

| 特性 | GPTQ | RTN |
|------|------|-----|
| 考虑激活统计 | ✓ | ✗ |
| 误差补偿 | ✓ | ✗ |
| 计算复杂度 | 高 | 低 |
| 量化质量 | 优秀 | 一般 |
| 需要校准数据 | ✓ | ✗ |

## 调参建议

1. **blocksize**：
   - 小值（32-64）：更精确但更慢
   - 大值（128-256）：更快但可能损失精度

2. **percdamp**：
   - 0.01（默认）：适用于大多数情况
   - 增大：提高稳定性但可能损失精度

3. **groupsize**：
   - -1：全局量化参数
   - 128：细粒度量化，更高精度

4. **actorder**：
   - True：更好的量化质量
   - False：更快的执行速度

## 扩展性

该模块支持：
- 自定义量化器
- 不同的误差度量
- 并行处理多层
- 混合精度量化