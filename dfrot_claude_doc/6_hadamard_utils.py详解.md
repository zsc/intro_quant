# hadamard_utils.py 详细解析

## 文件概述
`hadamard_utils.py` 实现了Hadamard变换相关的所有功能，包括Hadamard矩阵生成、快速Hadamard变换、以及处理非2的幂次维度的特殊方法。

## Hadamard矩阵原理

### 定义
Hadamard矩阵H是一个正交矩阵，满足：
- 所有元素为±1
- H * H^T = n * I（n是矩阵大小）
- 归一化后：(H/√n) * (H/√n)^T = I

### 特性
- 快速变换：O(n log n) vs 普通矩阵乘法O(n²)
- 保持能量：||Hx|| = √n * ||x||
- 对称性：H = H^T（对于标准Hadamard矩阵）

## 核心函数详解

### 1. largest_power_of_2()
```python
def largest_power_of_2(n):
    if n <= 0:
        return 0
    # 找到最大的2的幂次
    power = 0
    while (1 << power) <= n:
        power += 1
    return 1 << (power - 1)
```

**功能**：找到不超过n的最大2的幂次数。

**用途**：确定可以使用快速Hadamard变换的最大维度。

### 2. get_hadK() - 核心函数
```python
def get_hadK(n, transpose=False)
```

**功能**：为任意维度n生成Hadamard变换所需的参数。

#### 处理策略：

**情况1：n是2的幂次**
```python
if largest_power_of_2(n) == n:
    return None, None  # 直接使用快速Hadamard变换
```

**情况2：n不是2的幂次**
```python
# 分解为2的幂次部分和剩余部分
power2_part = largest_power_of_2(n)
remainder = n - power2_part

# 示例：n=28 = 16 + 12
# 使用组合策略处理
```

#### 特殊维度处理
```python
# 预定义的特殊Hadamard矩阵
special_sizes = {12: get_had12, 20: get_had20, 28: get_had28, ...}

if remainder in special_sizes:
    # 使用预定义矩阵
    hadK = special_sizes[remainder]()
```

#### 复杂维度处理（如11008）
```python
if n == 11008:  # LLaMA-13B的特殊维度
    # 11008 = 8192 + 2816
    # 2816 = 2048 + 768
    # 768 = 512 + 256
    # 使用多级分解策略
```

### 3. matmul_hadU_cuda() - 快速Hadamard变换
```python
def matmul_hadU_cuda(X, hadK, K)
```

**功能**：执行快速Hadamard变换（使用CUDA加速）。

**实现策略**：
```python
n = X.shape[-1]
power2_n = largest_power_of_2(n)

if hadK is not None and K is not None:
    # 非2的幂次：混合处理
    X0 = X[..., :power2_n]  # 2的幂次部分
    X1 = X[..., power2_n:]  # 剩余部分
    
    # 对2的幂次部分使用快速变换
    X0 = hadamard_transform(X0, scale=1/math.sqrt(power2_n))
    
    # 对剩余部分使用矩阵乘法
    X1 = X1 @ hadK.to(X1)
    
    # 合并结果
    return torch.cat([X0, X1], dim=-1) @ K.to(X0)
else:
    # 纯2的幂次：直接快速变换
    return hadamard_transform(X, scale=1/math.sqrt(n))
```

### 4. random_hadamard_matrix()
```python
def random_hadamard_matrix(size, device)
```

**功能**：生成随机化的Hadamard矩阵。

**随机化策略**：
1. 生成标准Hadamard矩阵
2. 随机置换行/列
3. 随机翻转符号

```python
# 基础Hadamard矩阵
Q = hadamard_matrix(size, device)

# 随机符号
Q *= (torch.randint(0, 2, (size,), device=device) * 2 - 1)

# 随机置换
perm = torch.randperm(size, device=device)
Q = Q[perm]

return Q
```

### 5. apply_exact_had_to_linear()
```python
def apply_exact_had_to_linear(module, had_dim=-1, output=False)
```

**功能**：对线性层的权重应用精确的Hadamard变换。

**应用场景**：
- MLP的down_proj层优化
- 减少outlier影响

**实现**：
```python
if output:
    # 输出端变换：W = W @ H
    module.weight.data = module.weight.data @ H
else:
    # 输入端变换：W = H @ W
    module.weight.data = H @ module.weight.data
```

## 预定义Hadamard矩阵

### hadamard_matrix.py中的特殊矩阵

文件包含多个预定义的Hadamard矩阵：

```python
def get_had12():  # 12×12 Hadamard矩阵
def get_had20():  # 20×20 Hadamard矩阵
def get_had28():  # 28×28 Hadamard矩阵
def get_had36():  # 36×36 Hadamard矩阵
# ... 更多尺寸
```

这些矩阵是通过数学构造方法生成的，保证正交性。

### 读取外部Hadamard矩阵
```python
def read_and_process_file(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()
    
    # 解析矩阵格式
    # 支持多种格式的Hadamard矩阵文件
```

## 快速Hadamard变换算法

### 标准快速算法（2的幂次）
```python
def fast_hadamard_transform(x, scale=1.0):
    """
    时间复杂度：O(n log n)
    空间复杂度：O(1)（原地操作）
    """
    n = x.shape[-1]
    assert n & (n-1) == 0  # 确保是2的幂次
    
    # 蝶形运算
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                x[j], x[j+h] = x[j] + x[j+h], x[j] - x[j+h]
        h *= 2
    
    return x * scale
```

### 混合算法（任意维度）

对于非2的幂次维度，使用分块策略：

```python
def hybrid_hadamard_transform(x, n):
    # 分解维度
    power2_part = largest_power_of_2(n)
    remainder = n - power2_part
    
    # 分块处理
    x1 = fast_hadamard(x[:power2_part])
    x2 = matrix_multiply(x[power2_part:], special_hadamard)
    
    # 组合结果
    return combine(x1, x2)
```

## 性能优化

### 1. 缓存机制
```python
# 缓存常用的Hadamard矩阵
_hadamard_cache = {}

def get_cached_hadamard(size):
    if size not in _hadamard_cache:
        _hadamard_cache[size] = generate_hadamard(size)
    return _hadamard_cache[size]
```

### 2. GPU加速
```python
# 使用CUDA kernel加速
if fast_hadamard_transform is not None:
    # 使用优化的CUDA实现
    result = fast_hadamard_transform(x, scale)
else:
    # 回退到PyTorch实现
    result = manual_hadamard_transform(x, scale)
```

### 3. 精度控制
```python
# FP32 Hadamard变换选项
if fp32_had:
    x = x.float()
    result = hadamard_transform(x)
    result = result.to(original_dtype)
```

## 实际应用示例

### 在MLP层中应用
```python
# 对down_proj层应用Hadamard变换
layer = model.layers[i].mlp.down_proj
had_K, K = get_hadK(layer.weight.shape[0])

# 应用到权重
apply_exact_had_to_linear(layer, had_dim=-1, output=False)

# 在线计算时使用
output = matmul_hadU_cuda(hidden_states, had_K, K)
```

### 处理不同模型架构
```python
# LLaMA-7B: intermediate_size = 11008
had_K, K = get_hadK(11008)  # 特殊处理

# LLaMA-13B: intermediate_size = 13824
had_K, K = get_hadK(13824)  # 13824 = 8192 + 5632
```

## 数学验证

### 正交性验证
```python
def verify_orthogonality(H):
    n = H.shape[0]
    # 检查 H @ H.T = n * I
    product = H @ H.T
    identity = torch.eye(n) * n
    error = torch.norm(product - identity)
    assert error < 1e-5
```

### 能量保持验证
```python
def verify_energy_preservation(x, H):
    y = x @ H
    # 检查能量缩放
    assert abs(torch.norm(y) - torch.norm(x) * math.sqrt(H.shape[0])) < 1e-5
```

## 扩展性设计

1. **支持新维度**：
   - 添加新的get_hadN()函数
   - 更新get_hadK()的分解策略

2. **优化策略**：
   - 实现更高效的CUDA kernel
   - 添加混合精度支持

3. **应用扩展**：
   - 支持批量Hadamard变换
   - 实现逆Hadamard变换优化