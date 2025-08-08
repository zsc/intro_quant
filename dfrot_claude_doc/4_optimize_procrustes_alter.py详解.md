# optimize_procrustes_alter.py 详细解析

## 文件概述
`optimize_procrustes_alter.py` 是DFRot项目中用于优化旋转矩阵的核心脚本。它使用Procrustes算法迭代优化旋转矩阵，以最小化量化误差，特别是处理massive activation的影响。

## 核心算法原理

### Procrustes问题
正交Procrustes问题是寻找最优正交矩阵R，使得：
```
min ||A*R - B||_F
```
其中A是原始矩阵，B是目标矩阵（量化后的矩阵）。

## 核心函数详解

### 1. orthogonal_procrustes()
```python
def orthogonal_procrustes(A, B)
```

**功能**：求解正交Procrustes问题。

**算法步骤**：
1. 计算相关矩阵：`C = A^T * B`
2. SVD分解：`C = U * Σ * V^T`
3. 最优旋转矩阵：`R = U * V^T`

**数学证明**：
这个解使得`trace(R^T * A^T * B)`最大化，等价于最小化Frobenius范数。

### 2. get_best_rotate_via_procrustes() - 核心优化函数
```python
def get_best_rotate_via_procrustes(A_init, log_func, n_bits=4, steps=1000, 
                                   show_init=False, clip_ratio=1.0, args=None)
```

**功能**：通过迭代Procrustes优化获得最佳旋转矩阵。

#### 2.1 初始化阶段（show_init=True）
```python
if show_init:
    # 生成并比较不同初始矩阵
    hadamard = random_hadamard_matrix(shape, A_init.device)
    R_random = torch.linalg.qr(torch.randn(shape, shape))[0]
    
    # 评估不同矩阵的量化误差
    init_loss = torch.norm(A_init - quant_func(A_init, n_bits))
    hadamard_loss = torch.norm(A_init @ hadamard - quant_func(A_init @ hadamard, n_bits))
    random_loss = torch.norm(A_init @ R_random - quant_func(A_init @ R_random, n_bits))
```

#### 2.2 迭代优化阶段
```python
# 初始化
R_accumulate = torch.eye(shape)
best_loss = torch.norm(A - quant_func(A, n_bits)) + 100

# Procrustes迭代
for step in range(1, steps + 1):
    # 当前旋转后的矩阵
    A_ = A @ R_accumulate
    # 量化后的目标
    B_ = quant_func(A_, n_bits=n_bits, clip_ratio=clip_ratio)
    # 求解最优旋转
    R = torch.linalg.qr(orthogonal_procrustes(A_, B_))[0]
    # 计算新的损失
    loss = torch.norm(A @ R_accumulate @ R - quant_func(A @ R_accumulate @ R, n_bits))
    
    # 更新判断
    if loss <= best_loss and (best_loss - loss) > 0.1:
        best_loss = loss
        R_accumulate = R_accumulate @ R
    else:
        break
```

**关键点**：
- 使用QR分解确保正交性
- 设置改进阈值0.1避免过小更新
- 累积旋转矩阵

### 3. 主函数流程

```python
if __name__ == "__main__":
```

#### 3.1 参数配置
```python
parser.add_argument('--rotate_mode', choices=['hadamard', 'random'])
parser.add_argument('--data_principle', default='alter')
parser.add_argument('--alpha', type=float, default=100, help='massive activation importance')
```

- `rotate_mode`: 初始矩阵类型
- `data_principle`: 数据处理原则（alter表示交替优化）
- `alpha`: massive activation的重要性权重

#### 3.2 数据加载
```python
def get_data(saved_path):
    with open(saved_path, 'rb') as f:
        loaded_dict = pickle.load(f)
    output = np.concatenate([value[0].squeeze() for _, value in loaded_dict.items()], axis=0)
    return output
```

加载预先保存的校准数据（来自generate_calibration.py）。

#### 3.3 交替优化流程（Alternating Optimization）

```python
for idx in range(alter_num):  # alter_num = 100
    # 1. 识别massive activation
    if 'Mistral-7B' not in model_name:
        threshold = 8.5
        # 量化误差小于阈值的激活值被放大
        A = torch.where(error_A_init.reshape(-1, 1) < threshold, 
                       _A * args.alpha, _A)
    else:
        # Mistral模型使用不同策略
        A = torch.where(error_random.reshape(-1, 1) < error_A_init.reshape(-1, 1), 
                       _A, _A * args.alpha)
    
    # 2. 执行一步Procrustes优化
    procrustes = get_best_rotate_via_procrustes(
        A @ R_optimize, log_func, n_bits=n_bits,
        steps=optimize_max_num, clip_ratio=clip_ratio
    )
    
    # 3. 更新并正交化
    R_optimize = R_optimize @ procrustes
    R_optimize = torch.linalg.qr(R_optimize)[0]
```

**核心思想**：
1. **识别问题区域**：找出量化误差较小的区域（这些是massive activation）
2. **加权处理**：对这些区域施加更大权重（alpha倍）
3. **迭代优化**：反复优化直到收敛

#### 3.4 结果保存
```python
# 最终旋转矩阵
R_optimize = StartR @ R_optimize

# 验证正交性
log_func(f"Sum of Diag(R @ R.T): {torch.sum(torch.diag(R_optimize @ R_optimize.T))}")

# 保存为numpy数组
R_optimize = to_numpy(R_optimize)
save_path = os.path.join(data_dir, model_name + f"-{n_bits}.npy")
np.save(save_path, R_optimize)
```

## 关键创新点

### 1. Massive Activation处理
```python
# 识别massive activation的两种策略
# 策略1：固定阈值
A = torch.where(error_A_init < threshold, _A * alpha, _A)

# 策略2：相对比较
A = torch.where(error_random < error_A_init, _A, _A * alpha)
```

**原理**：
- Massive activation在原始空间量化误差小
- 通过加权强制优化关注这些区域
- 交替优化平衡整体性能

### 2. 交替优化（Alternating）
```python
for idx in range(100):  # 100轮交替
    # 更新数据权重
    # 优化旋转矩阵
    # 正交化确保约束
```

**优势**：
- 避免局部最优
- 逐步改进解
- 保持正交约束

### 3. 模型特定调优
```python
if 'Mistral-7B' not in model_name:
    threshold = 8.5
else:
    # Mistral使用不同策略
```

针对不同模型架构使用不同的优化策略。

## 使用示例

### 基本运行
```bash
python optimize_procrustes_alter.py \
    --rotate_mode hadamard \
    --data_principle alter \
    --alpha 100
```

### 批量实验
```python
# 自动生成实验脚本
if not torch.cuda.is_available():
    alphas = [1, 5, 10, 20, 50, 100, 200, 500, 1000]
    for alpha in alphas:
        print(f"python3 optimize_procrustes_alter.py --alpha {alpha}")
```

## 输出文件结构

```
rms_norm_feature_hadamard_alter/
└── 100/  # alpha值
    ├── LLaMA-3-8B_procrustes.txt  # 日志文件
    └── LLaMA-3-8B-4.npy          # 优化的旋转矩阵
```

## 性能分析

### 时间复杂度
- SVD分解：O(n³)
- 矩阵乘法：O(n³)
- 总体：O(iterations × n³)

### 内存使用
- 主要消耗：校准数据和旋转矩阵
- 优化：使用float32而非float64可减少内存

## 调参建议

1. **alpha参数**：
   - 小值（1-10）：轻微调整
   - 中值（50-100）：平衡处理
   - 大值（200-1000）：强调massive activation

2. **alter_num**：
   - 默认100轮通常足够
   - 可根据收敛情况调整

3. **threshold**：
   - 8.5适用于大多数LLaMA模型
   - 可通过实验确定最佳值

## 扩展性

该脚本支持：
- 添加新的初始化策略
- 自定义量化函数
- 不同的优化目标
- 并行处理多个模型