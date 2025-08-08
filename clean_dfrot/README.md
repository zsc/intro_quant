# DFRot 核心方法复现

这是DFRot（Dual-Free Rotation）算法的完整核心实现，基于论文 "DFRot: Achieving Outlier-Free and Massive Activation-Free for Rotated LLMs with Refined Rotation"。

## 核心创新

DFRot通过以下关键技术实现了高质量的4-bit量化：

1. **识别并特殊处理Massive Activation**：发现并解决了导致RO和RH性能差异的根本原因
2. **加权损失函数**：将massive activation作为长尾优化问题处理
3. **Procrustes优化**：交替优化旋转矩阵和量化参数
4. **混合旋转策略**：结合Hadamard和正交矩阵的优势

## 项目结构

```
clean_dfrot/
├── rotation_utils.py          # 旋转操作核心模块
├── quant_utils.py             # 量化功能模块
├── optimize_procrustes.py     # Procrustes优化算法
├── hadamard_utils.py          # Hadamard变换实现
├── main.py                    # 主程序入口
├── test_dfrot.py              # 测试套件
└── README.md                  # 本文档
```

## 模块说明

### 1. rotation_utils.py
- 生成各种正交矩阵（随机、Hadamard）
- LayerNorm融合到线性层
- 旋转模型各组件（嵌入层、注意力、MLP）

### 2. quant_utils.py
- 基础量化器实现
- 激活值和权重量化器
- Massive activation识别算法
- 量化线性层实现

### 3. optimize_procrustes.py
- 正交Procrustes问题求解
- DFRot核心优化算法
- 旋转矩阵的迭代优化

### 4. hadamard_utils.py
- 标准Hadamard矩阵生成
- 快速Hadamard变换（FHT）
- 混合维度处理（非2的幂）

### 5. main.py
- 完整的DFRot流程实现
- 演示模型定义
- 端到端的量化pipeline

## 核心算法流程

### 1. 预处理阶段
```python
# 融合LayerNorm到线性层
fuse_model_layernorms(model)

# 收集校准数据
calibration_data = generate_calibration_data(model, config)
```

### 2. 旋转优化阶段
```python
# 识别massive activation
massive_mask = identify_massive_activations(X_cal, n_bits)

# 构造加权数据集
X_weighted = X_cal.clone()
X_weighted[massive_mask] *= gamma

# 迭代优化旋转矩阵
for iteration in range(iterations):
    # 量化当前旋转
    X_quantized = quantize(X_weighted @ R)
    
    # Procrustes优化
    R_delta = orthogonal_procrustes(X_weighted @ R, X_quantized)
    
    # 更新旋转矩阵
    R = R @ R_delta
```

### 3. 量化阶段
```python
# 应用旋转到模型
rotate_model(model, rotation_matrix)

# 权重量化
apply_weight_quantization(model, w_bits)

# 激活量化配置
add_activation_quantization(model, config)
```

## 使用示例

### 基础使用
```python
from rotation_utils import get_orthogonal_matrix
from quant_utils import Quantizer
from optimize_procrustes import optimize_rotation_matrix

# 生成旋转矩阵
Q = get_orthogonal_matrix(768, mode="hadamard")

# 优化旋转矩阵
R = optimize_rotation_matrix(
    calibration_data,
    gamma=100.0,      # massive activation权重
    n_bits=4,         # 量化位数
    iterations=100,   # 迭代次数
    init_mode="hadamard"
)

# 量化
quantizer = Quantizer(n_bits=4, symmetric=False)
x_quant = quantizer.quant_dequant(x @ R)
```

### 运行主程序
```bash
# 使用Hadamard初始化
python main.py --rotate_mode hadamard --w_bits 4 --a_bits 4

# 使用Procrustes优化
python main.py --rotate_mode procrustes --gamma 100 --iterations 100

# 加载已有旋转矩阵
python main.py --rotation_matrix_path rotation_matrix.pt
```

### 运行测试
```bash
python test_dfrot.py
```

## 关键参数

- `w_bits`: 权重量化位数（默认4）
- `a_bits`: 激活量化位数（默认4）
- `gamma`: massive activation权重（默认100）
- `rotate_mode`: 旋转模式（random/hadamard/procrustes）
- `iterations`: 优化迭代次数（默认100）

## 依赖

- PyTorch >= 1.10
- NumPy >= 1.19

## 安装依赖
```bash
pip install torch numpy
```

## 实验结果

根据论文，DFRot在LLaMA3-70B上实现了：
- W4A4KV4: PPL改进0.98
- W4A4KV16: PPL改进0.95

仅使用单个校准样本即可达到显著改进。

## 核心贡献

1. **理论贡献**：解释了RH优于RO的根本原因 - massive activation的处理差异
2. **算法创新**：提出加权损失函数处理长尾分布的massive activation
3. **工程价值**：仅需单样本校准即可显著提升量化性能

## 引用

```bibtex
@article{xiang2024dfrot,
  title={DFRot: Achieving Outlier-Free and Massive Activation-Free for Rotated LLMs with Refined Rotation},
  author={Xiang, Jingyang and Zhang, Saiqian},
  journal={arXiv preprint arXiv:2412.00648},
  year={2024}
}
```

## 总结

本实现完整复现了DFRot的核心方法，包括：
- ✅ 旋转矩阵生成和优化
- ✅ Massive activation识别和处理
- ✅ Procrustes迭代优化算法
- ✅ 完整的量化流程
- ✅ LayerNorm融合技术
- ✅ Hadamard变换优化

代码结构清晰，模块化设计，易于理解和扩展。