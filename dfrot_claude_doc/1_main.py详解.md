# main.py 详细解析

## 文件概述
`main.py` 是DFRot项目的主入口文件，负责协调整个模型旋转和量化流程。它整合了模型加载、旋转变换、量化处理和评估等核心功能。

## 核心功能

### 1. 主函数 main()

```python
def main():
```

主函数执行以下关键步骤：

#### 1.1 参数解析与初始化
- 调用 `misc.parser_gen()` 解析命令行参数
- 可选集成 wandb 进行实验跟踪
- 设置随机种子确保可重复性

#### 1.2 模型加载
```python
model = model_utils.get_model(args.model, args.hf_token)
model.eval()
```
- 从HuggingFace加载预训练模型
- 设置为评估模式

#### 1.3 权重旋转处理
如果启用旋转 (`--rotate`)：

```python
if args.rotate:
    # 融合LayerNorm层
    rotation_utils.fuse_layer_norms(model)
    
    # 获取旋转矩阵
    Q = get_orthogonal_matrix(model.config.hidden_size, args.rotate_mode, ...)
    
    # 应用旋转
    rotation_utils.rotate_model(model, Q)
```

**旋转模式选择**：
- `householder`: 使用Householder变换
- `orthogonal_procrustes`: 使用优化的Procrustes矩阵（从文件加载）
- `hadamard`: 使用Hadamard矩阵
- `random`: 随机正交矩阵

#### 1.4 激活量化配置
为模型添加激活量化包装器：
```python
quant_utils.add_actquant(model)
```

对于MLP的down_proj层，配置在线Hadamard变换：
```python
if 'down_proj' in name:
    had_K, K = hadamard_utils.get_hadK(model.config.intermediate_size)
    qlayers[name].online_full_had = True
    qlayers[name].had_K = had_K
    qlayers[name].K = K
    qlayers[name].fp32_had = args.fp32_had
```

#### 1.5 权重量化
支持三种模式：

**a) 加载已量化模型**：
```python
if args.load_qmodel_path:
    save_dict = torch.load(args.load_qmodel_path)
    model.load_state_dict(save_dict["model"])
```

**b) GPTQ量化**：
```python
elif not args.w_rtn:
    trainloader = data_utils.get_loaders(...)
    quantizers = gptq_utils.gptq_fwrd(model, trainloader, misc.DEV, args)
```

**c) RTN量化**：
```python
else:
    quantizers = gptq_utils.rtn_fwrd(model, misc.DEV, args)
```

#### 1.6 激活值量化配置
为不同层配置不同的量化参数：
```python
for name in qlayers:
    # 确定量化位数
    if 'k_proj' in name:
        layer_input_bits = args.k_bits
    elif 'v_proj' in name:
        layer_input_bits = args.v_bits
    # ... 其他层配置
    
    # 配置量化器
    qlayers[name].inp_quant.configure(
        bits=layer_input_bits,
        groupsize=layer_groupsize,
        sym=layer_a_sym,
        clip_ratio=layer_a_clip_ratio
    )
```

#### 1.7 模型评估
```python
if args.lm_eval:
    import lm_eval
    # 运行语言模型评估任务
```

## 关键参数说明

### 旋转相关
- `--rotate`: 是否启用旋转
- `--rotate_mode`: 旋转模式选择
- `--indices_path`: Procrustes矩阵路径
- `--fp32_had`: 是否使用FP32精度Hadamard变换

### 量化相关
- `--w_bits`: 权重量化位数
- `--a_bits`: 激活值量化位数
- `--k_bits`: K矩阵量化位数
- `--v_bits`: V矩阵量化位数
- `--w_rtn`: 是否使用RTN量化（否则用GPTQ）
- `--w_groupsize`: 权重量化分组大小
- `--a_groupsize`: 激活量化分组大小

### 对称性相关
- `--a_asym`: 激活值非对称量化
- `--k_asym`: K矩阵非对称量化
- `--v_asym`: V矩阵非对称量化

### 其他
- `--cal_dataset`: 校准数据集
- `--nsamples`: 校准样本数
- `--seed`: 随机种子
- `--lm_eval`: 是否运行评估

## 执行流程图

```mermaid
graph TD
    Start[开始] --> Parse[解析参数]
    Parse --> Load[加载模型]
    Load --> Rotate{是否旋转?}
    
    Rotate -->|是| FuseLN[融合LayerNorm]
    FuseLN --> GetQ[获取旋转矩阵Q]
    GetQ --> ApplyRotate[应用旋转]
    ApplyRotate --> AddActQuant[添加激活量化器]
    
    Rotate -->|否| AddActQuant
    
    AddActQuant --> WeightQuant{权重量化方式}
    WeightQuant -->|加载| LoadQuant[加载量化模型]
    WeightQuant -->|GPTQ| GPTQQuant[GPTQ量化]
    WeightQuant -->|RTN| RTNQuant[RTN量化]
    
    LoadQuant --> ActQuant[配置激活量化]
    GPTQQuant --> ActQuant
    RTNQuant --> ActQuant
    
    ActQuant --> Eval{评估?}
    Eval -->|是| RunEval[运行评估]
    Eval -->|否| End[结束]
    RunEval --> End
```

## 内存管理

主函数中包含内存清理：
```python
misc.cleanup_memory(verbos=True)
```
在旋转操作后清理GPU内存，避免内存溢出。

## 错误处理

- 检查模型类型支持（仅支持LLaMA、Mistral、Qwen）
- 验证参数组合的合理性
- 确保旋转模式下必须提供indices_path（对于Procrustes模式）

## 扩展性设计

1. **模块化设计**：各功能模块独立，易于扩展
2. **配置灵活**：通过命令行参数控制所有行为
3. **保存/加载机制**：支持保存和加载量化模型
4. **评估集成**：集成lm_eval进行标准评估

## 性能优化点

1. **LayerNorm融合**：减少计算开销
2. **在线Hadamard变换**：针对特定层优化
3. **分组量化**：支持不同粒度的量化
4. **内存管理**：及时清理不需要的张量

## 使用示例

```bash
# 基础运行
python main.py --model meta-llama/Meta-Llama-3-8B --rotate --w_bits 4 --a_bits 4

# 使用优化的Procrustes矩阵
python main.py --model meta-llama/Meta-Llama-3-8B \
    --rotate --rotate_mode orthogonal_procrustes \
    --indices_path path/to/matrix.npy \
    --w_bits 4 --a_bits 4 --lm_eval

# 加载已量化模型
python main.py --model meta-llama/Meta-Llama-3-8B \
    --rotate --load_qmodel_path model.pt \
    --a_bits 4 --lm_eval
```