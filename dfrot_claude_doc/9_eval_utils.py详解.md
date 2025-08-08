# eval_utils.py 详细解析

## 文件概述
`eval_utils.py` 提供模型评估功能，主要用于计算困惑度（Perplexity, PPL），这是评估语言模型质量的关键指标。

## 核心函数

### evaluator() - 主评估函数
```python
def evaluator(model, testenc, dev, args)
```

**功能**：评估模型在测试集上的困惑度。

**参数**：
- `model`: 待评估的模型
- `testenc`: 编码后的测试数据
- `dev`: 设备（cuda/cpu）
- `args`: 配置参数

## 评估流程详解

### 1. 数据准备
```python
# 设置序列长度
seqlen = model.seqlen

# 计算总的评估步数
nsamples = testenc.numel() // seqlen

# 创建评估批次
testenc = testenc[:, :nsamples * seqlen].reshape(nsamples, seqlen)
```

**数据重塑**：
- 将长文本切分为固定长度的序列
- 每个序列长度为seqlen（通常2048）
- 丢弃不足一个序列长度的尾部数据

### 2. 批处理设置
```python
# 动态批大小
batch_size = 1  # 可根据GPU内存调整

# 创建批次
for i in range(0, nsamples, batch_size):
    batch = testenc[i:i+batch_size]
```

### 3. 前向传播与损失计算

#### 3.1 标准评估模式
```python
with torch.no_grad():
    # 前向传播
    outputs = model(input_ids=batch)
    
    # 获取logits
    logits = outputs.logits
    
    # 计算交叉熵损失
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = batch[:, 1:].contiguous()
    
    loss_fct = nn.CrossEntropyLoss()
    loss = loss_fct(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1)
    )
```

#### 3.2 移位预测
```python
# 模型预测下一个token
# 输入: [token_0, token_1, ..., token_n-1]
# 目标: [token_1, token_2, ..., token_n]

shift_logits = logits[:, :-1, :]  # 去掉最后一个预测
shift_labels = batch[:, 1:]       # 去掉第一个token
```

### 4. 困惑度计算
```python
# 累积负对数似然
neg_log_likelihood += loss.float() * (seqlen - 1)

# 计算困惑度
ppl = torch.exp(neg_log_likelihood / ((nsamples - 1) * (seqlen - 1)))
```

**数学公式**：
```
PPL = exp(- 1/N * Σ log P(x_i | x_<i))
```
其中N是总token数。

## 优化技巧

### 1. 内存管理
```python
# 使用torch.no_grad()避免梯度计算
with torch.no_grad():
    # 评估代码
    
# 及时清理缓存
if i % 50 == 0:
    torch.cuda.empty_cache()
```

### 2. 混合精度评估
```python
# 使用半精度加速
with torch.cuda.amp.autocast():
    outputs = model(input_ids=batch)
```

### 3. 分块处理长序列
```python
def evaluate_long_sequence(model, long_seq, chunk_size=2048):
    total_loss = 0
    chunks = long_seq.split(chunk_size, dim=1)
    
    for chunk in chunks:
        loss = compute_loss(model, chunk)
        total_loss += loss
    
    return total_loss / len(chunks)
```

## 评估指标详解

### 困惑度（Perplexity）
- **定义**：模型对测试数据的不确定性
- **范围**：[1, ∞)，越低越好
- **直观理解**：平均有多少个可能的下一个词

### 损失与困惑度的关系
```python
# 交叉熵损失
loss = CrossEntropyLoss(predictions, targets)

# 困惑度
perplexity = exp(loss)
```

## 完整评估示例

```python
def full_evaluation(model, test_dataset, args):
    """完整的模型评估流程"""
    
    # 1. 准备数据
    testenc = prepare_test_data(test_dataset)
    
    # 2. 设置评估模式
    model.eval()
    
    # 3. 初始化指标
    total_loss = 0
    total_tokens = 0
    
    # 4. 批量评估
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # 移到设备
            batch = batch.to(args.device)
            
            # 前向传播
            outputs = model(batch)
            
            # 计算损失
            loss = compute_loss(outputs, batch)
            
            # 累积
            total_loss += loss.item() * batch.size(0)
            total_tokens += batch.numel()
    
    # 5. 计算最终指标
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    
    return {
        'loss': avg_loss,
        'perplexity': perplexity
    }
```

## 数据集特定评估

### WikiText-2评估
```python
def evaluate_wikitext2(model, args):
    # 加载数据集
    test = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    
    # 编码
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    testenc = tokenizer("\n\n".join(test['text']), return_tensors='pt')
    
    # 评估
    ppl = evaluator(model, testenc.input_ids, 'cuda', args)
    return ppl
```

### C4评估
```python
def evaluate_c4(model, args):
    # C4数据集的特殊处理
    test = load_dataset('c4', 'en', split='validation')
    # ... 类似处理
```

## 评估结果解释

### 典型PPL范围
- **优秀**：< 10
- **良好**：10-20
- **一般**：20-50
- **较差**：> 50

### 量化对PPL的影响
```python
# 原始模型
baseline_ppl = 5.47

# 4-bit量化后
quantized_ppl = 6.20

# 退化率
degradation = (quantized_ppl - baseline_ppl) / baseline_ppl * 100
print(f"PPL退化: {degradation:.1f}%")
```

## 批量评估脚本

```python
def batch_evaluate_models(model_paths, test_data, args):
    """批量评估多个模型"""
    results = {}
    
    for path in model_paths:
        # 加载模型
        model = load_model(path)
        
        # 评估
        ppl = evaluator(model, test_data, args.device, args)
        
        # 记录结果
        results[path] = ppl
        
        # 清理内存
        del model
        torch.cuda.empty_cache()
    
    return results
```

## 性能监控

```python
def evaluate_with_profiling(model, test_data, args):
    """带性能分析的评估"""
    import time
    
    start_time = time.time()
    start_memory = torch.cuda.memory_allocated()
    
    # 执行评估
    ppl = evaluator(model, test_data, args.device, args)
    
    # 统计
    elapsed_time = time.time() - start_time
    peak_memory = torch.cuda.max_memory_allocated() - start_memory
    
    print(f"Perplexity: {ppl:.2f}")
    print(f"Time: {elapsed_time:.2f}s")
    print(f"Peak Memory: {peak_memory / 1024**3:.2f}GB")
    
    return ppl
```

## 错误处理

```python
def safe_evaluator(model, testenc, dev, args):
    """带错误处理的评估器"""
    try:
        ppl = evaluator(model, testenc, dev, args)
        return ppl
    except torch.cuda.OutOfMemoryError:
        print("GPU内存不足，尝试减小批大小")
        torch.cuda.empty_cache()
        # 使用更小的批大小重试
        return evaluator(model, testenc, dev, args, batch_size=1)
    except Exception as e:
        print(f"评估失败: {e}")
        return float('inf')
```

## 与lm-eval集成

```python
def run_lm_eval_harness(model, args):
    """运行lm-eval评估套件"""
    import lm_eval
    
    # 创建模型包装器
    lm = lm_eval.models.huggingface.HFLM(
        pretrained=model,
        device="cuda",
        batch_size=args.batch_size
    )
    
    # 运行任务
    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=["winogrande", "hellaswag", "arc_easy", "arc_challenge"],
        num_fewshot=0,
        batch_size=args.batch_size
    )
    
    return results
```

## 调试建议

1. **验证数据处理**：
```python
print(f"Test data shape: {testenc.shape}")
print(f"Number of evaluation batches: {nsamples}")
```

2. **检查中间结果**：
```python
print(f"Batch {i}: Loss = {loss.item():.4f}")
```

3. **对比基准**：
始终与未量化模型对比，确保退化在可接受范围内。