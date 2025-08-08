# DFRot 算法伪代码与实现细节

## 完整算法流程

### Algorithm 1: DFRot主算法

```
算法: DFRot (Dual-Free Rotation Optimization)
输入: 
    - 模型 M
    - 校准数据集 D
    - 量化配置 (w_bits, a_bits, k_bits, v_bits)
    - 超参数 γ (massive activation权重)
输出:
    - 量化模型 M_q

步骤:
1. 预处理阶段
   1.1 融合LayerNorm到线性层
   1.2 收集校准激活值
   
2. 旋转优化阶段
   2.1 识别massive activation tokens
   2.2 优化旋转矩阵R
   
3. 量化阶段
   3.1 应用旋转变换
   3.2 权重量化(GPTQ/RTN)
   3.3 配置激活量化
   
4. 评估阶段
   4.1 计算困惑度
   4.2 运行零样本任务
```

## 详细伪代码实现

### 1. 预处理阶段

```python
函数 Preprocess(model, calibration_data):
    """预处理模型和数据"""
    
    # 1.1 融合LayerNorm
    for layer in model.layers:
        # 融合input_layernorm到q,k,v投影
        W_q_new = W_q * layernorm.weight
        W_k_new = W_k * layernorm.weight
        W_v_new = W_v * layernorm.weight
        
        # 融合post_attention_layernorm到up,gate投影
        W_up_new = W_up * post_layernorm.weight
        W_gate_new = W_gate * post_layernorm.weight
        
        # 重置layernorm权重为1
        layernorm.weight = 1
        post_layernorm.weight = 1
    
    # 1.2 收集激活值
    activations = {}
    with torch.no_grad():
        for batch in calibration_data:
            for layer_idx, layer in enumerate(model.layers):
                # 收集每层的输入激活
                act = layer.input_layernorm.input
                if layer_idx not in activations:
                    activations[layer_idx] = []
                activations[layer_idx].append(act)
    
    # 合并所有批次
    for layer_idx in activations:
        activations[layer_idx] = concatenate(activations[layer_idx])
    
    return activations
```

### 2. 旋转矩阵优化

```python
函数 OptimizeRotation(X_cal, gamma=100, n_bits=4, iterations=100):
    """优化旋转矩阵以最小化量化误差"""
    
    # 2.1 初始化
    n = X_cal.shape[-1]  # 隐藏维度
    R = random_hadamard_matrix(n)  # 初始化为Hadamard矩阵
    
    # 2.2 识别massive activation
    X_massive, X_normal = IdentifyMassiveActivation(X_cal, n_bits)
    
    # 2.3 交替优化
    for t in range(iterations):
        # Step 1: 构造加权数据集
        X_weighted = []
        for x in X_cal:
            if x in X_massive:
                X_weighted.append(gamma * x)  # 加权massive activation
            else:
                X_weighted.append(x)
        
        # Step 2: 计算量化参数
        X_rotated = X_weighted @ R
        scale, zero_point = ComputeQuantParams(X_rotated, n_bits)
        X_quantized = Quantize(X_rotated, scale, zero_point, n_bits)
        
        # Step 3: Procrustes优化
        R_new = OrthogonalProcrustes(X_weighted, X_quantized, R)
        
        # Step 4: 检查收敛
        loss_old = ||X_weighted @ R - Quantize(X_weighted @ R)||²
        loss_new = ||X_weighted @ R_new - Quantize(X_weighted @ R_new)||²
        
        if loss_new < loss_old - 0.1:  # 改进阈值
            R = R_new
        else:
            break  # 收敛
        
        # Step 5: 正交化确保约束
        R = QR_decomposition(R)[0]
    
    return R
```

### 3. Massive Activation识别

```python
函数 IdentifyMassiveActivation(X, n_bits=4, threshold=8.5):
    """识别massive activation tokens"""
    
    X_massive = []
    X_normal = []
    
    for x in X:
        # 计算原始量化误差
        x_quant = Quantize(x, n_bits)
        error = ||x - x_quant||₂
        
        if error < threshold:
            # Massive activation: 量化误差反而小
            X_massive.append(x)
        else:
            # 普通token
            X_normal.append(x)
    
    # 特殊处理Mistral模型
    if model_type == "Mistral":
        # 使用相对比较策略
        for x in X:
            error_original = ||x - Quantize(x)||₂
            error_random = ||x@R_random - Quantize(x@R_random)||₂
            
            if error_random < error_original:
                X_massive.append(x)
            else:
                X_normal.append(x)
    
    return X_massive, X_normal
```

### 4. Orthogonal Procrustes求解

```python
函数 OrthogonalProcrustes(X, Y, R_current):
    """求解正交Procrustes问题: min ||XR - Y||_F"""
    
    # 当前旋转后的数据
    X_rotated = X @ R_current
    
    # 计算相关矩阵
    C = X_rotated.T @ Y
    
    # SVD分解
    U, Sigma, V_T = SVD(C)
    
    # 最优旋转矩阵
    R_delta = U @ V_T
    
    # 返回增量旋转
    return R_current @ R_delta
```

### 5. 权重量化（GPTQ）

```python
函数 QuantizeWeightsGPTQ(model, calibration_data, n_bits=4):
    """使用GPTQ算法量化权重"""
    
    for layer in model.layers:
        # 1. 收集激活统计
        H = zeros(d_in, d_in)  # Hessian矩阵
        
        for batch in calibration_data:
            inp = layer.input(batch)
            H += inp.T @ inp / n_samples
        
        # 2. Cholesky分解
        H = H + λI  # 添加阻尼
        L = Cholesky(H)
        H_inv = inverse(L.T) @ inverse(L)
        
        # 3. 逐列量化
        W = layer.weight
        Q = zeros_like(W)
        
        for i in range(d_in):
            # 量化第i列
            w_i = W[:, i]
            q_i = Quantize(w_i, n_bits)
            Q[:, i] = q_i
            
            # 误差补偿
            err = (w_i - q_i) / H_inv[i, i]
            W[:, i+1:] -= err @ H_inv[i, i+1:]
        
        layer.weight = Q
```

### 6. 激活量化配置

```python
函数 ConfigureActivationQuantization(model, args):
    """配置激活值量化"""
    
    for name, layer in model.named_modules():
        if isinstance(layer, Linear):
            # 包装为量化层
            wrapped = ActQuantWrapper(layer)
            
            # 确定量化位数
            if 'k_proj' in name:
                bits = args.k_bits
                asym = args.k_asym
            elif 'v_proj' in name:
                bits = args.v_bits
                asym = args.v_asym
            else:
                bits = args.a_bits
                asym = args.a_asym
            
            # 配置量化器
            wrapped.input_quantizer.configure(
                bits=bits,
                symmetric=not asym,
                per_token=True,
                clip_ratio=args.clip_ratio
            )
            
            # 特殊处理down_proj（Hadamard变换）
            if 'down_proj' in name:
                had_K, K = get_hadamard_params(layer.in_features)
                wrapped.online_hadamard = True
                wrapped.had_K = had_K
                wrapped.K = K
```

### 7. 完整推理流程

```python
函数 QuantizedInference(model, input_ids, R):
    """量化模型的推理流程"""
    
    # 1. 嵌入层（已旋转）
    x = embedding(input_ids) @ R
    
    for layer in model.layers:
        # 2. LayerNorm（已融合，恒等变换）
        x_norm = x  # LayerNorm权重=1
        
        # 3. 注意力机制
        # Q, K, V投影（权重已旋转）
        q = (x_norm @ W_q_rotated)
        k = (x_norm @ W_k_rotated)
        v = (x_norm @ W_v_rotated)
        
        # 应用RoPE
        q, k = apply_rotary_embedding(q, k)
        
        # 注意力计算（带KV量化）
        attn = softmax(q @ k.T / sqrt(d))
        out = attn @ v
        
        # 输出投影（权重已逆旋转）
        out = out @ W_o_rotated
        
        # 残差连接
        x = x + out
        
        # 4. FFN
        x_norm = x  # Post LayerNorm（已融合）
        
        # Gate和Up投影
        gate = activation(x_norm @ W_gate_rotated)
        up = x_norm @ W_up_rotated
        
        # Down投影（带Hadamard变换）
        hidden = gate * up
        hidden_had = hadamard_transform(hidden)
        out = hidden_had @ W_down_rotated
        
        # 残差连接
        x = x + out
    
    # 5. 最终输出（逆旋转）
    x = x @ R.T
    logits = x @ W_lm_head
    
    return logits
```

### 8. 评估流程

```python
函数 Evaluate(model, test_data):
    """评估量化模型"""
    
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in test_data:
            # 前向传播
            logits = model(batch.input_ids)
            
            # 计算损失
            loss = CrossEntropy(logits[:-1], batch.labels[1:])
            
            total_loss += loss * batch.size
            total_tokens += batch.size
    
    # 计算困惑度
    avg_loss = total_loss / total_tokens
    perplexity = exp(avg_loss)
    
    return perplexity
```

## 关键优化技巧

### 1. 内存优化

```python
# 分块处理大矩阵
def process_in_chunks(data, chunk_size=1000):
    results = []
    for i in range(0, len(data), chunk_size):
        chunk = data[i:i+chunk_size]
        result = process(chunk)
        results.append(result)
        
        # 及时清理
        del chunk
        torch.cuda.empty_cache()
    
    return concatenate(results)
```

### 2. 计算优化

```python
# 使用快速Hadamard变换
def fast_hadamard_transform(x):
    n = x.shape[-1]
    if is_power_of_2(n):
        # O(n log n)快速算法
        return fast_hadamard_cuda(x)
    else:
        # 分块处理非2的幂
        return hybrid_hadamard(x)
```

### 3. 数值稳定性

```python
# 添加阻尼避免奇异
def stable_inverse(H, damping=0.01):
    diag_mean = torch.mean(torch.diag(H))
    H_damped = H + damping * diag_mean * I
    return torch.linalg.inv(H_damped)
```

## 参数配置示例

```yaml
# 配置文件: dfrot_config.yaml

model:
  name: "meta-llama/Meta-Llama-3-8B"
  
quantization:
  w_bits: 4
  a_bits: 4
  k_bits: 4
  v_bits: 4
  
optimization:
  rotate_mode: "hadamard"
  alpha: 100  # γ参数
  iterations: 100
  
calibration:
  dataset: "wikitext"
  n_samples: 1
  seq_length: 2048
  
gptq:
  n_samples: 128
  block_size: 128
  percdamp: 0.01
  
evaluation:
  tasks: ["wikitext2", "lambada", "hellaswag"]
  batch_size: 1
```

## 总结

DFRot算法通过以下关键创新实现了高质量的4-bit量化：

1. **识别并特殊处理Massive Activation**
2. **使用加权损失函数进行长尾优化**
3. **交替优化旋转矩阵和量化参数**
4. **结合Procrustes算法求解最优旋转**

整个算法流程清晰，实现高效，仅需单个校准样本即可获得显著改进。