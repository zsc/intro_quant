import torch
import torch.nn as nn
import argparse
import numpy as np
from typing import Optional, Dict, List
from rotation_utils import (
    get_orthogonal_matrix, 
    fuse_layernorm_into_linear,
    rotate_embedding,
    rotate_attention_block,
    rotate_mlp_block,
    rotate_linear_layer
)
from quant_utils import (
    ActQuantizer,
    apply_weight_quantization,
    QuantizedLinear
)
from optimize_procrustes import (
    optimize_rotation_matrix,
    save_rotation_matrices,
    load_rotation_matrices
)
from hadamard_utils import HadamardTransform, get_hadamard_params


class DFRotConfig:
    """DFRot配置类"""
    def __init__(self):
        # 模型配置
        self.model_name = "demo_model"
        self.hidden_size = 768
        self.num_layers = 12
        
        # 量化配置
        self.w_bits = 4
        self.a_bits = 4
        self.k_bits = 4
        self.v_bits = 4
        
        # 旋转配置
        self.rotate_mode = "hadamard"  # "random", "hadamard", "procrustes"
        self.rotation_matrix_path = None
        
        # 优化配置
        self.gamma = 100.0  # massive activation权重
        self.iterations = 100
        
        # 其他配置
        self.fp32_had = False
        self.calibration_samples = 1
        self.calibration_seq_len = 2048


class DemoTransformerLayer(nn.Module):
    """演示用的Transformer层"""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        
        # LayerNorm
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        
        # Attention
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        
        # MLP
        self.gate_proj = nn.Linear(hidden_size, hidden_size * 4)
        self.up_proj = nn.Linear(hidden_size, hidden_size * 4)
        self.down_proj = nn.Linear(hidden_size * 4, hidden_size)
        
        self.activation = nn.SiLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention
        residual = x
        x = self.input_layernorm(x)
        
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # 简化的注意力计算
        scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.hidden_size)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = self.o_proj(out)
        
        x = residual + out
        
        # MLP
        residual = x
        x = self.post_attention_layernorm(x)
        
        gate = self.activation(self.gate_proj(x))
        up = self.up_proj(x)
        x = gate * up
        x = self.down_proj(x)
        
        x = residual + x
        
        return x


class DemoModel(nn.Module):
    """演示用的模型"""
    def __init__(self, config: DFRotConfig):
        super().__init__()
        self.config = config
        
        # 嵌入层
        self.embed_tokens = nn.Embedding(32000, config.hidden_size)
        
        # Transformer层
        self.layers = nn.ModuleList([
            DemoTransformerLayer(config.hidden_size) 
            for _ in range(config.num_layers)
        ])
        
        # 输出层
        self.norm = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, 32000)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        
        for layer in self.layers:
            x = layer(x)
        
        x = self.norm(x)
        logits = self.lm_head(x)
        
        return logits


def fuse_model_layernorms(model: DemoModel):
    """融合模型中的LayerNorm"""
    print("Fusing LayerNorms into linear layers...")
    
    for i, layer in enumerate(model.layers):
        # 融合input_layernorm到attention
        fuse_layernorm_into_linear(layer.input_layernorm, layer.q_proj)
        fuse_layernorm_into_linear(layer.input_layernorm, layer.k_proj)
        fuse_layernorm_into_linear(layer.input_layernorm, layer.v_proj)
        
        # 融合post_attention_layernorm到MLP
        fuse_layernorm_into_linear(layer.post_attention_layernorm, layer.gate_proj)
        fuse_layernorm_into_linear(layer.post_attention_layernorm, layer.up_proj)
    
    print("LayerNorm fusion complete")


def rotate_model(model: DemoModel, rotation_matrix: torch.Tensor, 
                use_hadamard_for_mlp: bool = True):
    """对模型应用旋转"""
    print(f"Applying rotation to model (matrix shape: {rotation_matrix.shape})...")
    
    Q = rotation_matrix
    device = next(model.parameters()).device
    Q = Q.to(device)
    
    # 旋转嵌入层
    rotate_embedding(model.embed_tokens, Q)
    
    # 旋转每一层
    for i, layer in enumerate(model.layers):
        # 旋转attention块
        rotate_attention_block(
            layer.q_proj, layer.k_proj, 
            layer.v_proj, layer.o_proj, Q
        )
        
        # 旋转MLP块
        if use_hadamard_for_mlp:
            # 为down_proj准备Hadamard矩阵
            mlp_hidden = layer.down_proj.in_features
            had_transform = HadamardTransform(mlp_hidden)
            had_matrix = had_transform.H if had_transform.H is not None else None
            
            rotate_mlp_block(
                layer.up_proj, layer.gate_proj,
                layer.down_proj, Q, had_matrix
            )
        else:
            rotate_mlp_block(
                layer.up_proj, layer.gate_proj,
                layer.down_proj, Q, None
            )
    
    # 旋转输出层
    rotate_linear_layer(model.lm_head, Q_out=Q)
    
    print("Model rotation complete")


def add_activation_quantization(model: DemoModel, config: DFRotConfig):
    """为模型添加激活值量化"""
    print("Adding activation quantization wrappers...")
    
    # 包装所有线性层
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # 确定量化位数
            if 'k_proj' in name:
                bits = config.k_bits
            elif 'v_proj' in name:
                bits = config.v_bits
            else:
                bits = config.a_bits
            
            # 创建量化包装器
            parent_name = '.'.join(name.split('.')[:-1])
            module_name = name.split('.')[-1]
            parent = model
            for part in parent_name.split('.'):
                if part:
                    parent = getattr(parent, part)
            
            # 替换为量化版本
            quantized = QuantizedLinear(
                module.in_features, 
                module.out_features,
                module.bias is not None,
                config.w_bits,
                bits
            )
            quantized.weight.data = module.weight.data.clone()
            if module.bias is not None:
                quantized.bias.data = module.bias.data.clone()
            
            setattr(parent, module_name, quantized)
    
    print("Activation quantization added")


def generate_calibration_data(model: DemoModel, config: DFRotConfig) -> Dict[int, torch.Tensor]:
    """生成校准数据"""
    print("Generating calibration data...")
    
    device = next(model.parameters()).device
    calibration_data = {}
    
    # 生成随机输入
    batch_size = config.calibration_samples
    seq_len = config.calibration_seq_len
    input_ids = torch.randint(0, 32000, (batch_size, seq_len), device=device)
    
    # 收集每层的激活值
    hooks = []
    activations = {}
    
    def get_activation_hook(layer_idx):
        def hook(module, input, output):
            activations[layer_idx] = input[0].detach().cpu()
        return hook
    
    # 注册钩子
    for i, layer in enumerate(model.layers):
        hook = layer.input_layernorm.register_forward_hook(get_activation_hook(i))
        hooks.append(hook)
    
    # 前向传播
    with torch.no_grad():
        _ = model(input_ids)
    
    # 移除钩子
    for hook in hooks:
        hook.remove()
    
    calibration_data = activations
    print(f"Collected calibration data for {len(calibration_data)} layers")
    
    return calibration_data


def optimize_and_rotate(model: DemoModel, config: DFRotConfig):
    """优化旋转矩阵并应用到模型"""
    
    # Step 1: 融合LayerNorm
    fuse_model_layernorms(model)
    
    # Step 2: 获取或优化旋转矩阵
    if config.rotation_matrix_path:
        # 加载已有的旋转矩阵
        rotation_matrices = load_rotation_matrices(config.rotation_matrix_path)
        rotation_matrix = rotation_matrices.get('main', None)
    else:
        if config.rotate_mode == "procrustes":
            # 生成校准数据并优化
            calibration_data = generate_calibration_data(model, config)
            
            # 合并所有层的数据
            all_data = []
            for layer_data in calibration_data.values():
                all_data.append(layer_data.view(-1, layer_data.shape[-1]))
            all_data = torch.cat(all_data, dim=0)
            
            # 优化旋转矩阵
            rotation_matrix = optimize_rotation_matrix(
                all_data,
                gamma=config.gamma,
                n_bits=config.a_bits,
                iterations=config.iterations,
                init_mode="hadamard",
                verbose=True
            )
            
            # 保存旋转矩阵
            save_rotation_matrices({'main': rotation_matrix}, "rotation_matrix.pt")
        else:
            # 使用随机或Hadamard矩阵
            rotation_matrix = get_orthogonal_matrix(
                config.hidden_size, 
                mode=config.rotate_mode
            )
    
    # Step 3: 应用旋转
    rotate_model(model, rotation_matrix)
    
    # Step 4: 添加量化
    if config.w_bits < 16:
        apply_weight_quantization(model, config.w_bits)
    
    if config.a_bits < 16:
        add_activation_quantization(model, config)
    
    return model


def evaluate_model(model: DemoModel, test_data: Optional[torch.Tensor] = None):
    """评估模型性能"""
    print("\nEvaluating model...")
    
    device = next(model.parameters()).device
    
    if test_data is None:
        # 生成测试数据
        test_data = torch.randint(0, 32000, (1, 128), device=device)
    
    model.eval()
    with torch.no_grad():
        # 前向传播
        logits = model(test_data)
        
        # 计算一些统计信息
        print(f"Output shape: {logits.shape}")
        print(f"Output mean: {logits.mean():.4f}")
        print(f"Output std: {logits.std():.4f}")
        print(f"Output max: {logits.max():.4f}")
        print(f"Output min: {logits.min():.4f}")
    
    return logits


def main():
    parser = argparse.ArgumentParser(description="DFRot - Clean Implementation")
    
    # 模型参数
    parser.add_argument("--hidden_size", type=int, default=768)
    parser.add_argument("--num_layers", type=int, default=12)
    
    # 量化参数
    parser.add_argument("--w_bits", type=int, default=4)
    parser.add_argument("--a_bits", type=int, default=4)
    parser.add_argument("--k_bits", type=int, default=4)
    parser.add_argument("--v_bits", type=int, default=4)
    
    # 旋转参数
    parser.add_argument("--rotate_mode", type=str, default="hadamard",
                       choices=["random", "hadamard", "procrustes"])
    parser.add_argument("--rotation_matrix_path", type=str, default=None)
    
    # 优化参数
    parser.add_argument("--gamma", type=float, default=100.0)
    parser.add_argument("--iterations", type=int, default=100)
    
    # 其他参数
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 创建配置
    config = DFRotConfig()
    config.hidden_size = args.hidden_size
    config.num_layers = args.num_layers
    config.w_bits = args.w_bits
    config.a_bits = args.a_bits
    config.k_bits = args.k_bits
    config.v_bits = args.v_bits
    config.rotate_mode = args.rotate_mode
    config.rotation_matrix_path = args.rotation_matrix_path
    config.gamma = args.gamma
    config.iterations = args.iterations
    
    print("=" * 60)
    print("DFRot - Clean Implementation")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Model: {config.num_layers} layers, hidden_size={config.hidden_size}")
    print(f"  Quantization: W{config.w_bits}A{config.a_bits}KV{config.k_bits}/{config.v_bits}")
    print(f"  Rotation: mode={config.rotate_mode}, gamma={config.gamma}")
    print("=" * 60)
    
    # 创建模型
    device = torch.device(args.device)
    model = DemoModel(config).to(device)
    
    print(f"\nModel created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # 评估原始模型
    print("\n--- Original Model ---")
    orig_output = evaluate_model(model)
    
    # 应用DFRot
    print("\n--- Applying DFRot ---")
    model = optimize_and_rotate(model, config)
    
    # 评估量化模型
    print("\n--- Quantized Model ---")
    quant_output = evaluate_model(model)
    
    # 比较结果
    print("\n--- Comparison ---")
    error = torch.norm(orig_output - quant_output) / torch.norm(orig_output)
    print(f"Relative error: {error:.4f}")
    
    print("\n" + "=" * 60)
    print("DFRot optimization complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()