# Gated Attention Implementation

This repository contains a clean PyTorch implementation of **Gated Attention** as described in:

> Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free (https://arxiv.org/abs/2505.06708).

## What is Gated Attention?

Gated attention solves three fundamental problems with standard transformer attention:

1. **Low-Rank Bottleneck**: Standard attention collapses to a low-rank transformation (rank ≤ d_k), limiting expressiveness
2. **Attention Sink**: Excess attention gets dumped on early tokens (especially BOS), wasting capacity
3. **Training Instability**: Large activations cause numerical issues in mixed-precision training

### The Solution

Add a simple sigmoid gate after attention computation:

```python
gate_scores = sigmoid(X @ W_gate)
gated_output = attention_output ⊙ gate_scores
```

This introduces:
- **Non-linearity** → breaks low-rank bottleneck
- **Sparse filtering** → eliminates attention sinks (gates mean ~0.1-0.2)
- **Reduced activations** → improves training stability

## Repository Structure

```
gated_attention/
├── __init__.py                              # Package initialization
├── gated_attention.py                        # Core implementation
├── example.py                                # Demonstration examples
├── visualize.py                              # Attention pattern visualization
├── README.md                                 # This file
└── docs/
    └── gated_attention_technical_blog.md    # Detailed technical explanation
```

## Installation

### Requirements

```bash
pip install torch numpy matplotlib
```

Or using requirements:

```bash
# Create requirements.txt
echo "torch>=2.0.0" > requirements.txt
echo "numpy>=1.24.0" >> requirements.txt
echo "matplotlib>=3.7.0" >> requirements.txt

# Install
pip install -r requirements.txt
```

## Usage

### 1. Run the Examples

The example script demonstrates three key benefits:

```bash
python example.py
```

**Output includes:**
- Example 1: Single-head comparison showing gate mechanism
- Example 2: Attention sink elimination on longer sequences
- Example 3: Training stability via activation reduction

### 2. Generate Visualizations

Create visual comparisons of attention patterns:

```bash
python visualize.py
```

**Generated visualizations:**
- `attention_comparison.png`: 4-panel comparison of standard vs gated attention
- `last_token_attention.png`: Attention sink demonstration

### 3. Use in Your Own Code

```python
from gated_attention import GatedAttentionHead, MultiHeadGatedAttention

# Single-head gated attention
d_model = 512
d_k = 64
gated_head = GatedAttentionHead(d_model, d_k)

# Forward pass
x = torch.randn(batch_size, seq_len, d_model)
output = gated_head(x)

# Multi-head gated attention
num_heads = 8
gated_mha = MultiHeadGatedAttention(d_model, num_heads)
output = gated_mha(x)

# With gate statistics
output, gate_stats = gated_mha(x, return_gate_stats=True)
print(f"Mean gate score: {gate_stats['mean']:.4f}")
print(f"Gate sparsity: {gate_stats['sparsity']*100:.1f}%")
```

## Key Implementation Details

### StandardAttentionHead

Baseline scaled dot-product attention:

```python
Q, K, V = W_q(x), W_k(x), W_v(x)
scores = (Q @ K.T) / sqrt(d_k)
attn_weights = softmax(scores)
output = attn_weights @ V
```

**Problems:**
- V @ W_o collapses to low-rank matrix
- Attention sinks waste capacity
- Large activations

### GatedAttentionHead

Adds query-dependent gating:

```python
Q, K, V = W_q(x), W_k(x), W_v(x)
scores = (Q @ K.T) / sqrt(d_k)
attn_weights = softmax(scores)
attn_output = attn_weights @ V

# === Gating ===
gate_logits = W_gate(x)  # Uses input X, not V
gate_scores = sigmoid(gate_logits)
gated_output = attn_output * gate_scores
```

