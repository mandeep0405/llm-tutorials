"""
Gated Attention Implementation

This module implements gated attention mechanism as described in:
Qiu, Z., Wang, Z., Zheng, B., et al. (2025).
"Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free"

Key innovations:
1. Breaks low-rank bottleneck through non-linearity
2. Eliminates attention sinks via sparse, query-dependent gating
3. Improves training stability through controlled activations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class StandardAttentionHead(nn.Module):
    """
    Standard single-head scaled dot-product attention.

    This serves as a baseline for comparison with gated attention.
    Suffers from:
    - Low-rank bottleneck: W_V @ W_O can be merged, limiting expressiveness
    - Attention sink: Excess attention dumped on early tokens (especially BOS)
    """

    def __init__(self, d_model, d_k):
        """
        Args:
            d_model: Model dimension (e.g., 2048)
            d_k: Head dimension (e.g., 64)
        """
        super().__init__()
        self.d_k = d_k
        self.W_q = nn.Linear(d_model, d_k, bias=False)
        self.W_k = nn.Linear(d_model, d_k, bias=False)
        self.W_v = nn.Linear(d_model, d_k, bias=False)

    def forward(self, x, mask=None, return_attention_weights=False):
        """
        Args:
            x: Input tensor (batch, seq_len, d_model)
            mask: Optional attention mask (batch, seq_len, seq_len)
            return_attention_weights: If True, return attention weights

        Returns:
            attention_output: (batch, seq_len, d_k)
            attention_weights: (batch, seq_len, seq_len) if return_attention_weights=True
        """
        # Standard QKV projections
        Q = self.W_q(x)  # (batch, seq_len, d_k)
        K = self.W_k(x)  # (batch, seq_len, d_k)
        V = self.W_v(x)  # (batch, seq_len, d_k)

        # Scaled dot-product attention
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (batch, seq_len, seq_len)

        # Apply mask if provided (for causal attention)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # Softmax attention weights
        attn_weights = F.softmax(scores, dim=-1)  # (batch, seq_len, seq_len)

        # Weighted sum of values
        attn_output = attn_weights @ V  # (batch, seq_len, d_k)

        if return_attention_weights:
            return attn_output, attn_weights
        return attn_output


class GatedAttentionHead(nn.Module):
    """
    Gated single-head attention with query-dependent filtering.

    Adds a learnable sigmoid gate after SDPA:
        gate_scores = sigmoid(X @ W_gate)
        gated_output = attn_output ⊙ gate_scores

    Benefits:
    1. Non-linearity breaks low-rank bottleneck
       - Cannot be simplified to: attn_weights @ W_merged
       - Effective rank no longer limited to d_k

    2. Sparse, query-dependent gating eliminates attention sinks
       - Gates typically sparse (mean ~0.1-0.2)
       - Different queries → different gates → different subspaces

    3. Reduced activations improve training stability
       - ~50% reduction in activation magnitudes
       - Allows higher learning rates, larger batches
    """

    def __init__(self, d_model, d_k):
        """
        Args:
            d_model: Model dimension (e.g., 2048)
            d_k: Head dimension (e.g., 64)
        """
        super().__init__()
        self.d_k = d_k
        self.W_q = nn.Linear(d_model, d_k, bias=False)
        self.W_k = nn.Linear(d_model, d_k, bias=False)
        self.W_v = nn.Linear(d_model, d_k, bias=False)

        # Gate parameters (head-specific)
        # This is the key addition!
        self.W_gate = nn.Linear(d_model, d_k, bias=False)

    def forward(self, x, mask=None, return_attention_weights=False, return_gate_scores=False):
        """
        Args:
            x: Input tensor (batch, seq_len, d_model)
            mask: Optional attention mask (batch, seq_len, seq_len)
            return_attention_weights: If True, return attention weights
            return_gate_scores: If True, return gate scores

        Returns:
            gated_output: (batch, seq_len, d_k)
            attention_weights: (batch, seq_len, seq_len) if return_attention_weights=True
            gate_scores: (batch, seq_len, d_k) if return_gate_scores=True
        """
        # Standard QKV projections
        Q = self.W_q(x)  # (batch, seq_len, d_k)
        K = self.W_k(x)  # (batch, seq_len, d_k)
        V = self.W_v(x)  # (batch, seq_len, d_k)

        # Scaled dot-product attention
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (batch, seq_len, seq_len)

        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # Softmax attention weights
        attn_weights = F.softmax(scores, dim=-1)  # (batch, seq_len, seq_len)

        # Weighted sum of values
        attn_output = attn_weights @ V  # (batch, seq_len, d_k)

        # === GATING MECHANISM ===
        # Compute gate logits from current token's representation
        # Key: Uses X (input), not V (values) - makes it query-dependent!
        gate_logits = self.W_gate(x)  # (batch, seq_len, d_k)
        gate_scores = torch.sigmoid(gate_logits)  # (batch, seq_len, d_k)

        # Element-wise multiplication: filter attention output
        gated_output = attn_output * gate_scores  # (batch, seq_len, d_k)

        # Collect returns
        returns = [gated_output]
        if return_attention_weights:
            returns.append(attn_weights)
        if return_gate_scores:
            returns.append(gate_scores)

        if len(returns) == 1:
            return returns[0]
        return tuple(returns)


class MultiHeadStandardAttention(nn.Module):
    """Multi-head version of standard attention."""

    def __init__(self, d_model, num_heads):
        """
        Args:
            d_model: Model dimension (must be divisible by num_heads)
            num_heads: Number of attention heads
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Create multiple attention heads
        self.heads = nn.ModuleList([
            StandardAttentionHead(d_model, self.d_k)
            for _ in range(num_heads)
        ])

        # Output projection
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        """
        Args:
            x: Input tensor (batch, seq_len, d_model)
            mask: Optional attention mask

        Returns:
            output: (batch, seq_len, d_model)
        """
        # Process each head
        head_outputs = [head(x, mask) for head in self.heads]

        # Concatenate heads: (batch, seq_len, num_heads * d_k) = (batch, seq_len, d_model)
        concat_output = torch.cat(head_outputs, dim=-1)

        # Output projection
        output = self.W_o(concat_output)

        return output


class MultiHeadGatedAttention(nn.Module):
    """Multi-head version of gated attention."""

    def __init__(self, d_model, num_heads):
        """
        Args:
            d_model: Model dimension (must be divisible by num_heads)
            num_heads: Number of attention heads
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Create multiple gated attention heads
        self.heads = nn.ModuleList([
            GatedAttentionHead(d_model, self.d_k)
            for _ in range(num_heads)
        ])

        # Output projection
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None, return_gate_stats=False):
        """
        Args:
            x: Input tensor (batch, seq_len, d_model)
            mask: Optional attention mask
            return_gate_stats: If True, return gate statistics

        Returns:
            output: (batch, seq_len, d_model)
            gate_stats: dict with gate statistics if return_gate_stats=True
        """
        # Process each head
        if return_gate_stats:
            head_outputs = []
            gate_scores_list = []
            for head in self.heads:
                head_out, gate_scores = head(x, mask, return_gate_scores=True)
                head_outputs.append(head_out)
                gate_scores_list.append(gate_scores)
        else:
            head_outputs = [head(x, mask) for head in self.heads]

        # Concatenate heads
        concat_output = torch.cat(head_outputs, dim=-1)

        # Output projection
        output = self.W_o(concat_output)

        if return_gate_stats:
            # Compute statistics across all heads
            all_gates = torch.stack(gate_scores_list, dim=0)  # (num_heads, batch, seq_len, d_k)
            gate_stats = {
                'mean': all_gates.mean().item(),
                'std': all_gates.std().item(),
                'min': all_gates.min().item(),
                'max': all_gates.max().item(),
                'median': all_gates.median().item(),
                'sparsity': (all_gates < 0.1).float().mean().item()  # Fraction < 0.1
            }
            return output, gate_stats

        return output


def create_causal_mask(seq_len, device='cpu'):
    """
    Create a causal attention mask (lower triangular).

    Args:
        seq_len: Sequence length
        device: Device to create mask on

    Returns:
        mask: (seq_len, seq_len) boolean mask
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask
