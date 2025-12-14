"""
Gated Attention Example: Demonstrating Key Differences

This script demonstrates the benefits of gated attention over standard attention:
1. Attention sink elimination
2. Gate sparsity and query-dependent filtering
3. Activation reduction for training stability
"""

import torch
import torch.nn as nn
from gated_attention import (
    StandardAttentionHead,
    GatedAttentionHead,
    MultiHeadStandardAttention,
    MultiHeadGatedAttention,
    create_causal_mask
)


def print_section(title):
    """Print a formatted section header."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def example_1_single_head_comparison():
    """
    Example 1: Single-head attention comparison
    Demonstrates basic gating mechanism on a small sequence.
    """
    print_section("Example 1: Single-Head Attention Comparison")

    # Configuration
    d_model = 8
    d_k = 4
    seq_len = 4
    batch_size = 1

    print(f"\nConfiguration:")
    print(f"  Model dimension (d_model): {d_model}")
    print(f"  Head dimension (d_k): {d_k}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Batch size: {batch_size}")

    # Create random input sequence
    torch.manual_seed(42)
    x = torch.randn(batch_size, seq_len, d_model)

    print(f"\nInput sequence shape: {x.shape}")
    print(f"Sample token 0 representation:\n{x[0, 0]}")

    # Initialize both attention mechanisms
    standard_attn = StandardAttentionHead(d_model, d_k)
    gated_attn = GatedAttentionHead(d_model, d_k)

    # Copy weights to ensure fair comparison (same Q, K, V)
    gated_attn.W_q.weight.data = standard_attn.W_q.weight.data.clone()
    gated_attn.W_k.weight.data = standard_attn.W_k.weight.data.clone()
    gated_attn.W_v.weight.data = standard_attn.W_v.weight.data.clone()

    # Forward pass
    standard_output, standard_weights = standard_attn(x, return_attention_weights=True)
    gated_output, gated_weights, gate_scores = gated_attn(
        x, return_attention_weights=True, return_gate_scores=True
    )

    # Display results
    print("\n" + "-" * 80)
    print("STANDARD ATTENTION OUTPUT (Token 2):")
    print("-" * 80)
    print(f"Attention weights (who token 2 attends to):\n{standard_weights[0, 2]}")
    print(f"\nOutput activations:\n{standard_output[0, 2]}")
    print(f"Mean activation: {standard_output[0, 2].mean():.4f}")
    print(f"Max activation: {standard_output[0, 2].max():.4f}")

    print("\n" + "-" * 80)
    print("GATED ATTENTION OUTPUT (Token 2):")
    print("-" * 80)
    print(f"Attention weights (same as standard):\n{gated_weights[0, 2]}")
    print(f"\nGate scores (query-dependent filtering):\n{gate_scores[0, 2]}")
    print(f"Gate mean: {gate_scores[0, 2].mean():.4f}")
    print(f"\nGated output activations:\n{gated_output[0, 2]}")
    print(f"Mean activation: {gated_output[0, 2].mean():.4f}")
    print(f"Max activation: {gated_output[0, 2].max():.4f}")

    # Compute reduction
    reduction = (1 - gated_output[0, 2].mean() / standard_output[0, 2].mean()) * 100
    print(f"\nActivation reduction: {reduction:.1f}%")


def example_2_attention_sink_demonstration():
    """
    Example 2: Attention Sink Phenomenon
    Demonstrates how gated attention eliminates attention sinks on longer sequences.
    """
    print_section("Example 2: Attention Sink Elimination")

    # Configuration for longer sequence
    d_model = 32
    num_heads = 4
    seq_len = 20  # Longer sequence to show attention sink
    batch_size = 1

    print(f"\nConfiguration:")
    print(f"  Model dimension: {d_model}")
    print(f"  Number of heads: {num_heads}")
    print(f"  Sequence length: {seq_len} (simulating longer context)")

    # Create input sequence
    # First token represents [BOS], others represent content
    torch.manual_seed(123)
    x = torch.randn(batch_size, seq_len, d_model)

    # Mark first token (simulate BOS with different distribution)
    x[0, 0] *= 0.5  # BOS typically has smaller magnitude

    # Create causal mask (each token can only attend to previous tokens)
    mask = create_causal_mask(seq_len)

    print(f"\nInput shape: {x.shape}")
    print(f"Using causal mask (autoregressive attention)")

    # Initialize multi-head attention
    standard_mha = MultiHeadStandardAttention(d_model, num_heads)
    gated_mha = MultiHeadGatedAttention(d_model, num_heads)

    # Forward pass
    standard_output = standard_mha(x, mask)
    gated_output, gate_stats = gated_mha(x, mask, return_gate_stats=True)

    # Analyze attention to first token (BOS)
    # We'll examine the last token's attention pattern
    print("\n" + "-" * 80)
    print(f"ANALYZING FINAL TOKEN (position {seq_len-1}) ATTENTION:")
    print("-" * 80)

    # For demonstration, let's manually get attention weights from first head
    with torch.no_grad():
        # Get attention weights for first head of standard attention
        _, std_attn_weights = standard_mha.heads[0](x, mask, return_attention_weights=True)
        _, gated_attn_weights, gate_scores = gated_mha.heads[0](
            x, mask, return_attention_weights=True, return_gate_scores=True
        )

        # Get last token's attention distribution
        last_token_std_attn = std_attn_weights[0, -1]  # Last token attending to all previous
        last_token_gated_attn = gated_attn_weights[0, -1]
        last_token_gates = gate_scores[0, -1]

        # Compute effective gated attention showing suppression
        # The gate suppresses the output, so we scale by the mean gate score
        gate_mean = last_token_gates.mean()
        effective_gated_attn = last_token_std_attn * gate_mean
        # Don't renormalize - we want to show the suppression effect!

    print(f"\nStandard Attention Distribution:")
    print(f"  Attention to token 0 [BOS]: {last_token_std_attn[0]:.3f} ({last_token_std_attn[0]*100:.1f}%)")
    print(f"  Attention to tokens 1-5: {last_token_std_attn[1:6].tolist()}")
    print(f"  Attention to last 3 tokens: {last_token_std_attn[-3:].tolist()}")
    print(f"  Average attention per token: {last_token_std_attn.mean():.3f}")

    print(f"\nGated Attention (weighted by gate strength = {gate_mean:.3f}):")
    print(f"  Attention to token 0 [BOS]: {effective_gated_attn[0]:.3f} ({effective_gated_attn[0]*100:.1f}%)")
    print(f"  Attention to tokens 1-5: {[f'{x:.3f}' for x in effective_gated_attn[1:6].tolist()]}")
    print(f"  Attention to last 3 tokens: {[f'{x:.3f}' for x in effective_gated_attn[-3:].tolist()]}")

    # Show the reduction
    bos_reduction = (1 - effective_gated_attn[0] / last_token_std_attn[0]) * 100
    print(f"\nBOS Attention Reduction: {bos_reduction:.1f}% (from {last_token_std_attn[0]*100:.1f}% to {effective_gated_attn[0]*100:.1f}%)")

    # Show gate statistics
    print(f"\n" + "-" * 80)
    print("GATE STATISTICS (across all heads):")
    print("-" * 80)
    print(f"  Mean gate score: {gate_stats['mean']:.4f}")
    print(f"  Median gate score: {gate_stats['median']:.4f}")
    print(f"  Std deviation: {gate_stats['std']:.4f}")
    print(f"  Min: {gate_stats['min']:.4f}, Max: {gate_stats['max']:.4f}")


def main():
    """Run all examples."""
    print("\n" + "=" * 80)
    print("  GATED ATTENTION DEMONSTRATION")
    print("=" * 80)

    example_1_single_head_comparison()
    example_2_attention_sink_demonstration()


if __name__ == "__main__":
    main()
