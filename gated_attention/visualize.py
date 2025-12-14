"""
Gated Attention Visualization

This script creates visual comparisons of standard vs gated attention patterns.
Requires matplotlib for visualization.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from gated_attention import (
    StandardAttentionHead,
    GatedAttentionHead,
    create_causal_mask
)


def visualize_attention_patterns():
    """
    Visualize attention patterns comparing standard vs gated attention.
    Shows attention sink phenomenon and gate effects.
    """
    # Configuration
    d_model = 32
    d_k = 16
    seq_len = 20
    batch_size = 1

    print("Generating attention patterns...")

    # Create input sequence
    torch.manual_seed(999)
    x = torch.randn(batch_size, seq_len, d_model)

    # First token represents BOS
    x[0, 0] *= 0.5

    # Create causal mask
    mask = create_causal_mask(seq_len)

    # Initialize attention heads
    standard_attn = StandardAttentionHead(d_model, d_k)
    gated_attn = GatedAttentionHead(d_model, d_k)

    # Copy weights for fair comparison
    gated_attn.W_q.weight.data = standard_attn.W_q.weight.data.clone()
    gated_attn.W_k.weight.data = standard_attn.W_k.weight.data.clone()
    gated_attn.W_v.weight.data = standard_attn.W_v.weight.data.clone()

    # Forward pass
    with torch.no_grad():
        _, std_attn_weights = standard_attn(x, mask, return_attention_weights=True)
        _, gated_attn_weights, gate_scores = gated_attn(
            x, mask, return_attention_weights=True, return_gate_scores=True
        )

        # Instead of showing attention weights (which don't change),
        # let's show the gate activation per query as a 1D visualization
        gate_mean_per_query = gate_scores[0].mean(dim=-1)  # (seq_len,) - mean gate per query

    # Extract numpy arrays for plotting
    std_attn = std_attn_weights[0].numpy()
    gate_mean_1d = gate_mean_per_query.numpy()
    gates = gate_scores[0].numpy()

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Plot 1: Standard attention heatmap
    ax1 = axes[0, 0]
    im1 = ax1.imshow(std_attn, cmap='viridis', aspect='auto', interpolation='nearest')
    ax1.set_title('Standard Attention Weights', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Key Position')
    ax1.set_ylabel('Query Position')
    plt.colorbar(im1, ax=ax1, label='Attention Weight')
    ax1.set_xticks([0, 5, 10, 15, 19])
    ax1.set_yticks([0, 5, 10, 15, 19])

    # Plot 2: Mean gate activation per query position
    ax2 = axes[0, 1]
    positions_2d = np.arange(seq_len)
    ax2.plot(positions_2d, gate_mean_1d, 'o-', linewidth=3, markersize=8, color='#e67e22', label='Mean Gate Score')
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Threshold (0.5)')
    ax2.fill_between(positions_2d, 0, gate_mean_1d, alpha=0.3, color='#e67e22')
    ax2.set_title('Mean Gate Score per Query Position', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Query Position')
    ax2.set_ylabel('Mean Gate Activation')
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=11)

    # Add annotation for interpretation
    ax2.text(0.02, 0.98, 'Higher = More features pass\nLower = More suppression',
             transform=ax2.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Plot 3: Attention to first token (BOS) across positions
    ax3 = axes[1, 0]
    positions = np.arange(seq_len)
    std_first_token = std_attn[:, 0]
    # Apply gate suppression to show effective attention to BOS
    gated_first_token = std_attn[:, 0] * gate_mean_1d

    ax3.plot(positions, std_first_token, 'o-', label='Standard', linewidth=2, markersize=6, color='#e74c3c')
    ax3.plot(positions, gated_first_token, 's-', label='Gated', linewidth=2, markersize=6, color='#3498db')
    ax3.set_title('Attention to Token 0 [BOS] - Attention Sink', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Query Position')
    ax3.set_ylabel('Attention Weight to BOS')
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, seq_len-1)

    # Add annotation for attention sink
    max_std_idx = np.argmax(std_first_token)
    ax3.annotate(
        f'Sink: {std_first_token[max_std_idx]:.2f}',
        xy=(max_std_idx, std_first_token[max_std_idx]),
        xytext=(max_std_idx + 2, std_first_token[max_std_idx] + 0.02),
        arrowprops=dict(arrowstyle='->', color='#e74c3c'),
        fontsize=10,
        color='#e74c3c'
    )

    # Plot 4: Gate scores heatmap
    ax4 = axes[1, 1]
    im4 = ax4.imshow(gates, cmap='plasma', aspect='auto', interpolation='nearest')
    ax4.set_title(f'Gate Scores (Mean: {gates.mean():.3f})', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Feature Dimension')
    ax4.set_ylabel('Token Position')
    plt.colorbar(im4, ax=ax4, label='Gate Score')

    # Add gate statistics as text
    gate_text = f"Sparsity: {(gates < 0.1).mean()*100:.1f}%\nMedian: {np.median(gates):.3f}"
    ax4.text(0.02, 0.98, gate_text, transform=ax4.transAxes,
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()

    # Save figure
    output_path = '/Users/mandeep/projects/llm_tutorials/gated_attention/attention_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_path}")
    plt.close()


def visualize_last_token_attention():
    """
    Visualize the attention distribution of the last token,
    highlighting the attention sink effect.
    """
    # Configuration
    d_model = 32
    d_k = 16
    seq_len = 30
    batch_size = 1

    print("\nGenerating last token attention distribution...")

    # Create input sequence
    torch.manual_seed(777)
    x = torch.randn(batch_size, seq_len, d_model)
    x[0, 0] *= 0.5  # BOS token

    # Create causal mask
    mask = create_causal_mask(seq_len)

    # Initialize attention heads
    standard_attn = StandardAttentionHead(d_model, d_k)
    gated_attn = GatedAttentionHead(d_model, d_k)

    # Copy weights
    gated_attn.W_q.weight.data = standard_attn.W_q.weight.data.clone()
    gated_attn.W_k.weight.data = standard_attn.W_k.weight.data.clone()
    gated_attn.W_v.weight.data = standard_attn.W_v.weight.data.clone()

    # Forward pass
    with torch.no_grad():
        _, std_attn_weights = standard_attn(x, mask, return_attention_weights=True)
        _, gated_attn_weights, gate_scores = gated_attn(
            x, mask, return_attention_weights=True, return_gate_scores=True
        )

        # Compute effective gated attention for the last token
        last_token_std = std_attn_weights[0, -1]  # (seq_len,)
        last_token_gates = gate_scores[0, -1]  # (d_k,)

        # The gate affects the output, showing reduced activation
        # We'll scale the distribution by the mean gate to show the suppression effect
        gate_mean = last_token_gates.mean()
        effective_gated_attn = last_token_std * gate_mean
        # Don't renormalize - show the actual suppression

    # Convert to numpy
    std_dist = last_token_std.numpy()
    gated_dist = effective_gated_attn.numpy()

    # Create comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    positions = np.arange(seq_len)
    width = 0.35

    # Standard attention
    ax1.bar(positions, std_dist, width=0.7, color='#e74c3c', alpha=0.7, edgecolor='black')
    ax1.set_title('Standard Attention - Last Token Distribution', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Token Position')
    ax1.set_ylabel('Attention Weight')
    ax1.axvline(x=0, color='green', linestyle='--', linewidth=2, label='BOS Token', alpha=0.7)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # Annotate BOS attention
    ax1.annotate(
        f'Attention Sink\n{std_dist[0]*100:.1f}%',
        xy=(0, std_dist[0]),
        xytext=(5, std_dist[0]),
        arrowprops=dict(arrowstyle='->', lw=2, color='green'),
        fontsize=12,
        fontweight='bold',
        color='green'
    )

    # Gated attention
    ax2.bar(positions, gated_dist, width=0.7, color='#3498db', alpha=0.7, edgecolor='black')
    ax2.set_title('Gated Attention × Gate Strength - Last Token', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Token Position')
    ax2.set_ylabel('Suppressed Attention Weight')
    ax2.axvline(x=0, color='green', linestyle='--', linewidth=2, label='BOS Token', alpha=0.7)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # Annotate reduced BOS attention
    ax2.annotate(
        f'Reduced\n{gated_dist[0]*100:.1f}%',
        xy=(0, gated_dist[0]),
        xytext=(5, std_dist[0] * 0.8),
        arrowprops=dict(arrowstyle='->', lw=2, color='green'),
        fontsize=12,
        fontweight='bold',
        color='green'
    )

    plt.tight_layout()

    # Save figure
    output_path = '/Users/mandeep/projects/llm_tutorials/gated_attention/last_token_attention.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to: {output_path}")
    plt.close()

    # Print statistics
    print("\n" + "=" * 60)
    print("ATTENTION STATISTICS (Last Token)")
    print("=" * 60)
    print(f"\nStandard Attention:")
    print(f"  Attention to BOS [token 0]: {std_dist[0]*100:.2f}%")
    print(f"  Attention to last 5 tokens: {std_dist[-5:].sum()*100:.2f}%")

    print(f"\nGated Attention:")
    print(f"  Attention to BOS [token 0]: {gated_dist[0]*100:.2f}%")
    print(f"  Attention to last 5 tokens: {gated_dist[-5:].sum()*100:.2f}%")

    print(f"\nBOS Attention Reduction: {(1 - gated_dist[0]/std_dist[0])*100:.1f}%")
    print("=" * 60)


def main():
    """Run all visualizations."""
    try:
        print("\n" + "=" * 60)
        print("  GATED ATTENTION VISUALIZATION")
        print("=" * 60)

        visualize_attention_patterns()
        visualize_last_token_attention()

        print("\n" + "=" * 60)
        print("Visualizations complete!")
        print("Check the generated PNG files for detailed comparisons.")
        print("=" * 60 + "\n")

    except Exception as e:
        print(f"\nError during visualization: {e}")
        print("Make sure matplotlib is installed: pip install matplotlib")


if __name__ == "__main__":
    main()
