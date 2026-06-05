"""
Multi-head attention and transformer encoder layer (pre-norm variant).

Includes optional KV-cache support for efficient autoregressive inference.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Multi-head attention
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention with optional KV cache.

    Args:
        d_model:   Embedding dimension.
        num_heads: Number of parallel attention heads.
                   ``d_model`` must be divisible by ``num_heads``.
    """

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Learned projections for queries, keys, and values
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)

        # Final output projection
        self.out_projection = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None, past_kv=None):
        """Compute multi-head attention.

        Args:
            q: Query tensor  — (batch, seq_len_q, d_model).
            k: Key tensor    — (batch, seq_len_k, d_model).
            v: Value tensor  — (batch, seq_len_k, d_model).
            mask:    Optional attention mask; positions with 0 are masked out.
            past_kv: Optional tuple ``(prev_k, prev_v)`` from a prior step,
                     each of shape (batch, heads, prev_len, d_k).  When
                     provided, the cached keys/values are prepended to the
                     current ones so only the new token needs to be projected.

        Returns:
            output:     (batch, seq_len_q, d_model)
            current_kv: Tuple ``(k, v)`` to cache for the next step.
        """
        batch_size = q.size(0)

        # Project and reshape: (batch, seq, d_model) → (batch, heads, seq, d_k)
        q = self.linear_q(q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        k = self.linear_k(k).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        v = self.linear_v(v).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Prepend cached keys/values when running with a KV cache
        if past_kv is not None:
            prev_k, prev_v = past_kv
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)

        current_kv = (k, v)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values → concatenate heads → project
        context = (
            torch.matmul(attn_weights, v)   # (batch, heads, seq_q, d_k)
            .transpose(1, 2)                 # (batch, seq_q, heads, d_k)
            .contiguous()
            .view(batch_size, -1, self.d_model)
        )

        output = self.out_projection(context)
        return output, current_kv


# ---------------------------------------------------------------------------
# Transformer encoder layer (pre-norm)
# ---------------------------------------------------------------------------

class TransformerLayer(nn.Module):
    """Single pre-norm transformer encoder block.

    Each sub-layer follows the pattern:
        x = x + Dropout(SubLayer(LayerNorm(x)))

    Args:
        d_model:   Embedding / hidden dimension.
        num_heads: Number of attention heads.
        d_ff:      Inner dimension of the feed-forward network.
        dropout:   Dropout probability.
    """

    def __init__(self, d_model, num_heads, d_ff=2048, dropout=0.1):
        super().__init__()

        self.mha = MultiHeadAttention(d_model, num_heads, dropout=dropout)

        self.feedforward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, past_kv=None):
        """Forward pass.

        Args:
            x:       Input tensor — (batch, seq_len, d_model).
            mask:    Optional attention mask.
            past_kv: Optional KV cache tuple for the attention layer.

        Returns:
            x:          Output tensor — same shape as input.
            current_kv: Updated KV cache tuple.
        """
        # Self-attention sub-layer
        residual = x
        x = self.norm1(x)
        attn_output, current_kv = self.mha(x, x, x, mask=mask, past_kv=past_kv)
        x = residual + self.dropout(attn_output)

        # Feed-forward sub-layer
        residual = x
        x = self.norm2(x)
        x = residual + self.dropout(self.feedforward(x))

        return x, current_kv


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------

def test_model():
    batch_size = 2
    seq_len = 10
    d_model = 512
    num_heads = 8

    x = torch.randn(batch_size, seq_len, d_model)
    model = TransformerLayer(d_model, num_heads, d_ff=2048, dropout=0.1)

    output, kv_cache = model(x)

    assert output.shape == (batch_size, seq_len, d_model), (
        f"Expected {(batch_size, seq_len, d_model)}, got {output.shape}"
    )
    print(f"Success — output shape: {output.shape}")


test_model()