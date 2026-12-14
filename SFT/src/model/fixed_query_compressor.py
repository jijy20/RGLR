"""
Fixed-Query Cross-Attention Compressor.

Compresses an arbitrary number of patch tokens (P, possibly different per sample)
into a FIXED number of output tokens (N = n_queries), using N learnable query
tokens that cross-attend over the patch tokens.

Key guarantee:
    output token count == number of learnable queries (N), and is INDEPENDENT of
    the input patch count P. This holds even when P differs per sample within a
    batch, by padding the patch dimension and masking padded keys.

This is what lets a Qwen2.5-VL dynamic-resolution image (variable #tokens) be
mapped to exactly `latent_token_num` (e.g. 8) latent tokens.
"""

import torch
import torch.nn as nn


class MaskedCrossAttnLayer(nn.Module):
    """
    A single decoder-style block (Pre-Norm):
        1. Self-Attention among queries
        2. Cross-Attention: queries attend to (padded) key/value patch tokens,
           with `key_padding_mask` to ignore padded positions.
        3. Feed-Forward Network
    Returns the updated queries and the cross-attention weights (for regularization).
    """

    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int,
                 dropout: float = 0.0, torch_dtype=None):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True, dtype=torch_dtype
        )
        self.self_attn_norm = nn.LayerNorm(d_model, dtype=torch_dtype)

        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True, dtype=torch_dtype
        )
        self.cross_attn_norm = nn.LayerNorm(d_model, dtype=torch_dtype)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward, dtype=torch_dtype),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model, dtype=torch_dtype),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(d_model, dtype=torch_dtype)

    def forward(self, queries: torch.Tensor, kv: torch.Tensor,
                key_padding_mask: torch.Tensor = None, need_weights: bool = False):
        """
        Args:
            queries: [B, N, D]
            kv:      [B, P, D] (padded patch tokens)
            key_padding_mask: [B, P] bool, True == padded (ignored). Optional.
            need_weights: if True, also return cross-attention weights. NOTE:
                setting this True forces the slow, memory-heavy math path of
                nn.MultiheadAttention (materializes [H, N, P]); keep False unless
                the weights are actually consumed (e.g. attention regularization).
        Returns:
            queries: [B, N, D]
            attn:    [B, N, P] cross-attention weights (None when need_weights=False)
        """
        # 1. Self-Attention (Pre-Norm) -- weights never needed
        residual = queries
        q = self.self_attn_norm(queries)
        q, _ = self.self_attn(q, q, q, need_weights=False)
        queries = residual + q

        # 2. Cross-Attention (Pre-Norm)
        residual = queries
        q = self.cross_attn_norm(queries)
        q, attn = self.cross_attn(
            q, kv, kv,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=need_weights,
        )
        queries = residual + q

        # 3. FFN (Pre-Norm)
        residual = queries
        q = self.ffn_norm(queries)
        q = self.ffn(q)
        queries = residual + q

        return queries, attn


class FixedQueryCompressor(nn.Module):
    """
    Compresses [B, P, D] patch tokens -> [B, N, D] with N = n_queries (fixed).

    N learnable query tokens cross-attend over the patch tokens. The output count
    equals the query count regardless of P (handles variable P via key_padding_mask).
    """

    def __init__(self, d_model: int, n_queries: int = 8, n_heads: int = 16,
                 n_layers: int = 2, dropout: float = 0.0, torch_dtype=None):
        super().__init__()
        self.n_queries = n_queries
        self.queries = nn.Parameter(
            torch.randn(n_queries, d_model, dtype=torch_dtype) * 0.02
        )
        self.layers = nn.ModuleList([
            MaskedCrossAttnLayer(d_model, n_heads, d_model * 4, dropout, torch_dtype)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model, dtype=torch_dtype)

    def forward(self, kv: torch.Tensor, key_padding_mask: torch.Tensor = None,
                need_weights: bool = False):
        """
        Args:
            kv: [B, P, D] patch tokens (padded across batch).
            key_padding_mask: [B, P] bool, True == padded position (ignored).
            need_weights: return per-layer cross-attention weights (memory-heavy).
        Returns:
            compressed: [B, N, D]  (N == self.n_queries, fixed)
            attns: list of [B, N, P] (or None) cross-attention weights per layer
        """
        B = kv.size(0)
        q = self.queries.unsqueeze(0).expand(B, -1, -1).contiguous()  # [B, N, D]
        attns = []
        for layer in self.layers:
            q, attn = layer(q, kv, key_padding_mask, need_weights=need_weights)
            attns.append(attn)
        return self.final_norm(q), attns
