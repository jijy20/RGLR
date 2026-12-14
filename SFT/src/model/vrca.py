"""
VRCA: Visual Retrieval Cross-Attention.

Core module of the ViLaR design. Instead of feeding the raw hidden state back as
the next latent token's embedding (HyLaR's hidden-state loop), VRCA uses the
hidden state as a QUERY to retrieve from the ORIGINAL image token cache (K/V),
producing the next latent token's embedding.

Benefits:
  - The output lives in the visual-token embedding space (same space the LLM
    already consumes for image tokens), eliminating the hidden-state / token-emb
    gap of the naive recurrence.
  - Every latent step is explicitly grounded on the original image.
  - The query changes each step, enabling progressive visual refinement.

Helper utilities are provided to build a padded image-token cache (with key
padding mask) from per-sample variable-length image tokens.
"""

import torch
import torch.nn as nn

from .fixed_query_compressor import MaskedCrossAttnLayer


class VRCA(nn.Module):
    """
    hidden (query) -> cross-attend over image_cache (K/V) -> next latent emb.

    Residual is zero-initialized via `out_proj` so that at init the output is
    simply the retrieved (normalized) feature, which keeps early training stable.
    """

    def __init__(self, d_model: int = 3584, n_heads: int = 16, n_layers: int = 2,
                 dropout: float = 0.0, torch_dtype=None):
        super().__init__()
        self.layers = nn.ModuleList([
            MaskedCrossAttnLayer(d_model, n_heads, d_model * 4, dropout, torch_dtype)
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model, dtype=torch_dtype)
        self.out_proj = nn.Linear(d_model, d_model, dtype=torch_dtype)
        # zero-init residual branch
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.gate = nn.Parameter(torch.zeros(1, dtype=torch_dtype))

    def forward(self, h: torch.Tensor, image_cache: torch.Tensor,
                cache_mask: torch.Tensor = None, need_weights: bool = False):
        """
        Args:
            h:           [B, T, D] hidden states at latent positions (queries).
            image_cache: [B, P, D] original image tokens (keys/values, padded).
            cache_mask:  [B, P] bool, True == padded image position (ignored).
            need_weights: return per-layer cross-attention weights. Keep False
                (default) for memory efficiency; True forces the slow math path.
        Returns:
            z:     [B, T, D] retrieved next-latent embeddings.
            attns: list of [B, T, P] (or None) cross-attention weights per layer.
        """
        q = h
        attns = []
        for layer in self.layers:
            q, attn = layer(q, image_cache, cache_mask, need_weights=need_weights)
            attns.append(attn)
        retrieved = self.out_norm(q)
        z = retrieved + torch.tanh(self.gate) * self.out_proj(retrieved)
        return z, attns


def build_image_cache(inputs_embeds: torch.Tensor, input_ids: torch.Tensor,
                      image_token_id: int):
    """
    Build a padded image-token cache from inputs_embeds at image-token positions.

    Args:
        inputs_embeds: [B, S, D]
        input_ids:     [B, S]
        image_token_id: int
    Returns:
        cache: [B, P_max, D] padded image tokens.
        mask:  [B, P_max] bool, True == padded (ignored by attention).
        counts: list[int] number of real image tokens per sample.
    """
    B, S, D = inputs_embeds.shape
    img_pos = (input_ids == image_token_id)  # [B, S]
    counts = img_pos.sum(dim=1).tolist()
    P_max = max(counts) if len(counts) > 0 else 0
    P_max = max(P_max, 1)

    cache = inputs_embeds.new_zeros(B, P_max, D)
    mask = torch.ones(B, P_max, dtype=torch.bool, device=inputs_embeds.device)
    for b in range(B):
        n = counts[b]
        if n > 0:
            cache[b, :n] = inputs_embeds[b][img_pos[b]]
            mask[b, :n] = False
    return cache, mask, counts
