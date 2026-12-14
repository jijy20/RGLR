from transformers import CLIPVisionModel, CLIPProcessor, SiglipVisionModel
import torch
import torch.nn as nn
from .latent_compressor import LearnableLatentCompressor
from .fixed_query_compressor import FixedQueryCompressor


class QwenLatentExtractor(nn.Module):
    """
    GT latent-token generator that lives in the SAME visual space as the LLM's
    image tokens, by reusing the (frozen) Qwen2.5-VL visual encoder and then
    compressing to a FIXED number of latent tokens via FixedQueryCompressor.

    The Qwen visual encoder is NOT registered as a submodule (stored in a list)
    so it is not duplicated in this module's state_dict; only the compressor is
    trainable here.

    Usage (in trainer/forward):
        ext = QwenLatentExtractor(model.visual, latent_token_num, hidden, merge_size)
        e_gt = ext(latent_pixel_values, latent_image_grid_thw)   # [B, N, D]
    """

    def __init__(self, qwen_visual, latent_token_num, llm_hidden_dim,
                 merge_size=2, n_heads=16, n_layers=2, torch_dtype=None):
        super().__init__()
        # store encoder reference WITHOUT registering it as a submodule
        self._visual_ref = [qwen_visual]
        self.merge_size = merge_size
        self.latent_token_num = latent_token_num
        self.compressor = FixedQueryCompressor(
            d_model=llm_hidden_dim,
            n_queries=latent_token_num,
            n_heads=n_heads,
            n_layers=n_layers,
            torch_dtype=torch_dtype,
        )

    @property
    def visual(self):
        return self._visual_ref[0]

    @torch.no_grad()
    def _encode(self, pixel_values, grid_thw):
        visual = self.visual
        pixel_values = pixel_values.type(visual.dtype)
        # Qwen visual returns packed merged tokens: [sum_i P_i, D]
        return visual(pixel_values, grid_thw=grid_thw)

    def _split_pad(self, feats, grid_thw):
        # per-image merged token count = prod(grid_thw[i]) / merge^2
        sizes = (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
                 // (self.merge_size ** 2)).tolist()
        chunks = list(torch.split(feats, sizes, dim=0))  # list of [P_i, D]
        B = len(sizes)
        D = feats.size(-1)
        P_max = max(sizes) if B > 0 else 1
        padded = feats.new_zeros(B, P_max, D)
        mask = torch.ones(B, P_max, dtype=torch.bool, device=feats.device)
        for i, c in enumerate(chunks):
            n = c.size(0)
            padded[i, :n] = c
            mask[i, :n] = False
        return padded, mask

    def forward(self, pixel_values, grid_thw):
        """
        Args:
            pixel_values: Qwen-processed latent image patches (packed).
            grid_thw: [num_images, 3] grid sizes for each latent image.
        Returns:
            e_gt: [num_images, latent_token_num, llm_hidden_dim]
        """
        feats = self._encode(pixel_values, grid_thw)          # [sum P_i, D]
        padded, mask = self._split_pad(feats, grid_thw)       # [B, P_max, D]
        # compressor params follow the encoder dtype
        padded = padded.type(self.compressor.queries.dtype)
        e_gt, _ = self.compressor(padded, mask)               # [B, N, D] (N fixed)
        return e_gt

class LatentExtractor(nn.Module):
    def __init__(self, model_path, latent_token_num, config, torch_dtype, attn_implementation, llm_hidden_dim=2048):
        super().__init__()
        # CLIP frozen
        self.clip_vision = CLIPVisionModel.from_pretrained(
            model_path,
            config=config.vision_config,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
        ).eval()

        for param in self.clip_vision.parameters():
            param.requires_grad = False
        
        self.latent_token_num = latent_token_num

        # Projector trainable
        self.latent_proj = nn.Linear(config.vision_config.hidden_size, llm_hidden_dim, dtype=torch_dtype)

    @torch.no_grad()
    def encode_clip(self, pixel_values):
        """
        Only return CLIP output's patch tokens, w/o CLS token
        """
        # outputs = self.clip_vision(pixel_values, output_hidden_states=True).hidden_states[-2]

        # return outputs[:,1:,:]

        outputs = self.clip_vision(pixel_values)
        if self.latent_token_num == 1:
            return outputs.last_hidden_state[:, :1, :]
        return outputs.last_hidden_state[:, 1:, :]  # [B, num_patches, hidden_dim]

    def forward(self, pixel_values, n_latent_tokens=576):
        """
        pixel_values: [B, 3, H, W] PIL->tensor
        n_latent_tokens: map to latent token
        """
        clip_tokens = self.encode_clip(pixel_values)  # [B, P, hidden_dim]
        
        latent_tokens = self.latent_proj(clip_tokens)  # [B, P, llm_hidden_dim]

        B, P, D = latent_tokens.shape
      
        return latent_tokens#.view(-1,D)


class LatentExtractor_Siglip(nn.Module):
    def __init__(self, model_path, latent_token_num, config, torch_dtype, attn_implementation, llm_hidden_dim=2048,
                 use_compressor=False, compressor_n_heads=8, compressor_n_layers=2,
                 adaptive_budget=False, max_n_queries=64):
        super().__init__()
        # Siglip frozen
        self.siglip2_vision = SiglipVisionModel.from_pretrained(
            model_path,
            config=config.vision_config,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation).eval()

        for param in self.siglip2_vision.parameters():
            param.requires_grad = False
        
        self.latent_token_num = latent_token_num
        self.use_compressor = use_compressor

        # Projector trainable
        self.latent_proj = nn.Linear(config.vision_config.hidden_size, llm_hidden_dim, dtype=torch_dtype)

        # Learnable cross-attention compressor (replaces average pooling)
        if use_compressor:
            self.compressor = LearnableLatentCompressor(
                patch_dim=config.vision_config.hidden_size,  # compress in SigLIP2 feature space
                n_queries=latent_token_num,
                n_heads=compressor_n_heads,
                n_layers=compressor_n_layers,
                adaptive=adaptive_budget,
                max_n_queries=max_n_queries,
                torch_dtype=torch_dtype,
            )

    @torch.no_grad()
    def vision_encode(self, pixel_values):
        """
        Only return CLIP output's patch tokens, w/o CLS token
        """
        outputs = self.siglip2_vision(pixel_values)

        if self.latent_token_num == 1 and not self.use_compressor:
            return outputs.pooler_output.unsqueeze(1)
   
        return outputs.last_hidden_state  # [B, num_patches, hidden_dim]

    def forward(self, pixel_values, n_latent_tokens=576):
        """
        pixel_values: [B, 3, H, W] PIL->tensor
        n_latent_tokens: target latent token count
        
        Returns:
            latent_tokens: [B, N, llm_hidden_dim] 
                With compressor: N = latent_token_num (or adaptive length)
                Without compressor: N = P (original patch count, compressed later via average pooling)
            budget_info: dict, adaptive length info (only valid when use_compressor + adaptive)
        """
        clip_tokens = self.vision_encode(pixel_values)  # [B, P, hidden_dim]
        
        budget_info = {}
        
        if self.use_compressor:
            # Use learnable cross-attention compressor
            # Compress in SigLIP2 feature space, then project
            compressed_tokens, budget_info = self.compressor(
                clip_tokens, 
                n_target_tokens=self.latent_token_num
            )  # [B, N, hidden_dim]
            
            # Project to LLM hidden dimension
            latent_tokens = self.latent_proj(compressed_tokens)  # [B, N, llm_hidden_dim]
        else:
            # Original approach: project first, compress later via average pooling in forward
            latent_tokens = self.latent_proj(clip_tokens)  # [B, P, llm_hidden_dim]

        return latent_tokens
