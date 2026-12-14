from dataclasses import dataclass, field
from typing import Optional

from transformers import TrainingArguments as HFTrainingArguments


@dataclass
class ModelArguments:
    model_id: Optional[str] = field(default="Qwen/Qwen2.5-VL-7B-Instruct")
    

@dataclass
class TrainingArguments(HFTrainingArguments):
    model_init_kwargs: Optional[dict] = field(default_factory=dict)
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.999)
    adam_epsilon: float = field(default=1e-8)

    freeze_vision_tower: bool = field(default=False)
    freeze_llm: bool = field(default=False)
    freeze_merger: bool = field(default=False)
    disable_flash_attn2: bool = field(default=False)

    max_seq_length: int = field(
        default=32768, # This is the default value of the qwen2-vl model
        metadata={
            "help":
                "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )

    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    vision_lora: bool = False
    use_dora: bool = False
    lora_rank: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    vision_lr: Optional[float] = None
    merger_lr: Optional[float] = None
    lora_namespan_exclude: str = field(default=None, metadata={"help": "List of namespan to exclude for LoRA"})
    num_lora_modules: int = -1
    # use_liger: bool = True
    run_name: Optional[str] = field(default="vscode debugger", metadata={"help": "Name of the run for logging purposes."})
    
    # Latent-token training parameters
    latent_lr: Optional[float] = None
    latent_encoder: str = field(default="./")
    latent_loss: str = field(default="mse")
    latent_lambda: float = field(default=1e-1)
    
    # Learnable Latent Compressor (Cross-Attention Compressor) parameters
    use_latent_compressor: bool = field(default=False, metadata={"help": "Whether to use a learnable cross-attention compressor instead of average pooling"})
    compressor_n_heads: int = field(default=8, metadata={"help": "Number of attention heads in the compressor"})
    compressor_n_layers: int = field(default=2, metadata={"help": "Number of cross-attention layers in the compressor"})
    adaptive_budget: bool = field(default=False, metadata={"help": "Whether to enable adaptive latent token count"})
    max_n_queries: int = field(default=64, metadata={"help": "Maximum query token count in adaptive mode"})

    # ===================== ViLaR: VRCA (Visual Retrieval Cross-Attention) =====================
    use_vrca: bool = field(default=False, metadata={"help": "Enable VRCA: hidden-state queries retrieve from the original image-token cache to produce the next latent embedding (replaces hidden-state loop)."})
    vrca_n_heads: int = field(default=16, metadata={"help": "Number of attention heads in VRCA."})
    vrca_n_layers: int = field(default=2, metadata={"help": "Number of cross-attention layers in VRCA."})
    vrca_lr: Optional[float] = field(default=None, metadata={"help": "Dedicated learning rate for VRCA parameters (falls back to latent_lr / base lr if None)."})

    # Use Qwen visual encoder + FixedQueryCompressor to build GT latent tokens
    # (unified visual space with the image cache). If False, keep using the
    # SigLIP/CLIP LatentExtractor for GT.
    use_qwen_latent_gt: bool = field(default=False, metadata={"help": "Build GT latent tokens from the (frozen) Qwen visual encoder + FixedQueryCompressor, unifying the GT space with the image cache."})

    # ViLaR loss weights
    align_loss: str = field(default="mse_cos", metadata={"help": "Alignment loss type for VRCA output vs GT latent tokens: 'mse', 'cos', or 'mse_cos'."})
    cos_gamma: float = field(default=1.0, metadata={"help": "Weight of the cosine term inside the alignment loss when align_loss='mse_cos'."})
    lambda_align: float = field(default=1.0, metadata={"help": "Weight of the VRCA alignment loss."})
    lambda_reg: float = field(default=0.0, metadata={"help": "Weight of the attention regularization loss (entropy + coverage). 0 disables it."})

    # ===================== Two-stage causal SFT =====================
    # 0 = legacy (原始行为); 1 = Stage-1 (teacher-force e_gt, CE + causal, 无 align);
    # 2 = Stage-2 (VRCA 检索对齐 z_t -> e_gt, 可选 causal)
    train_stage: int = field(default=0, metadata={"help": "0=legacy, 1=causal-only (no align), 2=retrieval alignment."})
    lambda_causal: float = field(default=0.0, metadata={"help": "Weight of the counterfactual causal-margin loss. 0 disables it."})
    causal_margin: float = field(default=0.5, metadata={"help": "Margin m in ReLU(m - (neg_nll - pos_nll))."})
    causal_neg_type: str = field(default="noise", metadata={"help": "Negative latent construction: 'zero' / 'noise' / 'bank' / 'mix'."})
    causal_bank_size: int = field(default=512, metadata={"help": "Token memory-bank capacity for 'bank' negatives (per-rank)."})
    # Stage-2: freeze the GT latent extractor (compressor) so e_gt is a fixed target.
    freeze_latent_extractor: bool = field(default=False, metadata={"help": "Freeze the (Qwen/SigLIP) latent extractor + compressor. Used in Stage-2 to keep e_gt fixed."})

    # ===================== Stage-3: closed-loop scheduled sampling =====================
    # Probability of injecting the MODEL latent z (vs teacher e_gt) at latent positions.
    # Ramps linearly pz_start -> pz_end over `stage3_sampling_warmup_ratio` of total steps.
    stage3_pz_start: float = field(default=0.0, metadata={"help": "Stage-3: initial prob of injecting model latent z (0 = pure teacher forcing at start)."})
    stage3_pz_end: float = field(default=1.0, metadata={"help": "Stage-3: final prob of injecting model latent z (1 = fully closed-loop)."})
    stage3_sampling_warmup_ratio: float = field(default=0.5, metadata={"help": "Stage-3: fraction of total steps over which p_z ramps from start to end."})

    checkpoint_name: Optional[str] = None


@dataclass
class DataArguments:
    data_path: str = field(
        default=None, metadata={"help": "Path to the training data."}
    )
    lazy_preprocess: bool = False
    image_folder: Optional[str] = field(default=None)
    image_min_pixels: Optional[int] = field(default=3136)
    image_max_pixels: Optional[int] = field(default=12845056)
    video_min_pixels: Optional[int] = field(default=100352)
    video_max_pixels: Optional[int] = field(default=602112)
    image_resized_width: int = field(default=None)
    image_resized_height: int = field(default=None)
    video_resized_width: int = field(default=None)
    video_resized_height: int = field(default=None)
    fps: float = 1.0
    nframes: Optional[int] = field(default=None, metadata={"help": "Number of frames for video data."})
    random_seed: Optional[int] = field(default=None)

    latent_token_num: int = field(default=4)
    pattern: str = field(default="vl")
