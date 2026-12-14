import os
import pathlib
import torch
from transformers import AutoProcessor, AutoConfig, HfArgumentParser
from transformers.modeling_utils import unwrap_model

from src.trainer import LatentSFTTrainer
from src.dataset import make_supervised_data_module_latent
from src.constants import LATENT_TOKEN, LATENT_START_TOKEN, LATENT_END_TOKEN
from src.params import DataArguments, ModelArguments, TrainingArguments
from src.model.latent_extractor import LatentExtractor, LatentExtractor_Siglip, QwenLatentExtractor
from src.model.latent import Latent
from src.model.vrca import VRCA
from transformers import CLIPProcessor, SiglipImageProcessor, Siglip2Config
from transformers.modeling_utils import load_sharded_checkpoint

from src.train.train_utils import (
    safe_save_model_for_hf_trainer,
    get_peft_state_maybe_zero_3,
    get_peft_state_non_lora_maybe_zero_3,
)
from src.train.monkey_patch_forward_latent import replace_qwen2_5_with_latent_forward

local_rank = None

# For debugging only Plese comment this during training
# torch.autograd.set_detect_anomaly(True)

def rank0_print(*args):
    if local_rank == 0 or local_rank == '0' or local_rank is None:
        print(*args)

def set_requires_grad(parameters, requires_grad):
    for p in parameters:
        p.requires_grad = requires_grad


def find_target_linear_names(model, num_lora_modules=-1, lora_namespan_exclude=None, verbose=True):
    """Collect nn.Linear module names for LoRA, excluding custom / non-LLM modules.

    We always exclude the vision tower, the latent extractor / compressor, the
    VRCA retrieval module, and the output/embedding heads, so those keep training
    in full precision (or stay frozen) rather than being wrapped by LoRA.
    """
    import torch as _torch
    if lora_namespan_exclude is None:
        lora_namespan_exclude = []
    default_exclude = ["visual", "latent_extractor", "qwen_latent_extractor",
                       "vrca", "lm_head", "embed_tokens", "merger"]
    exclude = set(lora_namespan_exclude) | set(default_exclude)

    linear_cls = _torch.nn.modules.Linear
    lora_module_names = []
    for name, module in model.named_modules():
        if any(ex in name for ex in exclude):
            continue
        if isinstance(module, linear_cls):
            lora_module_names.append(name)

    if num_lora_modules and num_lora_modules > 0:
        lora_module_names = lora_module_names[-num_lora_modules:]
    if verbose:
        rank0_print(f"Found {len(lora_module_names)} LoRA target linear modules.")
    return lora_module_names


def configure_vision_tower(model, training_args, compute_dtype, device):
    vision_tower = model.visual
    vision_tower.to(dtype=compute_dtype, device=device)

    vision_model_params = model.visual.parameters()
    set_requires_grad(vision_model_params, not training_args.freeze_vision_tower)
    
    # Handle merger specifically
    merger_params = model.visual.merger.parameters()
    set_requires_grad(merger_params, not training_args.freeze_merger)


def configure_llm(model, training_args):
    lm_head = model.lm_head.parameters()
    set_requires_grad(lm_head, not training_args.freeze_llm)

    llm_params = model.model.parameters()
    set_requires_grad(llm_params, not training_args.freeze_llm)


def train():
    global local_rank

    parser = HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments))
    
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank

    '''
        Monkey patching model forward function with lvr
        Configure model
    '''
    compute_dtype = (torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))
    

    model_pth = model_args.model_id
    
    # get the model config
    config = AutoConfig.from_pretrained(model_pth)
    
    # Patch the forward function
    replace_qwen2_5_with_latent_forward()


    print(model_pth)
    model = Latent.from_pretrained(
        model_pth,
        config=config,
        torch_dtype=compute_dtype,
        attn_implementation="flash_attention_2" if not training_args.disable_flash_attn2 else "sdpa",
    )
    

    model.config.use_cache = False
    model_to_configure = model
    configure_llm(model_to_configure, training_args)
    configure_vision_tower(model_to_configure, training_args, compute_dtype, training_args.device)

    latent_processor = None

    if training_args.use_qwen_latent_gt:
        # GT latent tokens come from the (frozen) Qwen visual encoder + a
        # FixedQueryCompressor. No external SigLIP/CLIP encoder is required.
        print("Using Qwen visual encoder for GT latent tokens (unified visual space).")
        merge_size = getattr(model.config.vision_config, "spatial_merge_size", 2)
        model.qwen_latent_extractor = QwenLatentExtractor(
            model.visual,
            latent_token_num=data_args.latent_token_num,
            llm_hidden_dim=model.config.hidden_size,
            merge_size=merge_size,
            n_heads=training_args.compressor_n_heads,
            n_layers=training_args.compressor_n_layers,
            torch_dtype=compute_dtype,
        )

    elif "clip" in training_args.latent_encoder:
        print("Loading latent encoder: ", training_args.latent_encoder)
        latent_processor = CLIPProcessor.from_pretrained(training_args.latent_encoder)
        latent_config = AutoConfig.from_pretrained(training_args.latent_encoder)
        latent_extractor = LatentExtractor(
            training_args.latent_encoder, 
            latent_token_num=data_args.latent_token_num,
            llm_hidden_dim=model.config.hidden_size,
            config=latent_config,
            torch_dtype=compute_dtype,
            attn_implementation="flash_attention_2" if not training_args.disable_flash_attn2 else "sdpa",
        )
        model.latent_extractor = latent_extractor

    elif "siglip" in training_args.latent_encoder:
        print("Loading latent encoder: ", training_args.latent_encoder)
        latent_processor = SiglipImageProcessor.from_pretrained(training_args.latent_encoder)
        latent_config = AutoConfig.from_pretrained(training_args.latent_encoder)
        latent_extractor = LatentExtractor_Siglip(
            training_args.latent_encoder, 
            latent_token_num=data_args.latent_token_num,
            llm_hidden_dim=model.config.hidden_size,
            config=latent_config,
            torch_dtype=compute_dtype,
            attn_implementation="flash_attention_2" if not training_args.disable_flash_attn2 else "sdpa",
            use_compressor=training_args.use_latent_compressor,
            compressor_n_heads=training_args.compressor_n_heads,
            compressor_n_layers=training_args.compressor_n_layers,
            adaptive_budget=training_args.adaptive_budget,
            max_n_queries=training_args.max_n_queries,
        )
        model.latent_extractor = latent_extractor

    # ViLaR: VRCA module (hidden-query retrieval over the original image cache)
    if training_args.use_vrca:
        print("Enabling VRCA (Visual Retrieval Cross-Attention).")
        model.vrca = VRCA(
            d_model=model.config.hidden_size,
            n_heads=training_args.vrca_n_heads,
            n_layers=training_args.vrca_n_layers,
            torch_dtype=compute_dtype,
        )

    if training_args.checkpoint_name:
        print(f"Loading full model state from checkpoint: {training_args.checkpoint_name}")
        incompatible = load_sharded_checkpoint(model, training_args.checkpoint_name, strict=False)
        missing = incompatible.missing_keys
        unexpected = incompatible.unexpected_keys
        rank0_print("Loaded checkpoint weights.")
        if missing:
            rank0_print(f"Checkpoint missing {len(missing)} model parameters; examples: {missing[:10]}")
        if unexpected:
            rank0_print(f"Checkpoint has {len(unexpected)} unused parameters; examples: {unexpected[:10]}")
    else:
        print("Starting new training from base model weights.")

    # Stage-2: freeze the GT latent extractor (compressor) so e_gt is a fixed
    # target, letting VRCA learn to retrieve/reproduce it without target drift.
    if getattr(training_args, "freeze_latent_extractor", False):
        for attr in ("latent_extractor", "qwen_latent_extractor"):
            if hasattr(model, attr):
                for p in getattr(model, attr).parameters():
                    p.requires_grad = False
                print(f"Froze latent extractor: {attr}")


    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": True}
        model.enable_input_require_grads()

    # configure processors and special tokens
    processor = AutoProcessor.from_pretrained(model_args.model_id,min_pixels=data_args.image_min_pixels,max_pixels=data_args.image_max_pixels)
    
    latent_tokens = [LATENT_TOKEN, LATENT_START_TOKEN, LATENT_END_TOKEN]
    processor.tokenizer.add_tokens(latent_tokens, special_tokens=False)


    latent_id = processor.tokenizer.convert_tokens_to_ids(LATENT_TOKEN)
    latent_start_id = processor.tokenizer.convert_tokens_to_ids(LATENT_START_TOKEN)
    latent_end_id = processor.tokenizer.convert_tokens_to_ids(LATENT_END_TOKEN)

    model.config.latent_id = latent_id
    model.config.latent_start_id = latent_start_id
    model.config.latent_end_id = latent_end_id
    model.config.latent_token_num = data_args.latent_token_num
    model.config.compress_strategy = "compressor" if training_args.use_latent_compressor else "average"
    # ViLaR flags consumed by the patched forward / eval (controls VRCA retrieval)
    model.config.use_vrca = training_args.use_vrca
    model.config.vrca_n_heads = training_args.vrca_n_heads
    model.config.vrca_n_layers = training_args.vrca_n_layers

    # there are some dummy tokens in newer hf version
    if model.config.vocab_size < len(processor.tokenizer):
        model.resize_token_embeddings(len(processor.tokenizer))

    # configure latent loss type
    model.config.latent_loss = training_args.latent_loss

    # ===================== LoRA (PEFT) =====================
    # Wrap ONLY the LLM linear layers with LoRA. The vision tower, latent
    # extractor/compressor, VRCA and heads are excluded (see
    # find_target_linear_names) so they keep their own requires_grad settings.
    if getattr(training_args, "lora_enable", False):
        from peft import LoraConfig, get_peft_model
        lora_namespan_exclude = training_args.lora_namespan_exclude
        if isinstance(lora_namespan_exclude, str):
            import ast
            try:
                lora_namespan_exclude = ast.literal_eval(lora_namespan_exclude)
            except Exception:
                lora_namespan_exclude = [s for s in lora_namespan_exclude.split(",") if s]
        target_modules = find_target_linear_names(
            model,
            num_lora_modules=training_args.num_lora_modules,
            lora_namespan_exclude=lora_namespan_exclude,
        )
        peft_config = LoraConfig(
            r=training_args.lora_rank,
            lora_alpha=training_args.lora_alpha,
            target_modules=target_modules,
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias,
            task_type="CAUSAL_LM",
        )
        if training_args.bf16:
            model.to(torch.bfloat16)
        elif training_args.fp16:
            model.to(torch.float16)
        rank0_print("Adding LoRA adapters to the LLM...")
        model = get_peft_model(model, peft_config)

        # PEFT re-freezes non-target modules; restore our custom trainables so
        # the compressor / VRCA / (optionally) vision keep training in full.
        keep_trainable = ["latent_extractor", "qwen_latent_extractor", "vrca"]
        if not training_args.freeze_vision_tower:
            keep_trainable.append("visual")
        if not training_args.freeze_merger:
            keep_trainable.append("merger")
        if not training_args.freeze_llm:
            keep_trainable.append("lm_head")
        for name, param in model.named_parameters():
            if any(k in name for k in keep_trainable):
                param.requires_grad = True
        # Stage-2/3: keep the latent extractor frozen even under LoRA.
        if getattr(training_args, "freeze_latent_extractor", False):
            for name, param in model.named_parameters():
                if "latent_extractor" in name or "qwen_latent_extractor" in name:
                    param.requires_grad = False
        model.print_trainable_parameters()

    data_module = make_supervised_data_module_latent(processor=processor,
                                                latent_processor=latent_processor,
                                                args=data_args)

    # swanlab 0.6.8 的 get_run() 在无活跃 run 时会 raise RuntimeError，
    # 而 transformers 集成回调写成 `if get_run() is None`，导致非主进程外仍会触发异常。
    # 这里仅在主进程（global rank 0）提前 init 一个 run，避免每卡各起一个 run。
    if "swanlab" in training_args.report_to and training_args.process_index == 0:
        import swanlab
        try:
            run = swanlab.get_run()
        except RuntimeError:
            run = None
        if run is None:
            swanlab.init(
                project=os.getenv("SWANLAB_PROJ_NAME", None),
                experiment_name=training_args.run_name,
            )

    trainer = LatentSFTTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        **data_module
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()

    if getattr(training_args, "lora_enable", False):
        # LoRA: save adapter weights + the non-LoRA trainables (compressor / VRCA).
        model.config.use_cache = True
        state_dict = get_peft_state_maybe_zero_3(model.named_parameters(), training_args.lora_bias)
        non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(
            model.named_parameters(), require_grad_only=False
        )
        if training_args.local_rank in (0, -1):
            # Adapter (adapter_model.safetensors + adapter_config.json)
            model.save_pretrained(training_args.output_dir, state_dict=state_dict)
            # Custom full-param modules kept for inference (VRCA etc.)
            torch.save(
                non_lora_state_dict,
                os.path.join(training_args.output_dir, "non_lora_state_dict.bin"),
            )
        print("Saved LoRA adapter + non-LoRA state dict.")
    else:
        raw_model = unwrap_model(trainer.model)
        # GT-only modules are not needed at inference; VRCA IS kept (used at decode).
        if hasattr(raw_model, "latent_extractor"):
            del raw_model.latent_extractor
        if hasattr(raw_model, "qwen_latent_extractor"):
            del raw_model.qwen_latent_extractor
        safe_save_model_for_hf_trainer(trainer, output_dir=training_args.output_dir)

if __name__ == "__main__":
    train()
