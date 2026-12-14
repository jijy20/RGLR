import os
import torch
import torch.nn as nn

from transformers import Trainer
from transformers.trainer import (
    is_sagemaker_mp_enabled,
    get_parameter_names,
    TRAINER_STATE_NAME,
    PREFIX_CHECKPOINT_DIR,
    logger,
    ExportableState,
    SaveStrategy
)

from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS

def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                print(name, "no ignore status")
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param

def get_latent_proj_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True, name=k).cpu() for k, v in to_return.items()}
    return to_return

class LatentSFTTrainer(Trainer):

    def __init__(self, *args, **kwargs):
        super(LatentSFTTrainer, self).__init__(*args, **kwargs)
        # Per-rank token memory bank for 'bank' causal negatives (batch=1 friendly).
        self._tok_bank = None
        # Latest causal metrics, injected into swanlab/logging via log().
        self._causal_metrics = {}

    def log(self, logs, *args, **kwargs):
        # Merge the most recent causal-margin metrics into the standard log dict.
        if getattr(self, "_causal_metrics", None):
            logs = {**logs, **self._causal_metrics}
        return super().log(logs, *args, **kwargs)

    def create_optimizer(self):
        """
        Setup the optimizer.
        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()

        opt_model = self.model

        if self.optimizer is None:
            decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            lr_mapper = {}
            visual_parameters = []
            merger_parameters = []
            latent_parameters = []
            vrca_parameters = []

            if self.args.vision_lr is not None:
                lr_mapper["visual"] = self.args.vision_lr
                visual_parameters = [name for name, _ in opt_model.named_parameters() if "visual" in name and "merger" not in name]
            if self.args.merger_lr is not None:
                lr_mapper["merger"] = self.args.merger_lr
                merger_parameters = [name for name, _ in opt_model.named_parameters() if "merger" in name]
            if self.args.latent_lr is not None:
                lr_mapper["latent"] = self.args.latent_lr
                # "latent" matches the (Qwen/SigLIP) latent extractor + compressor;
                # it does NOT match VRCA (named "vrca.*"), which is handled below.
                latent_parameters = [name for name, _ in opt_model.named_parameters() if "latent" in name]
            if getattr(self.args, "vrca_lr", None) is not None:
                lr_mapper["vrca"] = self.args.vrca_lr
                vrca_parameters = [name for name, _ in opt_model.named_parameters() if "vrca" in name]

            if len(lr_mapper) > 0:
                special_lr_parameters = merger_parameters + visual_parameters + latent_parameters + vrca_parameters
                
                optimizer_grouped_parameters = [
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n not in special_lr_parameters and p.requires_grad)],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n not in special_lr_parameters and p.requires_grad)],
                        "weight_decay": 0.0,
                    },
                ]
                
                if visual_parameters: 
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in visual_parameters and p.requires_grad)],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.vision_lr,
                            },
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in visual_parameters and p.requires_grad)],
                                "weight_decay": 0.0,
                                "lr": self.args.vision_lr,
                            },
                        ]
                    )
                
                if merger_parameters: 
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in merger_parameters and p.requires_grad)],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.merger_lr,
                            },
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in merger_parameters and p.requires_grad)],
                                "weight_decay": 0.0,
                                "lr": self.args.merger_lr,
                            },
                        ]
                    )
                
                if latent_parameters: 
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in latent_parameters and p.requires_grad)],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.latent_lr,
                            },
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in latent_parameters and p.requires_grad)],
                                "weight_decay": 0.0,
                                "lr": self.args.latent_lr,
                            },
                        ]
                    )

                if vrca_parameters:
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in vrca_parameters and p.requires_grad)],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.vrca_lr,
                            },
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in vrca_parameters and p.requires_grad)],
                                "weight_decay": 0.0,
                                "lr": self.args.vrca_lr,
                            },
                        ]
                    )
                
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and p.requires_grad)],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and p.requires_grad)],
                        "weight_decay": 0.0,
                    },
                ]
        
            
            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
            
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
            if optimizer_cls.__name__ == "Adam8bit":
                import bitsandbytes

                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()

                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f"skipped {module}: {skipped/2**20}M params")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                logger.info(f"skipped: {skipped/2**20}M params")

        return self.optimizer
    
    def _save_checkpoint(self, model, trial):
        # In all cases, including ddp/dp/deepspeed, self.model is always a reference to the model we
        # want to save except FullyShardedDDP.
        # assert unwrap_model(model) is self.model, "internal model should be a reference to self.model"

        # Save model checkpoint
        if self.args.lora_enable:
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

            if self.hp_search_backend is None and trial is None:
                self.store_flos()

            run_dir = self._get_output_dir(trial=trial)
            output_dir = os.path.join(run_dir, checkpoint_folder)
            self.save_model(output_dir, _internal_call=True)
            from src.train.train_utils import get_peft_state_non_lora_maybe_zero_3
            non_lora_weights = get_peft_state_non_lora_maybe_zero_3(self.model.named_parameters(), require_grad_only=False)
            torch.save(non_lora_weights, os.path.join(output_dir, "non_lora_state_dict.bin"))

            if self.args.save_strategy in [SaveStrategy.STEPS, SaveStrategy.EPOCH] and self.state.best_global_step:
                best_checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.best_global_step}"
                best_checkpoint_dir = os.path.join(run_dir, best_checkpoint_folder)

                if os.path.exists(best_checkpoint_dir):
                    self.state.best_model_checkpoint = best_checkpoint_dir

            if not self.args.save_only_model:
                # Save optimizer and scheduler
                self._save_optimizer_and_scheduler(output_dir)
                self._save_scaler(output_dir)
                # Save RNG state
                self._save_rng_state(output_dir)

            # Save the Trainer state
            if self.args.should_save:
                # Update `ExportableState` callbacks and `TrainerControl` state to where we are currently
                for cb in [
                    cb for cb in self.callback_handler.callbacks + [self.control] if isinstance(cb, ExportableState)
                ]:
                    cb_name = cb.__class__.__name__
                    cb_state = cb.state()
                    if isinstance(self.state.stateful_callbacks[cb_name], list):
                        self.state.stateful_callbacks[cb_name].append(cb_state)
                    else:
                        self.state.stateful_callbacks[cb_name] = cb_state
                self.state.save_to_json(os.path.join(output_dir, TRAINER_STATE_NAME))
                self.model.base_model.config.to_json_file(os.path.join(output_dir, "config.json"))

            if self.args.push_to_hub:
                self._push_from_checkpoint(output_dir)

        else:
            super(LatentSFTTrainer, self)._save_checkpoint(model, trial)


    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Two-stage causal SFT.

        Stage 1 (train_stage==1): teacher-force GT latent tokens (e_gt) and train
            CE + counterfactual causal-margin loss. NO alignment (no generation /
            retrieval is trained here); goal is to make e_gt causally necessary.
        Stage 2 (train_stage==2) / legacy (0): CE + alignment (VRCA z_t -> e_gt, or
            HyLaR hidden-loop h_t -> e_{t+1}) + optional causal-margin loss.
        """
        mdl = getattr(model, "module", model)
        stage = int(getattr(self.args, "train_stage", 0))
        use_vrca = bool(getattr(self.args, "use_vrca", False)) and hasattr(mdl, "vrca")
        use_qwen_gt = bool(getattr(self.args, "use_qwen_latent_gt", False)) and hasattr(mdl, "qwen_latent_extractor")

        # Always pop the Qwen latent tensors so they are never forwarded to the model.
        latent_qwen_pixels = inputs.pop('latent_qwen_pixel_values', None)
        latent_qwen_grid_thw = inputs.pop('latent_qwen_image_grid_thw', None)

        # Build GT latent embeddings (injected at latent positions as teacher forcing).
        if use_qwen_gt and latent_qwen_pixels is not None:
            inputs.pop('latent_pixel_values', None)  # drop SigLIP path if present
            inputs['latent_embedding'] = mdl.qwen_latent_extractor(latent_qwen_pixels, latent_qwen_grid_thw)
        elif 'latent_pixel_values' in inputs:
            latent_pixels = inputs.pop('latent_pixel_values')
            inputs['latent_embedding'] = mdl.latent_extractor(latent_pixels)
        else:
            inputs['latent_embedding'] = None

        lam_causal = float(getattr(self.args, "lambda_causal", 0.0))

        # ============================================================
        # Path C: Stage-3 closed-loop. Inject the VRCA-produced latent z
        # (scheduled-sampled with e_gt) back into the sequence so that CE /
        # causal actually flow gradient into VRCA (+ the unfrozen LLM), while
        # align(z, e_gt) anchors z to the Stage-1-validated target.
        # ============================================================
        if stage == 3 and inputs["latent_embedding"] is not None and use_vrca:
            return self._compute_loss_stage3(model, mdl, inputs, return_outputs)

        # ============================================================
        # Path A: causal disabled -> original single positive forward.
        # ============================================================
        if inputs["latent_embedding"] is None or lam_causal <= 0.0:
            (ce_loss, outputs) = super().compute_loss(
                model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
            )
            if inputs["latent_embedding"] is None:
                return (ce_loss, outputs) if return_outputs else ce_loss
            if stage == 1:
                return (ce_loss, outputs) if return_outputs else ce_loss
            align = self._alignment_contrib(
                mdl, outputs.hidden_states, outputs.inputs_embeds,
                inputs["latent_image_mask"], inputs["input_ids"], use_vrca,
            )
            loss = ce_loss + align

            # -------------------- TEMP DIAGNOSTICS (remove later) --------------------
            if os.environ.get("VILAR_DEBUG", "0") == "1" and int(getattr(self.state, "global_step", 0)) < 5:
                if self.args.local_rank in (-1, 0):
                    def _stat(t):
                        if t is None:
                            return "None"
                        t = t.detach().float()
                        return (f"finite={torch.isfinite(t).all().item()} "
                                f"absmax={t.abs().max().item():.3e} "
                                f"norm/tok={t.reshape(-1, t.shape[-1]).norm(dim=-1).mean().item():.3e}")
                    print(f"[VILAR_DEBUG step={self.state.global_step}] "
                          f"ce={ce_loss.item() if torch.isfinite(ce_loss).all() else ce_loss} | "
                          f"align={align.item() if torch.is_tensor(align) else align} | "
                          f"align_dbg={getattr(self, '_align_dbg', {})}", flush=True)
                    print(f"  logits[{_stat(outputs.logits)}] "
                          f"hidden[{_stat(outputs.hidden_states)}] "
                          f"inputs_embeds[{_stat(outputs.inputs_embeds)}] "
                          f"latent_embed[{_stat(inputs.get('latent_embedding'))}]", flush=True)
            # ------------------------------------------------------------------------
            return (loss, outputs) if return_outputs else loss

        # ============================================================
        # Path B: causal enabled -> ONE combined [pos; neg] forward so
        # that ZeRO reduces each parameter's gradient exactly once
        # (two separate forwards would trigger "already reduced").
        # ============================================================
        pos = inputs["latent_embedding"]
        neg = self._build_causal_negative(pos)
        comb = self._make_pos_neg_batch(inputs, neg)
        # Skip full-sequence lm_head; only compute logits on answer positions.
        outputs = model(**comb, compute_logits=False)
        hs = outputs.hidden_states                             # [2, S, D]
        labels = inputs["labels"]                              # [1, S]

        # answer shift positions (predict token t+1 from hidden t)
        sll = labels[..., 1:]                                  # [1, S-1]
        valid = (sll != -100)
        idx = valid[0].nonzero(as_tuple=True)[0].to(hs.device)  # [n_ans]
        if idx.numel() == 0:
            # No supervised answer tokens: fall back to zero causal signal.
            loss = hs.sum() * 0.0
            return (loss, outputs) if return_outputs else loss

        tgt = sll[0].to(hs.device).index_select(0, idx)        # [n_ans]
        hs_shift = hs[:, :-1, :]                               # [2, S-1, D]
        h_pos = hs_shift[0].index_select(0, idx)               # [n_ans, D]
        h_neg = hs_shift[1].index_select(0, idx)               # [n_ans, D]
        logits_pos = mdl.lm_head(h_pos).float()                # [n_ans, V]
        logits_neg = mdl.lm_head(h_neg).float()                # [n_ans, V]

        ce_loss = torch.nn.functional.cross_entropy(logits_pos, tgt)  # == pos_nll
        pos_nll = ce_loss
        neg_nll = torch.nn.functional.cross_entropy(logits_neg, tgt)
        margin = float(self.args.causal_margin)
        causal_loss = torch.relu(margin - (neg_nll - pos_nll))

        with torch.no_grad():
            self._causal_metrics = {
                "causal/pos_nll": round(pos_nll.item(), 4),
                "causal/neg_nll": round(neg_nll.item(), 4),
                "causal/gap": round((neg_nll - pos_nll).item(), 4),
                "causal/loss": round(causal_loss.item(), 4),
            }

        loss = ce_loss + self.args.lambda_causal * causal_loss

        # Alignment (stage 2 / legacy) uses ONLY the positive row's states.
        if stage != 1:
            pe = outputs.hidden_states[0:1]
            ie = outputs.inputs_embeds[0:1]
            loss = loss + self._alignment_contrib(
                mdl, pe, ie, inputs["latent_image_mask"], inputs["input_ids"], use_vrca,
            )

        return (loss, outputs) if return_outputs else loss

    # ==================== Stage-3: closed-loop end-to-end ====================
    def _stage3_pz(self):
        """Scheduled-sampling probability of injecting the MODEL latent z (instead
        of the teacher e_gt) at a latent position. Ramps linearly from pz_start ->
        pz_end over `stage3_sampling_warmup_ratio` of the total training steps, so
        early training leans on e_gt (stable) and later training exposes the model
        to its own z (closes the train/inference gap)."""
        start = float(getattr(self.args, "stage3_pz_start", 0.0))
        end = float(getattr(self.args, "stage3_pz_end", 1.0))
        ratio = float(getattr(self.args, "stage3_sampling_warmup_ratio", 0.5))
        total = max(int(getattr(self.state, "max_steps", 0) or 0), 1)
        ramp = max(int(total * ratio), 1)
        step = int(getattr(self.state, "global_step", 0) or 0)
        frac = min(step / ramp, 1.0)
        return start + (end - start) * frac

    def _answer_ce_from_hidden(self, mdl, hidden, idx, tgt):
        """CE over answer positions for ONE sequence given its [S, D] hidden states
        and precomputed answer indices / targets (answer-only lm_head to save mem)."""
        h_shift = hidden[:-1].index_select(0, idx)             # [n_ans, D]
        logits = mdl.lm_head(h_shift).float()                  # [n_ans, V]
        return torch.nn.functional.cross_entropy(logits, tgt)

    def _compute_loss_stage3(self, model, mdl, inputs, return_outputs=False):
        """
        Stage-3: closed-loop end-to-end SFT (VRCA + LLM trainable, compressor frozen).

        Flow (two forwards, reusing the causal double-path machinery):
          1) First forward (NO grad): teacher-force e_gt -> collect hidden-state
             queries h_t at latent positions + the image cache (VRCA K/V).
          2) z_t = VRCA(h_t, cache); align(z_t, e_gt) anchors z to the Stage-1
             validated target (grad -> VRCA).
          3) Scheduled sampling: build the latent injection by mixing z_t (model)
             and e_gt (teacher) per latent token with prob p_z (grows 0 -> 1).
          4) Second forward (WITH grad): inject the mixture (positive) and, if
             causal is enabled, a corrupted latent (negative) as a combined
             [pos; neg] batch. CE on answer tokens; counterfactual causal margin.

          loss = CE(closed-loop) + lambda_causal * causal + lambda_align * align
        """
        from src.model.vrca import build_image_cache

        e_gt = inputs["latent_embedding"]                      # [num_img, N, D]
        input_ids = inputs["input_ids"]
        labels = inputs["labels"]
        latent_mask = inputs["latent_image_mask"]
        lam_causal = float(getattr(self.args, "lambda_causal", 0.0))
        lam_align = float(getattr(self.args, "lambda_align", 1.0))
        D = e_gt.shape[-1]

        # ---- 1) first forward (no grad): teacher-force e_gt -> queries + cache ----
        with torch.no_grad():
            first_kwargs = dict(
                input_ids=input_ids,
                attention_mask=inputs.get("attention_mask"),
                labels=None,
                latent_embedding=e_gt,
                compute_logits=False,
            )
            if inputs.get("pixel_values") is not None:
                first_kwargs["pixel_values"] = inputs["pixel_values"]
                first_kwargs["image_grid_thw"] = inputs["image_grid_thw"]
            first = model(**first_kwargs)
        h_all = first.hidden_states                            # [B, S, D]
        ie_all = first.inputs_embeds                           # [B, S, D]

        # ---- 2) VRCA retrieval (queries detached: only VRCA weights are trained
        #         through z; the query itself is a fixed "state") + build z_flat ----
        L = h_all.shape[1]
        shift_bool = latent_mask[:, -(L - 1):].to(h_all.device).bool()
        image_cache, cache_mask, _ = build_image_cache(
            ie_all.detach(), input_ids, mdl.config.image_token_id
        )
        z_list = []
        B = h_all.shape[0]
        for b in range(B):
            m = shift_bool[b]
            if m.sum() == 0:
                continue
            h_b = h_all[b, :-1][m].detach()
            z_b, _ = mdl.vrca(h_b.unsqueeze(0), image_cache[b:b + 1], cache_mask[b:b + 1])
            z_list.append(z_b.squeeze(0))

        # No latent tokens in this micro-batch -> plain teacher-forced CE fallback.
        if len(z_list) == 0:
            fb = dict(first_kwargs)
            fb.update(labels=labels, compute_logits=True)
            outputs = model(**fb)
            return (outputs.loss, outputs) if return_outputs else outputs.loss

        z_flat = torch.cat(z_list, dim=0)                      # [total_latent, D] (grad->VRCA)
        egt_flat = e_gt.reshape(-1, D)                         # [total_latent, D] (same order)
        if z_flat.shape[0] != egt_flat.shape[0]:
            raise RuntimeError(
                f"[stage3] latent token count mismatch: z={z_flat.shape[0]} "
                f"e_gt={egt_flat.shape[0]} (check latent_image_mask alignment)."
            )

        # ---- alignment anchor (fp32, numerically-safe cosine) ----
        zf = z_flat.float()
        gf = egt_flat.detach().float()
        mse_term = torch.nn.functional.mse_loss(zf, gf)
        zc = torch.nn.functional.normalize(zf, dim=-1, eps=1e-6)
        gc = torch.nn.functional.normalize(gf, dim=-1, eps=1e-6)
        cos_term = (1 - (zc * gc).sum(dim=-1)).mean()
        if self.args.align_loss == 'mse':
            align_raw = mse_term
        elif self.args.align_loss == 'cos':
            align_raw = cos_term
        else:
            align_raw = mse_term + self.args.cos_gamma * cos_term
        align = lam_align * align_raw

        # ---- 3) scheduled sampling: per-token mix of model z and teacher e_gt ----
        p_z = self._stage3_pz()
        use_z = (torch.rand(z_flat.shape[0], device=z_flat.device) < p_z).unsqueeze(-1)
        mix_flat = torch.where(use_z, z_flat.to(e_gt.dtype), egt_flat)  # grad kept on z rows
        latent_pos = mix_flat.view(*e_gt.shape)                # [num_img, N, D]

        # ---- 4) second forward: pos = mixture (+ optional corrupted neg) ----
        inputs["latent_embedding"] = latent_pos
        causal_loss = None
        if lam_causal > 0.0:
            neg = self._build_causal_negative(latent_pos)
            comb = self._make_pos_neg_batch(inputs, neg)
            outputs = model(**comb, compute_logits=False)
            hs = outputs.hidden_states                         # [2, S, D]
            sll = labels[..., 1:]
            valid = (sll != -100)
            idx = valid[0].nonzero(as_tuple=True)[0].to(hs.device)
            if idx.numel() == 0:
                loss = align + hs.sum() * 0.0
                return (loss, outputs) if return_outputs else loss
            tgt = sll[0].to(hs.device).index_select(0, idx)
            ce_loss = self._answer_ce_from_hidden(mdl, hs[0], idx, tgt)   # pos_nll
            neg_nll = self._answer_ce_from_hidden(mdl, hs[1], idx, tgt)
            margin = float(self.args.causal_margin)
            causal_loss = torch.relu(margin - (neg_nll - ce_loss))
            loss = ce_loss + lam_causal * causal_loss + align
        else:
            fwd = dict(
                input_ids=input_ids,
                attention_mask=inputs.get("attention_mask"),
                labels=None,
                latent_embedding=latent_pos,
                compute_logits=False,
            )
            if inputs.get("pixel_values") is not None:
                fwd["pixel_values"] = inputs["pixel_values"]
                fwd["image_grid_thw"] = inputs["image_grid_thw"]
            outputs = model(**fwd)
            hs = outputs.hidden_states                         # [1, S, D]
            sll = labels[..., 1:]
            valid = (sll != -100)
            idx = valid[0].nonzero(as_tuple=True)[0].to(hs.device)
            if idx.numel() == 0:
                loss = align + hs.sum() * 0.0
                return (loss, outputs) if return_outputs else loss
            tgt = sll[0].to(hs.device).index_select(0, idx)
            ce_loss = self._answer_ce_from_hidden(mdl, hs[0], idx, tgt)
            loss = ce_loss + align

        with torch.no_grad():
            self._causal_metrics = {
                "stage3/ce": round(ce_loss.item(), 4),
                "stage3/align": round(align.item(), 4),
                "stage3/p_z": round(float(p_z), 4),
            }
            if causal_loss is not None:
                self._causal_metrics["stage3/causal"] = round(causal_loss.item(), 4)

            # -------------------- TEMP DIAGNOSTICS (remove later) --------------------
            if os.environ.get("VILAR_DEBUG", "0") == "1" and int(getattr(self.state, "global_step", 0)) < 5:
                if self.args.local_rank in (-1, 0):
                    causal_str = f"{causal_loss.item():.4f}" if causal_loss is not None else "off"
                    print(f"[VILAR_DEBUG stage3 step={self.state.global_step}] "
                          f"p_z={p_z:.3f} | ce={ce_loss.item():.4f} | "
                          f"align={align.item():.4f} | causal={causal_str} | "
                          f"z_norm/tok={z_flat.detach().float().norm(dim=-1).mean().item():.3f} "
                          f"g_norm/tok={egt_flat.detach().float().norm(dim=-1).mean().item():.3f} "
                          f"n_tok={z_flat.shape[0]}", flush=True)
            # ------------------------------------------------------------------------
        return (loss, outputs) if return_outputs else loss

    # ==================== helpers ====================
    def _make_pos_neg_batch(self, inputs, neg):
        """Duplicate the per-device (batch=1) sample into a [pos; neg] batch of 2,
        injecting real e_gt into row 0 and the corrupted latent into row 1. Runs
        as a single forward graph (labels=None; losses computed manually)."""
        def dup(t):
            return torch.cat([t, t], dim=0) if t is not None else None

        comb = {
            "input_ids": dup(inputs["input_ids"]),
            "attention_mask": dup(inputs.get("attention_mask")),
            "labels": None,
        }
        if inputs.get("pixel_values") is not None:
            comb["pixel_values"] = torch.cat([inputs["pixel_values"], inputs["pixel_values"]], dim=0)
            comb["image_grid_thw"] = torch.cat([inputs["image_grid_thw"], inputs["image_grid_thw"]], dim=0)
        # latent: row0 = real e_gt, row1 = corrupted negative
        comb["latent_embedding"] = torch.cat([inputs["latent_embedding"], neg], dim=0)
        if inputs.get("latent_image_mask") is not None:
            comb["latent_image_mask"] = dup(inputs["latent_image_mask"])
        return comb

    @staticmethod
    def _token_ce(logits, labels):
        """Token-mean CE over answer tokens (matches original CrossEntropyLoss)."""
        sl = logits[..., :-1, :].float()
        sll = labels[..., 1:].to(sl.device)
        return torch.nn.functional.cross_entropy(
            sl.reshape(-1, sl.size(-1)), sll.reshape(-1), ignore_index=-100,
        )

    def _alignment_contrib(self, mdl, predict_embeddings, input_embeddings,
                           latent_image_mask, input_ids, use_vrca):
        """Weighted alignment loss contribution (HyLaR hidden-loop or VRCA)."""
        L = predict_embeddings.shape[1]
        shift_image_mask = latent_image_mask[:, -(L - 1):].to(predict_embeddings.device)

        if not use_vrca:
            shift_predict = predict_embeddings[..., :-1, :][shift_image_mask != 0].contiguous()
            gt = input_embeddings[..., 1:, :][shift_image_mask.to(input_embeddings.device) != 0].contiguous()
            if self.args.latent_loss == 'mse':
                latent_loss = torch.nn.functional.mse_loss(shift_predict, gt)
            elif self.args.latent_loss == 'sim':
                latent_loss = 1 - torch.nn.functional.cosine_similarity(gt, shift_predict).mean()
            return latent_loss * self.args.latent_lambda

        from src.model.vrca import build_image_cache
        # Stage-2 only trains VRCA: the hidden-state query, the GT latent target
        # (e_gt) and the image cache all come from FROZEN modules, so they must be
        # treated as fixed. Detaching them (a) prevents the align loss from
        # backpropagating through the frozen 7B LLM (huge-norm hidden states +
        # bf16 + grad-checkpoint -> inf/nan grads) and (b) makes the step far
        # cheaper. VRCA weights are still the trainable leaves and receive grads.
        image_cache, cache_mask, _ = build_image_cache(
            input_embeddings.detach(), input_ids, mdl.config.image_token_id
        )
        shift_mask_bool = shift_image_mask.bool()
        need_weights = self.args.lambda_reg > 0
        z_list, gt_list, attn_list = [], [], []
        B = predict_embeddings.shape[0]
        for b in range(B):
            m = shift_mask_bool[b]
            if m.sum() == 0:
                continue
            h_b = predict_embeddings[b, :-1][m].detach()
            e_b = input_embeddings[b, 1:][m].detach()
            cache_b = image_cache[b:b + 1]
            mask_b = cache_mask[b:b + 1]
            z_b, attns_b = mdl.vrca(h_b.unsqueeze(0), cache_b, mask_b, need_weights=need_weights)
            z_list.append(z_b.squeeze(0))
            gt_list.append(e_b)
            if need_weights and attns_b[-1] is not None:
                attn_list.append(attns_b[-1].squeeze(0))

        if len(z_list) == 0:
            return predict_embeddings.new_zeros(())

        z = torch.cat(z_list, dim=0).float()
        g = torch.cat(gt_list, dim=0).float()
        mse_term = torch.nn.functional.mse_loss(z, g)
        # Numerically-safe cosine (avoid nan grad when a vector norm ~ 0 in bf16).
        z_n = torch.nn.functional.normalize(z, dim=-1, eps=1e-6)
        g_n = torch.nn.functional.normalize(g, dim=-1, eps=1e-6)
        cos_term = (1 - (z_n * g_n).sum(dim=-1)).mean()

        with torch.no_grad():
            self._align_dbg = {
                "mse": round(mse_term.item(), 4) if torch.isfinite(mse_term).all() else float("nan"),
                "cos": round(cos_term.item(), 4) if torch.isfinite(cos_term).all() else float("nan"),
                "z_norm/tok": round(z.norm(dim=-1).mean().item(), 3),
                "g_norm/tok": round(g.norm(dim=-1).mean().item(), 3),
                "n_tok": int(z.shape[0]),
                "z_finite": bool(torch.isfinite(z).all().item()),
                "g_finite": bool(torch.isfinite(g).all().item()),
            }
        if self.args.align_loss == 'mse':
            align_loss = mse_term
        elif self.args.align_loss == 'cos':
            align_loss = cos_term
        else:
            align_loss = mse_term + self.args.cos_gamma * cos_term

        contrib = self.args.lambda_align * align_loss
        if self.args.lambda_reg > 0:
            contrib = contrib + self.args.lambda_reg * self._attn_reg(attn_list)
        return contrib

    @staticmethod
    def _answer_nll_per_sample(logits, labels):
        """Per-sample mean NLL over answer tokens (labels != -100)."""
        sl = logits[..., :-1, :].float()
        sll = labels[..., 1:].to(sl.device)
        B, T, V = sl.shape
        nll = torch.nn.functional.cross_entropy(
            sl.reshape(-1, V), sll.reshape(-1),
            ignore_index=-100, reduction="none",
        ).view(B, T)
        valid = (sll != -100).float()
        return (nll * valid).sum(1) / valid.sum(1).clamp_min(1.0)  # [B]

    def _build_causal_negative(self, pos):
        """Construct a corrupted latent embedding of the SAME shape as `pos`."""
        pos_d = pos.detach()
        t = getattr(self.args, "causal_neg_type", "noise")
        if t == "mix":
            r = torch.rand(1).item()
            t = "bank" if r < 0.34 else ("zero" if r < 0.67 else "noise")

        if t == "zero":
            neg = torch.zeros_like(pos_d)
        elif t == "bank":
            neg = self._bank_negative(pos_d)
        else:  # 'noise' (mean/std matched)
            neg = torch.randn_like(pos_d) * pos_d.std() + pos_d.mean()

        # Always refresh the bank so future 'bank' negatives see fresh instances.
        self._update_bank(pos_d)
        return neg

    def _bank_negative(self, pos_d):
        K, N, D = pos_d.shape
        KN = K * N
        bank = self._tok_bank
        if bank is None or bank.size(0) < KN:
            # Cold start: fall back to mean/std-matched noise.
            return torch.randn_like(pos_d) * pos_d.std() + pos_d.mean()
        idx = torch.randint(0, bank.size(0), (KN,), device=pos_d.device)
        return bank[idx].to(pos_d.dtype).view(K, N, D)

    def _update_bank(self, pos_d):
        flat = pos_d.reshape(-1, pos_d.size(-1))
        cap = int(getattr(self.args, "causal_bank_size", 512))
        if self._tok_bank is None:
            self._tok_bank = flat[-cap:].clone()
        else:
            self._tok_bank = torch.cat([self._tok_bank.to(flat.device), flat], dim=0)[-cap:]

    @staticmethod
    def _attn_reg(attn_list):
        """
        Attention regularization over VRCA cross-attention:
          - encourage per-query entropy (avoid collapsing to a single patch)
          - encourage coverage diversity across latent steps (queries should
            attend to different regions).
        """
        reg = 0.0
        cnt = 0
        for a in attn_list:                                   # a: [N, P]
            a = a.float()
            ent = -(a * a.clamp_min(1e-8).log()).sum(-1).mean()
            if a.size(0) > 1:
                an = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                sim = an @ an.t()
                off = sim - torch.eye(a.size(0), device=a.device, dtype=sim.dtype)
                cov = off.abs().mean()
            else:
                cov = a.new_zeros(())
            reg = reg + (-ent) + cov
            cnt += 1
        return reg / max(cnt, 1)
