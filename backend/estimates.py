"""
estimates: the ONE place that turns an architecture config + hyperparameters
into a parameter count, a memory estimate, and a Chinchilla-style dataset-fit
check.

There is deliberately no training-time estimate: the one that lived here
assumed a fixed 100 samples/sec for every machine and model, which is a
made-up number dressed as a prediction.

Plain functions, no state, no Qt, no torch, no disk. ArchitectureBuilder and
HyperparameterManager both delegate to this instead of each keeping their own
math, which is how the params tile and the VRAM line used to disagree on the
same preview screen.
"""

# Canonical hyperparameter fallbacks -- the values
# HyperparameterManager.get_default_hyperparameters() hands back for its own
# default argument (model_size='small'). Every estimator below that needs a
# batch_size/num_epochs fallback reads these two constants, so a config
# missing the key gets the SAME number everywhere it's estimated.
#
# Exception: backend/templates/defs_tail.py is a standalone generated file
# that cannot import backend (see BYLM/CLAUDE.md) -- its literal fallbacks
# (batch_size=4, num_epochs=1) still disagree with these and are left alone.
DEFAULT_BATCH_SIZE = 16
DEFAULT_NUM_EPOCHS = 10


def estimate_parameters(config: dict) -> int:
    """Estimate total parameter count for a GPT-2 decoder config."""
    V = config.get('vocab_size', 30000)
    L = config.get('n_layers', 6)
    D = config.get('d_model', 512)
    T = config.get('context_window', 512)
    tok_emb = V * D          # token embeddings (shared with lm_head via weight tying)
    pos_emb = T * D          # position embeddings
    # Per transformer block: QKV (3D²) + out_proj (D²) + FFN (D·4D + 4D·D) + 2 LayerNorm
    per_layer = 12 * D * D + 4 * D
    ln_f = 2 * D             # final layer norm (weight + bias)
    return tok_emb + pos_emb + L * per_layer + ln_f


def estimate_model_size(config: dict) -> dict:
    """Return parameter count (raw + millions)."""
    params = estimate_parameters(config)
    return {
        'num_params': params,
        'num_params_millions': round(params / 1e6, 1),
    }


def format_param_count(config: dict) -> str:
    """Architecture config -> parameter count label, e.g. '120M' / '1.3B'.

    The single formatting rule for the params figure everywhere it's shown
    (Projects list, Dashboard specs strip) so the two screens agree on
    millions/billions, not just on the underlying number.
    """
    if not config:
        return ""
    m = estimate_model_size(config).get('num_params_millions', 0) or 0
    if m >= 1000:
        return f"{m / 1000:.1f}B"
    return f"{m:.0f}M"


def check_dataset_compatibility(model_params: int, dataset_size: int) -> dict:
    """
    Chinchilla-style compatibility check: optimal training needs ~20 tokens per parameter.
    Returns status 'ok', 'underfit' (dataset too small), or 'overfit' (model too large).
    """
    if dataset_size <= 0:
        return {'ratio': None, 'status': 'unknown', 'message': 'Dataset size unknown'}
    ratio = dataset_size / max(model_params, 1)
    if ratio >= 20:
        status, msg = 'ok', f'{ratio:.0f}× tokens per param (good)'
    elif ratio >= 5:
        status, msg = 'underfit', f'{ratio:.1f}× tokens per param (below Chinchilla optimal, expect underfitting)'
    else:
        status, msg = 'overfit', f'{ratio:.2f}× tokens per param (far below optimal, model will overfit)'
    return {'ratio': ratio, 'status': status, 'message': msg}


def estimate_memory(model_config: dict, hyperparams: dict, caps: dict = None) -> dict:
    """
    Estimate peak training memory (GiB), precision/quantization/LoRA-aware.

    model_config: architecture (n_layers/d_model/.../vocab_size), or a
    precomputed 'num_params' if the caller already has one (honored as-is,
    e.g. when only a raw parameter count is known).
    """
    num_params = model_config.get('num_params') or estimate_parameters(model_config)

    batch_size = max(1, int(hyperparams.get('batch_size', DEFAULT_BATCH_SIZE) or DEFAULT_BATCH_SIZE))
    quantization = hyperparams.get('quantization', 'none')
    optimizer = hyperparams.get('optimizer', 'adamw')
    precision = hyperparams.get('precision', 'auto')
    if precision == 'auto':
        # Resolved from a probe the CALLER already ran. Probing here would
        # initialise CUDA on whatever thread asked for an estimate -- and the
        # estimate is recomputed on every keystroke, on the UI thread. With
        # no probe result yet, assume full precision: that over-states the
        # memory needed, which is the safe direction to be wrong in.
        precision = ('bf16' if (caps or {}).get('cuda') and (caps or {}).get('bf16')
                     else 'fp32')

    GiB = 1024 ** 3

    # Model weights. Quantization shrinks the STORED weights the most;
    # otherwise a 16-bit precision (fp16/bf16) halves them.
    weight_bytes = {'4bit': 0.5, '8bit': 1.0, 'fp16': 2.0,
                    'bf16': 2.0}.get(
                        quantization if quantization != 'none' else precision,
                        4.0)
    model_mem = num_params * weight_bytes / GiB

    # Under LoRA almost every weight is FROZEN: it gets no gradient and no
    # optimizer state. Only the small adapters do. Counting all of them
    # (as this did before LoRA existed) overstates a fine-tune by several
    # times over -- enough to tell someone their card can't do a job it does
    # comfortably. The adapter share is tiny; approximate it rather than
    # pretending to know the exact rank-to-parameter mapping.
    # ponytail: 1% is the right order for r=8 at d_model>=768. If a measured
    # run disagrees, adjust here rather than adding a real parameter count.
    lora = model_config.get('lora') or {}
    lora_on = bool(lora.get('enabled', True)) and \
        model_config.get('base_source') in ('hf', 'checkpoint')
    trainable_params = num_params * 0.01 if lora_on else num_params

    # One fp32 gradient per TRAINABLE weight -- gradients are accumulated and
    # unscaled in fp32 even under mixed precision, so this doesn't shrink.
    gradients_mem = trainable_params * 4 / GiB
    # Optimizer state stays fp32 regardless of precision -- Adam keeps
    # fp32 master moments even under mixed precision. Two moments (8
    # bytes) for Adam/AdamW, roughly one (4 bytes) for plain SGD.
    opt_bytes = 8 if optimizer in ('adamw', 'adam') else 4
    optimizer_mem = trainable_params * opt_bytes / GiB

    # Activations kept for the backward pass -- the batch-dependent term the
    # weights/gradients/optimizer terms above miss. Two parts:
    #   hidden states: ~12 hidden-sized tensors per layer per token (QKV, the
    #     4x FFN, residuals, layer norms) -> batch x seq x d_model x layers.
    #   attention scores: a batch x heads x seq x seq buffer per layer (~2
    #     copies, scores + softmax). This is the term that makes a long
    #     context window and many heads expensive -- and is why the OLD
    #     estimate barely moved when either changed.
    # Stored at the same width as the weights (fp32 baseline, halved under
    # fp16/bf16 -- activations are the other half of the memory mixed
    # precision actually saves).
    act_bytes = 2.0 if precision in ('fp16', 'bf16') else 4.0
    d_model = int(model_config.get('d_model', 768) or 768)
    n_layers = int(model_config.get('n_layers', 12) or 12)
    n_heads = int(model_config.get('n_heads', 12) or 12)
    seq_len = int(model_config.get('context_window', 1024) or 1024)
    # ponytail: HIDDEN_TENSORS / ATTN_COPIES / overhead are calibrated to
    # measured VRAM on real runs (BERT/T5/BPE configs, batch 16). Nudge
    # these three if measured usage drifts.
    HIDDEN_TENSORS = 12
    ATTN_COPIES = 2
    gradient_checkpointing = bool(hyperparams.get('gradient_checkpointing', False))
    if gradient_checkpointing:
        # Gradient checkpointing only keeps the hidden state at each layer
        # BOUNDARY (1 tensor per layer) instead of every internal tensor the
        # layer computed. During the backward pass one layer's full internals
        # get recomputed at a time, so exactly one layer's worth of the full
        # hidden+attention activations is briefly alive on top of that. This
        # is an ESTIMATE of the shape of the saving, not a measurement --
        # nudge HIDDEN_TENSORS/ATTN_COPIES above if a real checkpointed run
        # disagrees, since those calibrate this too.
        hidden_act = batch_size * seq_len * d_model * n_layers * 1 * act_bytes
        one_layer_hidden = batch_size * seq_len * d_model * HIDDEN_TENSORS * act_bytes
        one_layer_attn = batch_size * n_heads * seq_len * seq_len * ATTN_COPIES * act_bytes
        activations_mem = (hidden_act + one_layer_hidden + one_layer_attn) / GiB
    else:
        hidden_act = batch_size * seq_len * d_model * n_layers * HIDDEN_TENSORS * act_bytes
        attn_act = batch_size * n_heads * seq_len * seq_len * n_layers * ATTN_COPIES * act_bytes
        activations_mem = (hidden_act + attn_act) / GiB

    # CUDA context + cuDNN workspaces + caching-allocator slack (~5 GB) PLUS
    # the ~3 GB the Windows desktop already holds when idle. Bundled so the
    # estimate matches the DEDICATED-GPU-memory number Task Manager shows,
    # not just the training process in isolation.
    overhead = 8.4

    total_mem = (model_mem + gradients_mem + optimizer_mem
                 + activations_mem + overhead)

    return {
        'model_weights_gb': round(model_mem, 2),
        'gradients_gb': round(gradients_mem, 2),
        'optimizer_states_gb': round(optimizer_mem, 2),
        'activations_gb': round(activations_mem, 2),
        'overhead_gb': round(overhead, 2),
        'total_gb': round(total_mem, 2),
        # Peak usage already includes overhead + realistic activations, so
        # this is the estimate itself, not an inflated "recommended" number.
        'recommended_gpu_vram_gb': round(total_mem, 1),
    }
