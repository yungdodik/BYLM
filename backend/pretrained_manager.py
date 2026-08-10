"""
Pretrained-model-weights management for BYLM.

Downloads real GPT-2 weights from HuggingFace into a shared, app-level cache
so the fine-tune branch of the New Project wizard can LoRA-tune them, without
re-downloading per project. Sibling to TokenizerManager.load_pretrained_tokenizer
in backend/tokenizer_manager.py — same shared-cache, reuse-if-present shape.
"""

import json
from pathlib import Path
from typing import Callable, Optional

from backend import hf_mode

# Plain-language names and rough sizes for the error message / progress text.
# Not load-bearing — just what the user sees.
_DISPLAY_NAMES = {
    'gpt2': 'GPT-2',
    'gpt2-medium': 'GPT-2 Medium',
    'gpt2-large': 'GPT-2 Large',
    'gpt2-xl': 'GPT-2 XL',
}
_APPROX_SIZES = {
    'gpt2': '~500MB',
    'gpt2-medium': '~1.5GB',
    'gpt2-large': '~3GB',
    'gpt2-xl': '~6GB',
}

# Only what's needed to load weights + config — skip every other file format
# HF repos tend to carry (TF/Flax/msgpack/ONNX/rust-tokenizer variants, etc).
# GPT-2 repos carry the SAME weights twice, as .safetensors and as
# pytorch_model.bin. Asking for both doubles the download for no benefit, so
# take safetensors and only fall back to the .bin if a repo lacks them.
_ALLOW_PATTERNS = [
    'config.json',
    'generation_config.json',
    '*.safetensors',
]
_FALLBACK_PATTERNS = [
    'config.json',
    'generation_config.json',
    'pytorch_model.bin',
]


def _display_name(model_name: str) -> str:
    return _DISPLAY_NAMES.get(model_name, model_name)


# ------------------------------------------------------------------
# Live HuggingFace Hub search (for the "browse any model" wizard step)
# ------------------------------------------------------------------

def search_models(query: str = "", limit: int = 50,
                  for_training: bool = True) -> list[dict]:
    """
    Search the live HuggingFace Hub for text-generation models this app could
    use, most-downloaded first.

    Each result dict tells the UI whether it can actually be used
    (`supported`) and, if not, a one-sentence plain-language reason. What
    counts as usable depends on the caller: `for_training=False` is the
    Inference browser, which refuses less (see `assess_model`).

    Raises:
        RuntimeError: if the search fails (e.g. no internet).
    """
    try:
        from huggingface_hub import HfApi
    except Exception as e:
        raise RuntimeError(
            f"Can't search HuggingFace: the huggingface_hub package is missing "
            f"or broken ({e}). Reinstall the app's Python dependencies and try again."
        ) from e

    try:
        with hf_mode.online():
            results = HfApi().list_models(
                search=query,
                pipeline_tag="text-generation",
                filter="transformers",
                sort="downloads",
                direction=-1,
                limit=limit,
                # expand= replaces fetch_config/full and is the only way to get
                # `safetensors`, which carries the model's parameter count — the
                # one number that tells the user whether it will fit their card.
                expand=['config', 'gated', 'downloads', 'likes',
                        'siblings', 'safetensors', 'tags'],
            )
            results = list(results)
    except Exception as e:
        raise RuntimeError(
            f"Couldn't search HuggingFace for models.\n\n"
            f"{type(e).__name__}: {e}\n\n"
            "If that mentions the network, check your internet connection and try again."
        ) from e

    models = []
    for r in results:
        config = r.config or {}
        model_type = config.get('model_type', '')
        filenames = [s.rfilename for s in (r.siblings or [])]
        supported, reason = assess_model(model_type, filenames, bool(r.gated),
                                        config, getattr(r, 'tags', None),
                                        for_training=for_training)
        # Which fields come back depends on what `expand` asked for, so read it
        # defensively rather than assuming the attribute is there.
        _st = getattr(r, 'safetensors', None)
        params = getattr(_st, 'total', None) if _st else None
        models.append({
            'id': r.id,
            'name': r.id,
            # What the card shows under the name. The architectures entry is a
            # Python class name ("Qwen3ForCausalLM") — meaningless to this app's
            # user, so show the family, the size and how many people use it.
            'description': f"{model_type or 'unknown kind'} · {_size_label(params)} · "
                           f"{(r.downloads or 0):,} downloads",
            'downloads': r.downloads or 0,
            'likes': r.likes or 0,
            'num_params': params or 0,
            'supported': supported,
            'reason': reason,
        })
    return models


def _size_label(params) -> str:
    """"0.8B parameters, about 1.5 GB to load" — the two numbers that decide
    whether a model fits the user's graphics card.

    Not every repo publishes its parameter count (older ones predate the
    metadata), so this has to say "size unknown" rather than guess. The GB
    figure is the weights at 16 bits each, which is how the app loads them —
    training needs somewhat more on top.
    """
    if not params:
        return "size unknown"
    billions = params / 1e9
    size = f"{billions:.1f}B" if billions >= 0.1 else f"{params / 1e6:.0f}M"
    gb = params * 2 / 1024 ** 3
    weight = f"{gb:.1f} GB" if gb >= 0.1 else f"{gb * 1024:.0f} MB"
    return f"{size} parameters, about {weight} to load"


# Weights that arrive already compressed by somebody else. BYLM does its own
# compression at load time (bitsandbytes, see backend/templates/block_hf.py) and
# `plain_state_dict` there can only un-compress THAT format: it looks for
# `bitsandbytes.nn.Params4bit` layers. A pre-compressed repo has some other kind
# of layer, so the loop finds nothing to un-compress and the checkpoint gets
# saved as raw packed bytes under key names no ordinary model has — a file that
# loads without complaint and generates gibberish. Refusing them up front is the
# only safe answer. `quant_method` values as reported by the Hub / config.json.
_PREQUANTIZED_METHODS = {
    'awq', 'gptq', 'aqlm', 'hqq', 'eetq', 'quanto', 'fp8', 'compressed-tensors',
    'bitsandbytes_4bit', 'bitsandbytes_8bit', 'torchao', 'marlin', 'exl2', 'spqr',
    # mxfp4 is how the gpt-oss models ship. It was caught by a tag in the first
    # compatibility sweep, which was luck -- name it here so it doesn't depend on
    # the Hub having tagged the repo.
    'mxfp4',
}
# The Hub's own tags for the same thing. These are the RELIABLE signal: the
# `config` payload the search API returns is only a subset of config.json and
# does not always carry `quantization_config`.
_PREQUANTIZED_TAGS = {
    'awq', 'gptq', 'aqlm', 'hqq', 'eetq', 'quanto', 'fp8', 'compressed-tensors',
    'bitsandbytes', '4-bit', '8-bit', 'exl2', 'gguf', 'torchao',
}


def _prequantized_method(config: dict, tags) -> str:
    """Name of the compression already applied to this repo's weights, or ''."""
    qc = (config or {}).get('quantization_config') or {}
    method = str(qc.get('quant_method', '')).lower()
    if method:
        if method == 'bitsandbytes':
            bits = '4bit' if qc.get('load_in_4bit') else '8bit'
            method = f'bitsandbytes_{bits}'
        if method in _PREQUANTIZED_METHODS:
            return method
    for tag in (tags or []):
        if str(tag).lower() in _PREQUANTIZED_TAGS:
            return str(tag).lower()
    return ''


# Architectures MEASURED to fail BYLM's fine-tune path by tools/compat_scan.py,
# with the reason a user can act on. Being in transformers' causal-LM table is
# not enough: every one of these reaches the fine-tune path and then breaks, and
# the 4-bit group breaks SILENTLY (a checkpoint that loads fine and generates
# gibberish). Results and per-architecture evidence in docs/model-compat-scan.md.
_UNSUPPORTED_ARCHITECTURES = {
    # peft refuses to attach adapters: 'out_proj' is incompatible with Mamba.
    'mamba': 'mamba', 'falcon_mamba': 'mamba', 'falcon_h1': 'mamba',
    'jamba': 'mamba', 'zamba': 'mamba', 'granitemoehybrid': 'mamba',
    # Not ordinary causal LMs -- no sequence length limit.
    'xlnet': 'not-causal', 'transfo-xl': 'not-causal',
    # Tokenizer class no longer exists in this transformers version.
    'cpmant': 'tokenizer',
}
# rwkv is NOT here: it only breaks under a memory saver, and refusing the whole
# model for that was stricter than the evidence. It is handled by
# _NO_QUANTIZATION above, which withdraws just the options that fail.
# flex_olmo and mixtral were listed here on a MISMEASUREMENT: the 4-bit fold
# used merge_adapter(), which re-quantizes and loses precision, and they showed
# as cosine 0.774 / 0.988. Folding the delta in float32 instead puts both at
# 0.99994. They are supported; do not re-add them without a fresh measurement.

_UNSUPPORTED_REASONS = {
    'mamba': ("This model's design can't have the small trainable layers "
              "attached that this app uses for fine-tuning."),
    'not-causal': ("This model wasn't built to continue text, so it can't be "
                   "fine-tuned for writing."),
    'tokenizer': "This model's tokenizer isn't supported by this app.",
}


# Architectures that train fine at full size but break under a memory saver, so
# only that OPTION is withdrawn rather than the whole model. Measured by
# tools/compat_scan.py --quant; see docs/model-compat-scan.md.
#
# Mixture-of-Experts hands each expert only the tokens routed to it, so a
# 2-row matmul is routine -- and bitsandbytes' int8 kernel dies on those
# ("cublasLt ran into an error"). Not a probe artifact: raising the probe's
# context window 32 -> 128 does not change the failing shape. All of them pass
# at 4-bit, which is why only 8-bit is withdrawn.
_MOE_NO_8BIT = {
    'dbrx', 'dots1', 'ernie4_5_moe', 'flex_olmo', 'glm4_moe', 'granitemoe',
    'minimax', 'mixtral', 'olmoe', 'phimoe', 'qwen2_moe', 'qwen3_moe',
    'qwen3_next', 'doge', 'falcon',
}
# rwkv's checkpoint cannot be written under EITHER memory saver (4-bit raises
# KeyError: "attribute 'weight' already exists", 8-bit an AttributeError on a
# missing scale). It passes the full-size sweep at 2.56e-06, so it stays
# offered -- just without the memory savers.
_NO_QUANTIZATION = {'rwkv'}


def _encoder_architectures() -> set:
    """Architectures that offer a causal-LM head class but were never trained
    to continue text -- encoders (BERT-like) and translators (BART-like).

    transformers lists these in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES because some
    ...LMHeadModel class exists, which is why they slipped past the mapping
    check: bert, bart and mvp all pass every stage of the compatibility sweep.
    The user would train one, watch the loss fall, and get garbage text -- the
    sweep proves the machinery survives an architecture, never that the text is
    worth anything. Derived from transformers itself rather than hand-listed:
    ~30 names today, and it stays right across upgrades.
    """
    global _ENCODER_CACHE
    if _ENCODER_CACHE is None:
        from transformers.models.auto.modeling_auto import (
            MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as _causal,
            MODEL_FOR_MASKED_LM_MAPPING_NAMES as _masked,
            MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES as _seq2seq,
        )
        _ENCODER_CACHE = set(_causal) & (set(_masked) | set(_seq2seq))
    return _ENCODER_CACHE


_ENCODER_CACHE = None   # filled on first use; the import costs ~2s at startup


def unsupported_quantization(model_type) -> set:
    """Memory-saver options this architecture cannot use, as measured.

    Empty for almost everything. The model is chosen before this setting
    exists, so the wizard asks at the hyperparameters step.
    """
    if model_type in _NO_QUANTIZATION:
        return {'4bit', '8bit'}
    if model_type in _MOE_NO_8BIT:
        return {'8bit'}
    return set()


def assess_model(model_type, filenames, gated, config=None, tags=None,
                 for_training=True) -> tuple:
    """
    Decide whether BYLM can use this model, with no network call.

    Checked in order: no HuggingFace login required, known architecture (this
    also rules out models that need special unreviewed code to run), weights not
    already compressed by somebody else (this app can only un-compress its own
    format), and plain weight files present (many Hub repos only carry formats
    this app can't load).

    `for_training=False` is the Inference browser, which only has to LOAD the
    model and generate. It skips the two fine-tune-only refusals -- the Mamba
    family (peft won't attach adapters; generation is fine, just on a slower
    pure-PyTorch path since mamba-ssm isn't a dependency) and the encoders
    above. Running one of those costs a download and a bad paragraph, which the
    user can see; the training refusals exist because THEIR failures are silent.

    Returns (True, "") if the model is fine to use, else (False, one-sentence-reason).
    """
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    if gated:
        return False, "This model requires a HuggingFace account and approval before it can be downloaded."

    if model_type not in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return False, "This model's design isn't one this app knows how to load."

    reason_key = _UNSUPPORTED_ARCHITECTURES.get(model_type)
    if for_training and model_type in _encoder_architectures():
        reason_key = 'not-causal'
    # 'mamba' and 'not-causal' are fine-tune-only refusals; 'tokenizer' means
    # the model can't be loaded at all, so it holds on both paths.
    if reason_key and (for_training or reason_key == 'tokenizer'):
        return False, _UNSUPPORTED_REASONS[reason_key]

    if _prequantized_method(config, tags):
        return False, ("This copy of the model has already been shrunk to save memory, "
                       "which locks its weights — it can be used to write text, but not "
                       "trained further. Look for the full-size version of the same model.")

    has_weights = any(
        f.endswith('.safetensors') or f.endswith('.bin') for f in filenames
    )
    if not has_weights:
        return False, "This model doesn't provide its weights in a format this app can load."

    return True, ""


def resolve_architecture(snapshot_dir: str) -> dict:
    """
    Read a downloaded model's architecture numbers from its config.json, using
    the plain-English attribute names (works the same for GPT-2, Llama, etc. —
    HuggingFace maps each family's own names onto these automatically).
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(snapshot_dir, local_files_only=True)
    return {
        'vocab_size': config.vocab_size,
        'n_layers': config.num_hidden_layers,
        'd_model': config.hidden_size,
        'n_heads': config.num_attention_heads,
        'max_context': config.max_position_embeddings,
    }


def download_pretrained_model(
    model_name: str,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Download real pretrained GPT-2 weights from HuggingFace into a shared,
    app-level cache (config.MODELS_CACHE_DIR), so every project's fine-tune
    branch can reuse them without re-downloading.

    Args:
        model_name: a HuggingFace repo id, e.g. 'gpt2', 'gpt2-medium', 'gpt2-large'.
        progress_callback: optional callable taking one plain-language status
            string, e.g. "Downloading GPT-2 Large — 41% of 3.0 GB". May be None.

    Returns:
        The local snapshot directory containing the weights + config.

    Raises:
        RuntimeError: if the download fails (e.g. no internet), with a message
        telling the user what to check and roughly how big the download is.
    """
    from config import MODELS_CACHE_DIR

    display = _display_name(model_name)
    shared_dir = Path(MODELS_CACHE_DIR) / model_name.replace('/', '__')
    meta_file = shared_dir / 'metadata.json'

    # Reuse if this exact model is already cached — no network call at all.
    if meta_file.exists():
        try:
            snapshot_dir = json.loads(meta_file.read_text())['snapshot_dir']
        except Exception:
            snapshot_dir = None
        if snapshot_dir and Path(snapshot_dir).exists():
            if progress_callback:
                progress_callback(f"'{display}' already downloaded — reusing cached copy.")
            return snapshot_dir

    try:
        from huggingface_hub import snapshot_download
    except Exception as e:
        raise RuntimeError(
            f"Can't download '{display}': the huggingface_hub package is missing "
            f"or broken ({e}). Reinstall the app's Python dependencies and try again."
        ) from e

    if progress_callback:
        progress_callback(f"Downloading {display} ({_APPROX_SIZES.get(model_name, 'a few GB')})...")

    # Percent-and-size text used to be built here from a tqdm hook. The UI's
    # download strip (ui/bridge/download_bus.py) reads those same bytes now, and
    # two live percentages on one screen is one too many.
    # local_dir, NOT cache_dir. The default HuggingFace cache stores each file
    # as a blob plus a SYMLINK pointing at it — and Windows refuses to create
    # symlinks unless the app runs as administrator or the machine has
    # Developer Mode switched on, which no ordinary user has. It fails with
    # "WinError 1314: A required privilege is not held by the client", which
    # looks like a network error and isn't. Downloading into a plain local
    # directory writes real files and sidesteps the whole thing.
    target = shared_dir / 'snapshot'
    try:
        # online(): a dataset cache probe on another worker thread flips HF's
        # global offline flag, which used to kill this download mid-flight with
        # "OfflineModeIsEnabled". See backend/hf_mode.py.
        with hf_mode.online():
            snapshot_dir = snapshot_download(
                repo_id=model_name,
                local_dir=str(target),
                allow_patterns=_ALLOW_PATTERNS,
            )
            # A repo with no safetensors gives us a snapshot with no weights in
            # it. Rare, but it would surface much later as a confusing load error.
            if not any(Path(snapshot_dir).glob('*.safetensors')):
                snapshot_dir = snapshot_download(
                    repo_id=model_name,
                    local_dir=str(target),
                    allow_patterns=_FALLBACK_PATTERNS,
                )
    except Exception as e:
        # The real cause goes IN the message. Blaming the network for what was
        # actually a disk-permission or disk-full error sends the user off
        # checking their router for an hour.
        raise RuntimeError(
            f"Couldn't download '{display}' from HuggingFace "
            f"({_APPROX_SIZES.get(model_name, 'a few GB')}).\n\n"
            f"{type(e).__name__}: {e}\n\n"
            "If that mentions the network, check your connection and try again. "
            "If it mentions a file, folder or permission, check you have enough "
            "free disk space in your user folder."
        ) from e

    shared_dir.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps({
        'model_name': model_name,
        'snapshot_dir': snapshot_dir,
    }, indent=2))

    if progress_callback:
        progress_callback(f"'{display}' ready for fine-tuning.")

    return snapshot_dir
