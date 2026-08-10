"""model_loader — the one place that loads a trained project for inference.

Before this module existed, "load a trained model" had no home: the
Inference ViewModel borrowed the 798-line `ModelTrainer` purely as a loader,
assigning `.model` / `.optimizer` onto it from outside and inheriting its
`checkpoints/` / `logs/` `mkdir` side effects along the way. `ModelTrainer`
and the inference path also each hand-rolled their own copy of "exec
defs.py with the training dataloaders turned off".

This module is the single owner of both:
  * `exec_defs` — import a project's generated `defs.py`, optionally without
    building its training dataloaders (`BUILD_DATA=False`).
  * `load_for_inference` — regenerate `defs.py`, exec it without training
    data, load a checkpoint through the SAME LoRA-aware path `ModelTrainer`
    uses for resume, and hand back a ready-to-run model + tokenizer.

`ModelTrainer` calls into this module too (`exec_defs`, `resolve_device`,
`load_plain_state_dict`) so there is exactly one implementation of each.
"""

import importlib.util
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Optional

import torch

import backend.architecture_builder as architecture_builder
from backend.project import Project


def resolve_device(setting: str = 'auto') -> torch.device:
    """The app's 'auto|cuda|cpu' device setting -> an actual torch.device."""
    if setting == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    if setting == 'cpu':
        return torch.device('cpu')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def exec_defs(project: Project, *, build_data: bool = False,
              module_name: str = 'bylm_defs') -> ModuleType:
    """Import `project`'s generated defs.py and return the executed module.

    We cannot pass arguments into a file we exec, so the two options are SEEDED
    into the module's namespace before it runs: the templates read them with
    `globals().get(NAME, True)`, so running defs.py by hand still gets the
    documented defaults. No process-global environment variables involved.

    build_data=False skips the dataloaders (the caller only wants the model +
    tokenizer). It also turns quantization off, because a caller that isn't
    training is about to load a checkpoint into this model, and checkpoints are
    always written as ordinary uncompressed weights. Rebuilding a 4-bit model
    here would make every layer a shape mismatch. The training run is the ONLY
    caller that should honour the project's quantization setting.
    """
    defs_path = project.defs_file
    if not defs_path.exists():
        raise FileNotFoundError(
            f"defs.py not found in {project.path}. "
            "Please configure a model architecture first."
        )

    spec = importlib.util.spec_from_file_location(module_name, str(defs_path))
    module = importlib.util.module_from_spec(spec)
    # Both from one flag, deliberately -- not a typo. See the docstring: a
    # caller that isn't building the training data isn't training, and a
    # non-training caller must not build a quantized model.
    module.BUILD_DATA = build_data
    module.QUANTIZE = build_data
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_plain_state_dict(model, state: dict) -> None:
    """Load an ordinary (merged) checkpoint into `model`, LoRA-wrapped or not.

    A LoRA model's own keys read `fc1.base_layer.weight` where a plain
    checkpoint says `fc1.weight` (peft swaps the targeted layers in place), so
    loading one into the other directly fails on every single key. The
    adapter keys are deliberately left at their freshly-initialised values —
    they were already folded into the weights being loaded, so restoring them
    too would apply the same delta twice.

    `strict` stays effectively True either way: the plain path uses
    `load_state_dict`'s own default (strict=True, raises on any mismatch);
    the LoRA path raises its own RuntimeError first if anything but the
    (expected, untrained) adapter keys would be missing.
    """
    target = model.get_base_model() if hasattr(model, 'get_base_model') else model
    own = target.state_dict()
    if not any('.base_layer.' in k for k in own):
        target.load_state_dict(state)
        return

    remapped = {}
    for key in own:
        if '.lora_' in key:
            continue
        plain = key.replace('.base_layer.', '.')
        if plain in state:
            remapped[key] = state[plain]

    missing = [k for k in own if k not in remapped and '.lora_' not in k]
    if missing:
        raise RuntimeError(
            "Checkpoint does not match this model - it is missing "
            f"{len(missing)} weights (first: {missing[0]}). It was probably "
            "saved from a model with a different size or architecture."
        )
    target.load_state_dict(remapped, strict=False)


@dataclass
class LoadedModel:
    """A model + tokenizer ready to generate with, plus how to free them."""
    model: object
    tokenizer: object
    device: torch.device
    model_config: dict

    def release(self) -> None:
        """Drop the model off the GPU and hand the memory back. Safe to call
        more than once, and must never raise — it runs in cleanup paths."""
        try:
            if self.model is not None:
                self.model.to('cpu')
        except Exception:
            pass
        self.model = None
        self.tokenizer = None
        try:
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def load_for_inference(project_path, checkpoint_path, device_setting: str = 'auto',
                        regenerate_defs: bool = True) -> LoadedModel:
    """Load `checkpoint_path` from `project_path` for generation.

    regenerate_defs=True (the default) rewrites defs.py from config.json
    first, so a project created before some template fix still gets the
    current one — this is today's behaviour, kept behind a flag rather than
    silently dropped.
    """
    project = Project(project_path)
    cfg = project.read_config()
    model_config = cfg.get('model_config') or {}
    if not model_config:
        raise ValueError(
            "This project has no saved model architecture, so there is "
            "nothing to run. Finish setting it up first."
        )

    if regenerate_defs:
        architecture_builder.generate_model_file(model_config, str(project.path))

    # A separate module name from the trainer's 'bylm_defs' so an inference
    # load never stomps a module a training run is using.
    module = exec_defs(project, build_data=False, module_name='bylm_infer_defs')
    model = getattr(module, 'model', None)
    tokenizer = getattr(module, 'tokenizer', None)
    if model is None or tokenizer is None:
        raise ValueError("defs.py did not provide a model and tokenizer.")

    device = resolve_device(device_setting)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:
        load_plain_state_dict(model, checkpoint['model_state_dict'])
    model = model.to(device)

    return LoadedModel(model=model, tokenizer=tokenizer, device=device,
                        model_config=model_config)


class _HFCausalWrapper(torch.nn.Module):
    """Makes a plain HuggingFace model look like this app's own models, the
    same translation `backend/templates/block_hf.py`'s `_LogitsOnly` does for
    training (that file is a plain-text CODE TEMPLATE, never imported -- this
    is the equivalent for a ready-made model with no LoRA/training involved).

    `text_generator.generate` expects a bare logits tensor back from a normal
    call, and `(logits, past_key_values)` back when it passes `use_cache=True`
    -- but a HuggingFace model always returns a result OBJECT. This wraps that
    difference away.
    """

    def __init__(self, inner, context_window: int):
        super().__init__()
        self.inner = inner
        # text_generator falls back to this when the caller doesn't pass its
        # own ctx_len -- see block_hf.py's identical comment for why HF models
        # have nothing real to put here (RoPE models have no position table).
        from types import SimpleNamespace
        self.pos_emb = SimpleNamespace(num_embeddings=int(context_window))

    def forward(self, input_ids, past_key_values=None, use_cache=False, **_):
        out = self.inner(
            input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)
        if use_cache:
            return out.logits, out.past_key_values
        return out.logits


def load_pretrained_for_inference(repo_id: str, device_setting: str = 'auto',
                                   progress_callback=None) -> LoadedModel:
    """Load a ready-made HuggingFace model straight from the Hub -- no BYLM
    project, no checkpoint. Downloads it first if it isn't cached yet (the
    existing pretrained-model download path handles that, including the
    plain-language progress text the UI's progress strip already reads).

    Returns the SAME `LoadedModel` shape `load_for_inference` returns, so
    callers can't tell a ready-made model apart from a trained project.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from backend import hf_mode
    from backend.pretrained_manager import download_pretrained_model, resolve_architecture

    snapshot_dir = download_pretrained_model(repo_id, progress_callback)
    arch = resolve_architecture(snapshot_dir)
    context_window = int(arch.get('max_context') or 512)

    hf_model = AutoModelForCausalLM.from_pretrained(snapshot_dir, local_files_only=True)
    # The tokenizer isn't part of the weights download above, so it comes from
    # transformers' own (separately cached) fetch -- online() only so a
    # concurrent dataset probe can't flip HF offline mid-fetch (see hf_mode.py).
    with hf_mode.online():
        tokenizer = AutoTokenizer.from_pretrained(repo_id)

    device = resolve_device(device_setting)
    model = _HFCausalWrapper(hf_model, context_window).to(device)
    model.eval()

    model_config = {'repo_id': repo_id, 'context_window': context_window}
    return LoadedModel(model=model, tokenizer=tokenizer, device=device,
                        model_config=model_config)
