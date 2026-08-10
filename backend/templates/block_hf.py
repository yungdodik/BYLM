

# Fine-tuning a ready-made model: load the weights someone else already trained
# on a lot of text, keep them frozen, and train small "adapter" layers on top.
# Optionally the frozen weights are stored in a compressed 4-bit or 8-bit form,
# which is what makes a big model fit in a small graphics card. That combination
# is what people call QLoRA.
from types import SimpleNamespace

from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

_snapshot = _mc.get('base_snapshot_dir') or _mc.get('base_model_name', 'gpt2')
_quant = str(_hp.get('quantization', 'none')).lower()

# The 4-bit/8-bit memory saver is a TRAINING setting, not a property of the
# saved file: _plain_state_dict() writes ordinary uncompressed weights. So
# anything that execs this file just to load a checkpoint (Inference, Export)
# must build an ORDINARY model, or load_state_dict tries to push real numbers
# into packed 4-bit buffers and fails on every layer -- "size mismatch ...
# torch.Size([401408, 1])", i.e. exactly half the elements in one column.
# QUANTIZE is seeded by model_loader.exec_defs; see the top of this file.
if not QUANTIZE:
    _quant = 'none'

_load_kwargs = {}
if _quant in ('4bit', '8bit') and not torch.cuda.is_available():
    print("[BYLM] The 4-bit/8-bit memory saver needs a graphics card. "
          "Training will run at normal size on your processor instead.")
elif _quant in ('4bit', '8bit'):
    try:
        import bitsandbytes as _bnb_check  # noqa: F401
    except Exception:
        print("[BYLM] The 4-bit/8-bit memory saver isn't installed, so the "
              "model will be loaded at normal size. If it doesn't fit, choose "
              "a smaller model or a smaller batch size.")
        _quant = 'none'

if _quant in ('4bit', '8bit'):
    from transformers import BitsAndBytesConfig
    if _quant == '4bit':
        _load_kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
                if torch.cuda.is_bf16_supported() else torch.float16,
        )
    else:
        _load_kwargs['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True)
    _load_kwargs['device_map'] = {'': 0}

# local_files_only: the weights were downloaded by the wizard. Never reach for
# the network in the middle of a training run or a generate.
_hf_model = AutoModelForCausalLM.from_pretrained(
    _snapshot, local_files_only=True, **_load_kwargs)

_is_quantized = bool(_load_kwargs)
if _is_quantized:
    # prepare_model_for_kbit_training already turns gradient checkpointing on
    # or off for us (it's the one that freezes the base weights first) -- so
    # just tell it what we want instead of also calling
    # gradient_checkpointing_enable() ourselves, which would double-enable it.
    from peft import prepare_model_for_kbit_training
    _hf_model = prepare_model_for_kbit_training(
        _hf_model,
        use_gradient_checkpointing=GRAD_CKPT,
        gradient_checkpointing_kwargs={'use_reentrant': False},
    )
elif GRAD_CKPT:
    # Non-quantized path: nothing else has turned checkpointing on, so do it
    # ourselves, before wrapping the model in LoRA adapters.
    _hf_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={'use_reentrant': False})

_lora = _mc.get('lora', {})


def _make_lora_model(_base_model):
    # target_modules=None asks peft to look up which layers to attach
    # adapters to from the model's own architecture name (its "model_type"),
    # which covers most families -- GPT-2's fused 'c_attn', Llama/Mistral/
    # Qwen's separate q/k/v/o projections, and so on. A handful of newer
    # architectures aren't in that lookup table yet and raise ValueError; for
    # those, "all-linear" tells peft to just attach to every plain linear
    # layer it can find, which works on any architecture.
    _cfg_kwargs = dict(
        r=int(_lora.get('r', 8)),
        lora_alpha=int(_lora.get('alpha', 16)),
        lora_dropout=float(_lora.get('dropout', 0.05)),
        bias='none',
        task_type='CAUSAL_LM',
    )
    try:
        return get_peft_model(_base_model, LoraConfig(target_modules=None, **_cfg_kwargs))
    except ValueError:
        return get_peft_model(_base_model, LoraConfig(target_modules='all-linear', **_cfg_kwargs))


_hf_model = _make_lora_model(_hf_model)


class _LogitsOnly(nn.Module):
    """Makes a HuggingFace model behave like this app's own models.

    Two things differ. It returns a result OBJECT rather than a plain tensor,
    which the training loop cannot index into; and given `labels` it computes
    its own shifted loss -- but our batches are ALREADY shifted by _collate, so
    letting it see them would train on targets shifted twice. Both are handled
    by simply dropping `labels` and handing back the raw numbers.
    """

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        # Generation reads the context length off this, same as GPTDecoder.
        # GPT-2 has a real learned position-embedding table (`transformer.wpe`)
        # whose size IS its context window. Newer architectures (Llama,
        # Mistral, Qwen...) place position information into the attention math
        # itself (RoPE) instead of a lookup table, so there's nothing to grab
        # -- hand back a stand-in that only carries the number text_generator
        # actually reads (`.num_embeddings`), taken from the project's own
        # configured context length.
        _base_transformer = getattr(inner.get_base_model(), 'transformer', None)
        _wpe = getattr(_base_transformer, 'wpe', None)
        if _wpe is not None:
            self.pos_emb = _wpe
        else:
            self.pos_emb = SimpleNamespace(num_embeddings=int(_mc.get('context_window', 512)))

    def forward(self, input_ids, labels=None, past_key_values=None, use_cache=False, **_):
        # HuggingFace models already know how to reuse past key/values --
        # just forward the cache kwargs instead of swallowing them, and hand
        # back the same (logits, presents) shape the scratch model uses.
        out = self.inner(
            input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)
        if use_cache:
            return out.logits, out.past_key_values
        return out.logits

    def state_dict(self, *a, **kw):
        return self.inner.state_dict(*a, **kw)

    def load_state_dict(self, sd, strict=True):
        return self.inner.load_state_dict(sd, strict=strict)

    def get_base_model(self):
        return self.inner.get_base_model()

    def plain_state_dict(self):
        """Weights as an ordinary model would store them.

        Folding the adapters in is enough for a normal run. A 4-bit base is
        harder: the frozen weights are physically stored as packed bytes, so
        they have to be unpacked back into real numbers first -- and, for a
        GPT-2-style Conv1D base, un-transposed back to how it stores weights.
        """
        if not _is_quantized:
            self.inner.merge_adapter()
            try:
                return {k.replace('.base_layer.', '.'): v.detach().clone()
                        for k, v in self.inner.get_base_model().state_dict().items()
                        if '.lora_' not in k}
            finally:
                self.inner.unmerge_adapter()

        import bitsandbytes as _bnb
        from transformers.pytorch_utils import Conv1D as _Conv1D
        # peft's own helper, which understands BOTH Params4bit and the 8-bit
        # Int8Params (weight * SCB / 127, with the newer bitsandbytes API when
        # present). Hand-rolling the 8-bit case is how it got left out entirely.
        from peft.utils.integrations import dequantize_bnb_weight as _dequant

        def _unpack(_layer):
            # getattr, not _layer.weight: this runs over EVERY module, and most
            # of them (the model itself included) have no weight at all.
            _q = getattr(_layer, 'weight', None)
            if not isinstance(_q, (_bnb.nn.Params4bit, _bnb.nn.Int8Params)):
                return None
            return _dequant(_q, state=getattr(_layer, 'state', None)).float()

        # The adapters have to be folded in, or the saved checkpoint is the
        # FROZEN BASE model and the entire fine-tune is thrown away silently --
        # loss falls, training looks perfect, and the exported model behaves
        # exactly like the one you started with.
        #
        # NOT via merge_adapter(): merging into a 4-bit layer dequantizes, adds
        # the delta and RE-QUANTIZES, so the checkpoint loses precision the
        # moment it is written, and the matching unmerge() leaves the model
        # you are still training slightly degraded after every save. peft warns
        # about that round trip itself. The checkpoint is plain float32 anyway,
        # so unpack once and add the delta at full precision instead.
        _base = self.inner.get_base_model()
        _adapter = getattr(self.inner, 'active_adapter', 'default')
        if isinstance(_adapter, (list, tuple)):
            _adapter = _adapter[0] if _adapter else 'default'
        _out = {}
        for _name, _mod in _base.named_modules():
            _wrapped = getattr(_mod, 'base_layer', None)
            if _wrapped is None:
                continue
            _d = _unpack(_wrapped)
            if _d is None:
                continue
            # get_delta_weight returns scaling * B @ A already in this layer's
            # own orientation, so it lines up with the dequantized weight.
            _d = _d + _mod.get_delta_weight(_adapter).float().to(_d.device)
            if issubclass(getattr(_wrapped, 'source_cls', object), _Conv1D):
                _d = _d.T
            _out[_name + '.weight'] = _d.contiguous().cpu()

        # Quantized layers peft did NOT adapt: unpack, nothing to fold in.
        # The `in _out` guard matters -- an adapted layer appears here a SECOND
        # time as its own inner `.base_layer`, under the same stripped key, and
        # would otherwise overwrite the folded weights with the frozen ones and
        # silently undo the fold above.
        for _name, _mod in _base.named_modules():
            if _name.replace('.base_layer', '') + '.weight' not in _out:
                _d = _unpack(_mod)
                if _d is None:
                    continue
                # HuggingFace transposes a Conv1D layer's weight before handing
                # it to bitsandbytes (bitsandbytes only understands the usual
                # Linear [out, in] layout), and records the layer's original
                # class on `.source_cls`. So what dequantizing hands back is
                # ALWAYS in Linear orientation -- undo that transpose only for
                # a base model that genuinely used GPT-2-style Conv1D layers.
                # Any ordinary nn.Linear model was never flipped going in, so
                # flipping it coming out would silently save every weight
                # transposed -- wrong numbers, no error, until inference
                # produces gibberish or (on non-square weights) a confusing
                # "wrong size" error much later.
                if issubclass(getattr(_mod, 'source_cls', object), _Conv1D):
                    _d = _d.T
                _out[_name.replace('.base_layer', '') + '.weight'] = _d.contiguous().cpu()
        for _k, _v in _base.state_dict().items():
            _kk = _k.replace('.base_layer.', '.')
            if '.lora_' in _k or _kk in _out:
                continue
            _out[_kk] = _v.detach().float().cpu()
        return _out


model = _LogitsOnly(_hf_model)
