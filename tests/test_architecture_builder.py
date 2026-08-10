"""
Unit tests for ArchitectureBuilder.
"""

import json
import math
import pytest
from pathlib import Path
from backend import architecture_builder


@pytest.fixture
def builder():
    return architecture_builder


@pytest.fixture
def tiny_config():
    return {
        'arch_type': 'gpt2',
        'vocab_size': 1000,
        'n_layers': 2,
        'd_model': 64,
        'n_heads': 4,
        'context_window': 32,
    }


class TestGetAvailableArchitectures:
    def test_returns_non_empty_dict(self, builder):
        archs = builder.get_available_architectures()
        assert isinstance(archs, dict)
        assert len(archs) >= 1

    def test_gpt2_present(self, builder):
        assert 'gpt2' in builder.get_available_architectures()

    def test_each_arch_has_name_and_description(self, builder):
        for key, info in builder.get_available_architectures().items():
            assert 'name' in info
            assert 'description' in info


class TestGetSizePresets:
    def test_returns_dict(self, builder):
        presets = builder.get_size_presets()
        assert isinstance(presets, dict)
        assert len(presets) >= 1

    def test_each_preset_has_required_keys(self, builder):
        for key, info in builder.get_size_presets().items():
            for field in ('n_layers', 'd_model', 'n_heads', 'context_window'):
                assert field in info, f"Preset '{key}' missing '{field}'"


class TestValidateConfig:
    def test_valid_config_passes(self, builder, tiny_config):
        is_valid, errors = builder.validate_config(tiny_config)
        assert is_valid
        assert errors == []

    def test_d_model_not_divisible_by_n_heads_fails(self, builder):
        cfg = {'vocab_size': 1000, 'n_layers': 2,
               'd_model': 65, 'n_heads': 4, 'context_window': 32}
        is_valid, errors = builder.validate_config(cfg)
        assert not is_valid
        assert any('divisible' in e for e in errors)

    def test_zero_layers_fails(self, builder):
        cfg = {'vocab_size': 1000, 'n_layers': 0,
               'd_model': 64, 'n_heads': 4, 'context_window': 32}
        is_valid, errors = builder.validate_config(cfg)
        assert not is_valid

    def test_tiny_vocab_fails(self, builder):
        cfg = {'vocab_size': 5, 'n_layers': 2,
               'd_model': 64, 'n_heads': 4, 'context_window': 32}
        is_valid, errors = builder.validate_config(cfg)
        assert not is_valid


class TestGenerateModelFile:
    def test_creates_defs_py(self, builder, tiny_config, tmp_path):
        cfg_data = {'model_config': tiny_config, 'hyperparameters': {}}
        (tmp_path / 'config.json').write_text(json.dumps(cfg_data))

        result_path = builder.generate_model_file(tiny_config, str(tmp_path))

        assert Path(result_path).exists()
        assert Path(result_path).name == 'defs.py'
        assert 'GPTDecoder' in Path(result_path).read_text()

    def test_invalid_config_raises(self, builder, tmp_path):
        bad_cfg = {'arch_type': 'gpt2', 'vocab_size': 1000,
                   'n_layers': 2, 'd_model': 65, 'n_heads': 4,
                   'context_window': 32}
        with pytest.raises(ValueError):
            builder.generate_model_file(bad_cfg, str(tmp_path))

    def test_defs_honors_advanced_hyperparameters(self, builder, tiny_config, tmp_path):
        """The generated defs.py must actually USE the advanced settings (they
        were hard-coded/ignored before) and stay syntactically valid."""
        import py_compile
        hp = {"optimizer": "sgd", "scheduler": "cosine", "warmup_steps": 50,
              "weight_decay": 0.05, "seed": 123, "use_validation": False,
              "gradient_accumulation_steps": 2}
        (tmp_path / 'config.json').write_text(
            json.dumps({'model_config': tiny_config, 'hyperparameters': hp}))
        path = builder.generate_model_file(tiny_config, str(tmp_path))
        src = Path(path).read_text()

        assert "torch.optim.SGD" in src            # optimizer choice honored
        assert "manual_seed" in src                # seed honored
        assert "scheduler" in src                  # a scheduler object is defined
        assert "LambdaLR" in src                   # cosine/linear build one
        assert "use_validation" in src             # validation toggle honored
        # Must compile (catches any syntax error in the generated code).
        py_compile.compile(path, doraise=True)

    # The padding mask and the BUILD_DATA guard are checked by EXECUTING a real
    # generated defs.py, not by grepping it: see tests/test_instruct_masking.py
    # (labels) and TestGeneratedCodeActuallyRuns below (data_train is None).

    def test_defs_constant_scheduler_leaves_none(self, builder, tiny_config, tmp_path):
        hp = {"optimizer": "adamw", "scheduler": "constant"}
        (tmp_path / 'config.json').write_text(
            json.dumps({'model_config': tiny_config, 'hyperparameters': hp}))
        path = builder.generate_model_file(tiny_config, str(tmp_path))
        src = Path(path).read_text()
        assert "torch.optim.AdamW" in src
        import py_compile
        py_compile.compile(path, doraise=True)


# ---------------------------------------------------------------------------
# Actually RUNNING the generated code.
#
# Everything above only compiles the generated source and greps it for strings.
# That catches syntax errors and nothing else: a template that compiles happily
# but blows up on import — a bad key, a renamed attribute, a broken LoRA wrap —
# reaches the user as a failed training run. These tests import it for real.
# ---------------------------------------------------------------------------

def _write_tokenizer(project: Path, vocab_size: int):
    """A minimal but genuine tokenizer, laid out exactly as the app writes it."""
    from tokenizers import Tokenizer, models
    tok_dir = project / 'tokenizer'
    tok_dir.mkdir(parents=True, exist_ok=True)

    vocab = {'[UNK]': 0, '[PAD]': 1, '[BOS]': 2, '[EOS]': 3}
    for i in range(4, vocab_size):
        vocab[f'w{i}'] = i
    Tokenizer(models.WordLevel(vocab, unk_token='[UNK]')).save(
        str(tok_dir / 'tokenizer.json'))
    (tok_dir / 'metadata.json').write_text(json.dumps(
        {'source': 'custom', 'type': 'wordlevel', 'vocab_size': vocab_size}))


def _import_defs(path: str, name: str):
    """Import a generated defs.py the way InferenceVM does — weights only."""
    import sys
    from backend.model_loader import exec_defs
    from backend.project import Project

    try:
        return exec_defs(Project(Path(path).parent), build_data=False,
                          module_name=name)
    finally:
        sys.modules.pop(name, None)


def _setup_project(builder, tiny_config, tmp_path, base_source='scratch', **extra):
    cfg = dict(tiny_config, base_source=base_source, **extra)
    (tmp_path / 'config.json').write_text(json.dumps(
        {'model_config': cfg, 'hyperparameters': {'learning_rate': 1e-3}}))
    _write_tokenizer(tmp_path, tiny_config['vocab_size'])
    return builder.generate_model_file(cfg, str(tmp_path))


class TestGeneratedCodeActuallyRuns:
    def test_scratch_defs_import_and_run_a_forward_pass(self, builder, tiny_config,
                                                        tmp_path):
        import torch
        path = _setup_project(builder, tiny_config, tmp_path)
        defs = _import_defs(path, 'bylm_test_scratch')

        assert defs.model is not None
        assert defs.optimizer is not None
        assert defs.tokenizer is not None
        assert defs.data_train is None, "build_data=False must skip the dataloaders"

        out = defs.model(input_ids=torch.randint(0, tiny_config['vocab_size'], (2, 8)))
        assert out.shape == (2, 8, tiny_config['vocab_size'])

    def test_a_fresh_model_starts_near_the_random_guessing_loss(
            self, builder, tiny_config, tmp_path):
        """An untrained model knows nothing, so its loss must be about
        ln(vocab_size) -- the cost of guessing uniformly. Much higher means the
        weights start too large and early training is wasted shrinking them
        (the v0.7.x bug: nn.Embedding's default N(0,1) init, tied to lm_head)."""
        import torch
        path = _setup_project(builder, tiny_config, tmp_path)
        defs = _import_defs(path, 'bylm_test_init')

        vocab = tiny_config['vocab_size']
        ids = torch.randint(0, vocab, (4, 16))
        logits = defs.model(input_ids=ids)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, vocab), ids.reshape(-1)).item()

        assert loss < math.log(vocab) * 1.5, (
            f"fresh model starts at loss {loss:.1f}, expected about "
            f"{math.log(vocab):.1f}")

    def test_the_optimizer_only_holds_parameters_that_actually_train(
            self, builder, tiny_config, tmp_path):
        path = _setup_project(builder, tiny_config, tmp_path)
        defs = _import_defs(path, 'bylm_test_opt')

        in_optimizer = sum(p.numel() for g in defs.optimizer.param_groups
                           for p in g['params'])
        trainable = sum(p.numel() for p in defs.model.parameters() if p.requires_grad)
        assert in_optimizer == trainable

    def test_lora_defs_load_a_base_checkpoint_and_freeze_it(self, builder,
                                                            tiny_config, tmp_path):
        """The own-model fine-tune path, end to end: build, save, reload, wrap."""
        import torch
        pytest.importorskip('peft')

        # 1. a finished "previous project" whose weights we will fine-tune
        base_dir = tmp_path / 'base'
        base_dir.mkdir()
        base_defs = _import_defs(
            _setup_project(builder, tiny_config, base_dir), 'bylm_test_base')
        ckpt = base_dir / 'base.pth'
        torch.save({'model_state_dict': base_defs.model.state_dict()}, ckpt)
        reference = dict(base_defs.model.state_dict())

        # 2. a new project that fine-tunes it
        new_dir = tmp_path / 'new'
        new_dir.mkdir()
        path = _setup_project(builder, tiny_config, new_dir,
                              base_source='checkpoint',
                              base_checkpoint=str(ckpt),
                              lora={'r': 4, 'alpha': 8, 'dropout': 0.0})
        defs = _import_defs(path, 'bylm_test_lora')

        assert hasattr(defs.model, 'merge_adapter'), "model was not LoRA-wrapped"

        trainable = [n for n, p in defs.model.named_parameters() if p.requires_grad]
        assert trainable and all('lora_' in n for n in trainable), \
            f"the pretrained weights must stay frozen, got: {trainable[:3]}"

        # the base weights are the ones we saved, not a fresh random model
        loaded = defs.model.get_base_model().state_dict()
        assert torch.allclose(loaded['tok_emb.weight'], reference['tok_emb.weight'])

        out = defs.model(input_ids=torch.randint(0, tiny_config['vocab_size'], (2, 8)))
        assert out.shape == (2, 8, tiny_config['vocab_size'])

    def test_hf_defs_wrap_real_pretrained_weights(self, builder, tmp_path):
        """The ready-made-model path, against REAL GPT-2 weights.

        Skipped unless gpt2 is already in the HuggingFace cache — this must
        never trigger a download, so CI just skips it.
        """
        import torch
        pytest.importorskip('peft')
        hub = pytest.importorskip('huggingface_hub')
        from transformers import AutoTokenizer

        try:
            snapshot = hub.snapshot_download('gpt2', local_files_only=True)
        except Exception:
            pytest.skip('gpt2 is not cached locally; refusing to download')

        mc = {'arch_type': 'gpt2', 'vocab_size': 50257, 'n_layers': 12,
              'd_model': 768, 'n_heads': 12, 'context_window': 1024,
              'base_source': 'hf', 'base_model_name': 'gpt2',
              'base_snapshot_dir': snapshot,
              'lora': {'r': 4, 'alpha': 8, 'dropout': 0.0}}
        (tmp_path / 'config.json').write_text(json.dumps(
            {'model_config': mc, 'hyperparameters': {}}))
        AutoTokenizer.from_pretrained(snapshot).save_pretrained(
            str(tmp_path / 'tokenizer'))
        (tmp_path / 'tokenizer' / 'metadata.json').write_text(json.dumps(
            {'source': 'pretrained', 'model_name': 'gpt2', 'vocab_size': 50257}))

        defs = _import_defs(builder.generate_model_file(mc, str(tmp_path)),
                            'bylm_test_hf')

        trainable = [n for n, p in defs.model.named_parameters() if p.requires_grad]
        assert trainable and all('lora_' in n for n in trainable), \
            'the pretrained weights must stay frozen'

        # Driven exactly as ModelTrainer.train_epoch does: model(**batch) with
        # BOTH keys. A HuggingFace model would return an object here, and would
        # shift the labels a second time — the wrapper must prevent both.
        batch = {'input_ids': torch.randint(0, 50257, (2, 8)),
                 'labels': torch.randint(0, 50257, (2, 8))}
        out = defs.model(**batch)
        assert isinstance(out, torch.Tensor), \
            f'training loop needs a raw tensor, got {type(out).__name__}'
        assert out.shape == (2, 8, 50257)

        # And the checkpoint it would save is an ordinary GPT-2 one.
        sd = defs.model.plain_state_dict()
        assert not [k for k in sd if 'lora' in k or 'base_layer' in k]
        assert sd['transformer.h.0.attn.c_attn.weight'].shape == (768, 2304)

    def test_hf_defs_wrap_real_llama_pretrained_weights(self, builder, tmp_path):
        """The ready-made-model path against a REAL Llama-family model.

        Llama has no GPT-2-style fused `c_attn` / Conv1D layers, and no
        `transformer.wpe` position table (it uses RoPE instead) -- this is
        what catches a fine-tuning template that only ever worked for GPT-2.

        Skipped unless the tiny model is already in the HuggingFace cache —
        this must never trigger a download, so CI just skips it.
        """
        import torch
        pytest.importorskip('peft')
        hub = pytest.importorskip('huggingface_hub')
        from transformers import AutoTokenizer

        repo = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
        try:
            snapshot = hub.snapshot_download(repo, local_files_only=True)
        except Exception:
            pytest.skip(f'{repo} is not cached locally; refusing to download')

        mc = {'arch_type': 'gpt2', 'vocab_size': 32000, 'n_layers': 2,
              'd_model': 16, 'n_heads': 4, 'context_window': 32,
              'base_source': 'hf', 'base_model_name': repo,
              'base_snapshot_dir': snapshot,
              'lora': {'r': 4, 'alpha': 8, 'dropout': 0.0}}
        (tmp_path / 'config.json').write_text(json.dumps(
            {'model_config': mc, 'hyperparameters': {}}))
        AutoTokenizer.from_pretrained(snapshot).save_pretrained(
            str(tmp_path / 'tokenizer'))
        (tmp_path / 'tokenizer' / 'metadata.json').write_text(json.dumps(
            {'source': 'pretrained', 'model_name': repo, 'vocab_size': 32000}))

        defs = _import_defs(builder.generate_model_file(mc, str(tmp_path)),
                            'bylm_test_hf_llama')

        # LoRA actually found something to attach to (target_modules=None
        # resolving via peft's model_type lookup for 'llama').
        trainable = [n for n, p in defs.model.named_parameters() if p.requires_grad]
        assert trainable and all('lora_' in n for n in trainable), \
            'the pretrained weights must stay frozen'

        # No transformer.wpe here -- the RoPE fallback must have kicked in
        # instead of raising AttributeError building the wrapper.
        assert defs.model.pos_emb.num_embeddings == 32

        batch = {'input_ids': torch.randint(0, 32000, (2, 8)),
                 'labels': torch.randint(0, 32000, (2, 8))}
        out = defs.model(**batch)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (2, 8, 32000)

        # Llama's linear layers are ordinary nn.Linear, [out_features,
        # in_features] -- unlike GPT-2's Conv1D, this must come back
        # UNTRANSPOSED. up_proj (16 -> 64) is non-square, so a wrong
        # transpose here would show up as a shape mismatch, not silently.
        sd = defs.model.plain_state_dict()
        assert not [k for k in sd if 'lora' in k or 'base_layer' in k]
        assert sd['model.layers.0.mlp.up_proj.weight'].shape == (64, 16)

    def test_hf_defs_quantized_plain_state_dict_orientation(self, builder, tmp_path):
        """THE landmine test: a quantized (QLoRA) base must not get transposed
        unless it genuinely is GPT-2-style Conv1D.

        HuggingFace transposes a Conv1D layer's weight before bitsandbytes
        quantizes it (bitsandbytes only understands the standard Linear
        [out, in] layout) and records the original class on `.source_cls`.
        `plain_state_dict()`'s quantized path must undo that transpose only
        when `.source_cls` really was Conv1D -- flipping an ordinary Linear
        weight back would silently save it transposed. This round-trips a
        real 4-bit Llama base and checks both shape and values against an
        unquantized reference, so a wrong transpose is caught even on a
        square weight (numbers would mismatch) and a non-square one (shape
        would mismatch).
        """
        import torch
        pytest.importorskip('peft')
        pytest.importorskip('bitsandbytes')
        hub = pytest.importorskip('huggingface_hub')
        if not torch.cuda.is_available():
            pytest.skip('4-bit quantization needs a CUDA GPU')
        from transformers import AutoTokenizer, AutoModelForCausalLM

        repo = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
        try:
            snapshot = hub.snapshot_download(repo, local_files_only=True)
        except Exception:
            pytest.skip(f'{repo} is not cached locally; refusing to download')

        # Ground truth: the real, unquantized weight.
        ref_weight = AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True
        ).state_dict()['model.layers.0.mlp.up_proj.weight'].clone()

        mc = {'arch_type': 'gpt2', 'vocab_size': 32000, 'n_layers': 2,
              'd_model': 16, 'n_heads': 4, 'context_window': 32,
              'base_source': 'hf', 'base_model_name': repo,
              'base_snapshot_dir': snapshot,
              'lora': {'r': 4, 'alpha': 8, 'dropout': 0.0}}
        (tmp_path / 'config.json').write_text(json.dumps(
            {'model_config': mc, 'hyperparameters': {'quantization': '4bit'}}))
        AutoTokenizer.from_pretrained(snapshot).save_pretrained(
            str(tmp_path / 'tokenizer'))
        (tmp_path / 'tokenizer' / 'metadata.json').write_text(json.dumps(
            {'source': 'pretrained', 'model_name': repo, 'vocab_size': 32000}))

        defs = _import_defs(builder.generate_model_file(mc, str(tmp_path)),
                            'bylm_test_hf_quant')
        sd = defs.model.plain_state_dict()
        saved = sd['model.layers.0.mlp.up_proj.weight']

        assert saved.shape == ref_weight.shape, (
            f"came back {tuple(saved.shape)}, expected {tuple(ref_weight.shape)} "
            "-- the quantized-path transpose is gated wrong for a Linear base")
        # 4-bit quantization is lossy, so this is a loose tolerance -- it's
        # here to catch a wrong transpose that a shape check alone would miss
        # were this weight square.
        assert torch.allclose(saved.cpu(), ref_weight, atol=0.5)

    def test_an_unknown_base_source_is_rejected(self, builder, tiny_config, tmp_path):
        with pytest.raises(ValueError, match='base_source'):
            builder.generate_model_file(
                dict(tiny_config, base_source='telepathy'), str(tmp_path))

    @pytest.mark.parametrize('base_source', ['scratch', 'checkpoint', 'hf'])
    def test_every_base_source_ends_with_the_shared_tail(self, builder, base_source):
        """The padding mask, the NaN guard and the BUILD_DATA guard all live in
        the shared tail, so every base_source must get that tail VERBATIM.

        A block that grew its own copy of any of them would drift: losing the
        padding mask reproduces the v0.7.1 bug where loss looks great and
        generation returns an empty string. What the tail's rules actually DO is
        tested by executing a generated defs.py (tests/test_instruct_masking.py).
        """
        tail = (Path(builder.__file__).parent / 'templates' / 'defs_tail.py'
                ).read_text(encoding='utf-8')
        assert builder._gpt2_defs_content(base_source).endswith(tail)
