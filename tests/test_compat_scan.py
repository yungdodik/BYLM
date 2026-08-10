"""The two pieces of tools/compat_scan.py that can be wrong without saying so.

`_shrink` producing a model that is still full-size makes a "few-MB" sweep
download and build gigabytes; `signature` failing to collapse tracebacks turns
6 real bugs into 60 agent calls. Everything else in that file either raises
loudly or needs the network.
"""

import json

import pytest

transformers = pytest.importorskip("transformers")

from tools import compat_scan  # noqa: E402


class TestShrink:
    def test_gpt2_legacy_field_names_are_reached(self):
        # GPT-2 stores n_layer/n_embd/n_head, not the standard names. transformers
        # maps them via attribute_map -- if that ever stops working, the sweep
        # would quietly build the full 124M model instead of a few-MB one.
        cfg = compat_scan._shrink(transformers.GPT2Config())
        assert cfg.n_layer == compat_scan.DEPTH
        assert cfg.n_embd <= compat_scan.TARGET_HIDDEN

    def test_vocab_is_left_alone(self):
        # Deliberate: BYLM reads vocab_size from the tokenizer and the fine-tune
        # path needs it to match the base model's embedding table.
        cfg = transformers.GPT2Config()
        original = cfg.vocab_size
        assert compat_scan._shrink(cfg).vocab_size == original

    def test_head_count_is_preserved(self):
        # The whole fix: shrink SIZES, never COUNTS. hidden == heads * head_dim
        # has to still hold, which is what broke phi3/gptj/deepseek before.
        cfg = transformers.GPT2Config()
        heads = cfg.n_head
        shrunk = compat_scan._shrink(cfg)
        assert shrunk.n_head == heads
        assert shrunk.n_embd % heads == 0

    def test_every_dimension_shrinks_by_the_same_factor(self):
        # rotary_dim at 64 against a head_dim of 32 was the '32 vs 64' error.
        # _shrink mutates in place, so the originals must be read first.
        cfg = transformers.GPTJConfig()
        hidden, rotary = cfg.n_embd, cfg.rotary_dim
        head_dim = hidden // cfg.n_head
        shrunk = compat_scan._shrink(cfg)
        factor = hidden // shrunk.n_embd
        assert factor > 1, "nothing was shrunk"
        assert shrunk.rotary_dim == rotary // factor
        assert shrunk.n_embd // shrunk.n_head == head_dim // factor

    def test_read_only_field_does_not_raise(self):
        # Falcon exposes head_dim as a property with no setter; it derives from
        # hidden_size/heads and so follows the shrink on its own.
        cfg = compat_scan._shrink(transformers.FalconConfig())
        assert cfg.hidden_size <= compat_scan.TARGET_HIDDEN

    def test_per_layer_lists_are_cut_to_the_new_depth(self):
        # `layer_types` has one entry per layer; leaving it full-length made the
        # config self-check reject 4 architectures ("must equal layer types").
        cfg = transformers.GPT2Config()
        cfg.layer_types = ['full_attention'] * cfg.n_layer
        assert len(compat_scan._shrink(cfg).layer_types) == compat_scan.DEPTH

    def test_absent_fields_are_not_invented(self):
        cfg = compat_scan._shrink(transformers.GPT2Config())
        assert not hasattr(cfg, 'num_local_experts')

    @pytest.mark.parametrize('name', ['GPT2Config', 'GPTJConfig', 'LlamaConfig',
                                       'MistralConfig', 'FalconConfig'])
    def test_shrunk_model_builds_and_runs(self, name):
        torch = pytest.importorskip("torch")
        cfg = compat_scan._shrink(getattr(transformers, name)())
        model = transformers.AutoModelForCausalLM.from_config(cfg)
        params = sum(p.numel() for p in model.parameters())
        # Embeddings dominate at this size; the transformer itself is tiny.
        assert params < 60_000_000, f"{name}: {params} params is not a small probe"
        out = model(input_ids=torch.zeros(1, 4, dtype=torch.long))
        assert out.logits.shape[-1] == cfg.vocab_size


class TestSignature:
    def test_same_bug_different_models_groups_together(self):
        a = {'stage': 'lora', 'traceback': 'File "/x/peft/mapping.py", line 41\nValueError: bad'}
        b = {'stage': 'lora', 'traceback': 'File "/y/peft/mapping.py", line 907\nValueError: bad'}
        assert compat_scan.signature(a) == compat_scan.signature(b)

    def test_different_stages_stay_apart(self):
        tb = 'RuntimeError: boom'
        assert compat_scan.signature({'stage': 'lora', 'traceback': tb}) \
            != compat_scan.signature({'stage': 'reload', 'traceback': tb})

    def test_falls_back_to_error_when_there_is_no_traceback(self):
        assert compat_scan.signature({'stage': 'timeout', 'error': 'gave up'})


def test_triage_runs_on_a_results_file(tmp_path, capsys):
    path = tmp_path / 'r.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in [
        {'repo': 'a', 'model_type': 'llama', 'status': 'ok', 'stage': '', 'error': ''},
        {'repo': 'b', 'model_type': 'qwen2', 'status': 'fail', 'stage': 'lora',
         'error': 'ValueError: x', 'traceback': 'ValueError: x'},
        {'repo': 'c', 'model_type': 'gemma', 'status': 'fail', 'stage': 'lora',
         'error': 'ValueError: x', 'traceback': 'ValueError: x'},
    ]), encoding='utf-8')

    compat_scan.triage(path)
    out = capsys.readouterr().out
    assert '1 distinct failure signature' in out       # the two failures merged
    assert 'qwen2, gemma' in out or 'gemma, qwen2' in out
    assert 'llama' in out.split('verified working')[1]
