"""KV-cache contract: feeding tokens one at a time with a cache must produce
the exact same numbers as one full forward pass over the whole sequence, and
the no-cache call must still return a bare tensor (training depends on that).

Builds a real tiny project the same way test_inference_load.py does: a real
tokenizer, a real generated defs.py, imported with build_data=False so it
doesn't try to build a training dataset.
"""
import json
import sys
from pathlib import Path

import torch

from backend import architecture_builder
from tests.test_architecture_builder import _write_tokenizer, _import_defs

TINY_CONFIG = {
    'arch_type': 'gpt2', 'vocab_size': 100, 'n_layers': 2, 'd_model': 16,
    'n_heads': 2, 'context_window': 16,
}


def _make_defs(tmp_path, name):
    project = tmp_path / "proj"
    project.mkdir()
    (project / 'config.json').write_text(json.dumps(
        {'model_config': TINY_CONFIG, 'hyperparameters': {}}))
    _write_tokenizer(project, TINY_CONFIG['vocab_size'])
    architecture_builder.generate_model_file(TINY_CONFIG, str(project))
    return _import_defs(str(project / 'defs.py'), name)


def test_cached_step_by_step_generation_matches_a_full_forward_pass(tmp_path):
    defs = _make_defs(tmp_path, 'bylm_test_kv_cache')
    model = defs.model
    model.eval()

    torch.manual_seed(0)
    ids = torch.randint(0, TINY_CONFIG['vocab_size'], (1, 6))

    with torch.no_grad():
        full_logits = model(input_ids=ids)
        assert isinstance(full_logits, torch.Tensor), \
            "use_cache=False must return a bare tensor, training relies on it"

        # Same sequence, fed one token at a time through the cache.
        past = None
        step_logits = None
        for t in range(ids.shape[1]):
            step_logits, past = model(
                input_ids=ids[:, t:t + 1], past=past, use_cache=True)

    assert torch.allclose(full_logits[:, -1, :], step_logits[:, -1, :], atol=1e-5), \
        f"cached generation diverged, max diff " \
        f"{(full_logits[:, -1, :] - step_logits[:, -1, :]).abs().max():.2e}"


def test_prompt_then_one_token_matches(tmp_path):
    """The shape generation actually uses: the whole prompt in one go, then one
    token at a time. Exercises a cached step where the prompt was longer than a
    single token — the case the shifted attention mask has to get right."""
    defs = _make_defs(tmp_path, 'bylm_test_kv_cache_prompt')
    model = defs.model
    model.eval()

    torch.manual_seed(0)
    ids = torch.randint(0, TINY_CONFIG['vocab_size'], (1, 7))

    with torch.no_grad():
        full_logits = model(input_ids=ids)
        # 4 tokens of "prompt", then the remaining 3 one at a time.
        step_logits, past = model(input_ids=ids[:, :4], use_cache=True)
        assert torch.allclose(full_logits[:, :4, :], step_logits, atol=1e-5), \
            "the first chunk must match a plain forward pass over the same tokens"
        for t in range(4, ids.shape[1]):
            step_logits, past = model(
                input_ids=ids[:, t:t + 1], past=past, use_cache=True)

    assert torch.allclose(full_logits[:, -1, :], step_logits[:, -1, :], atol=1e-5), \
        f"cached generation diverged, max diff " \
        f"{(full_logits[:, -1, :] - step_logits[:, -1, :]).abs().max():.2e}"
