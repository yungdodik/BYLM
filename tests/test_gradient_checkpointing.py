"""Gradient checkpointing must not change what the model learns -- it only
changes how much GPU memory the backward pass needs, by recomputing each
layer's insides instead of keeping them around. Same loss, same gradients,
every time, on or off.

Builds a real tiny project the same way test_kv_cache.py does: a real
tokenizer, a real generated defs.py, imported with build_data=False.
"""
import json
from unittest import mock

import torch

from backend import architecture_builder
from tests.test_architecture_builder import _write_tokenizer, _import_defs

TINY_CONFIG = {
    'arch_type': 'gpt2', 'vocab_size': 100, 'n_layers': 2, 'd_model': 16,
    'n_heads': 2, 'context_window': 16,
}


def _make_defs(tmp_path, name, grad_checkpointing):
    project = tmp_path / name
    project.mkdir()
    (project / 'config.json').write_text(json.dumps({
        'model_config': TINY_CONFIG,
        'hyperparameters': {'gradient_checkpointing': grad_checkpointing},
    }))
    _write_tokenizer(project, TINY_CONFIG['vocab_size'])
    architecture_builder.generate_model_file(TINY_CONFIG, str(project))
    return _import_defs(str(project / 'defs.py'), name)


def _forward_backward(defs, ids, labels):
    model = defs.model
    model.train()
    logits = model(input_ids=ids)
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)), labels.view(-1))
    loss.backward()
    return loss, model


def test_gradient_checkpointing_matches_normal_training_exactly(tmp_path):
    ids = torch.randint(0, TINY_CONFIG['vocab_size'], (2, 8))
    labels = torch.randint(0, TINY_CONFIG['vocab_size'], (2, 8))

    # Same seed before each build so both models get identical random init.
    torch.manual_seed(42)
    defs_off = _make_defs(tmp_path, 'bylm_test_gc_off', False)
    torch.manual_seed(42)
    defs_on = _make_defs(tmp_path, 'bylm_test_gc_on', True)

    # Same seed before each forward+backward so dropout drops the same
    # positions both times -- that's the whole point of use_reentrant=False.
    torch.manual_seed(123)
    loss_off, model_off = _forward_backward(defs_off, ids, labels)
    torch.manual_seed(123)
    loss_on, model_on = _forward_backward(defs_on, ids, labels)

    assert torch.allclose(loss_off, loss_on, atol=1e-5), \
        f"loss differs: off={loss_off.item()} on={loss_on.item()}"

    for (name, p_off), (_, p_on) in zip(
            model_off.named_parameters(), model_on.named_parameters()):
        assert p_off.grad is not None and p_on.grad is not None, name
        max_diff = (p_off.grad - p_on.grad).abs().max()
        assert torch.allclose(p_off.grad, p_on.grad, atol=1e-5), \
            f"gradient for {name} differs, max diff {max_diff:.2e}"


def test_gradient_checkpointing_is_inert_outside_training(tmp_path):
    """The flag must only actually checkpoint during training with no cache --
    checkpointing during eval() or a cached generation step would just waste
    time recomputing things nobody needs recomputed."""
    ids = torch.randint(0, TINY_CONFIG['vocab_size'], (1, 4))
    defs = _make_defs(tmp_path, 'bylm_test_gc_inert', True)
    model = defs.model

    real_checkpoint = torch.utils.checkpoint.checkpoint
    with mock.patch('torch.utils.checkpoint.checkpoint',
                     wraps=real_checkpoint) as ckpt:
        model.eval()
        with torch.no_grad():
            model(input_ids=ids)
        assert ckpt.call_count == 0, "checkpoint must not run during eval()"

        model.train()
        model(input_ids=ids, use_cache=True)
        assert ckpt.call_count == 0, "checkpoint must not run under use_cache"

        model(input_ids=ids)
        assert ckpt.call_count == TINY_CONFIG['n_layers'], \
            "checkpoint must run once per layer during real training"
