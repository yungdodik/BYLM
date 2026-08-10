"""Architectures measured to break the fine-tune path must not be offered.

Every one of these is in transformers' causal-LM table, so the old check waved
them through and the user found out at training time — or, for the 'reload'
group, never found out at all: the checkpoint loads without error and generates
gibberish. Evidence per architecture in docs/model-compat-scan.md.
"""
import pytest

from backend.pretrained_manager import (_UNSUPPORTED_ARCHITECTURES,
                                        _UNSUPPORTED_REASONS, assess_model)

WEIGHTS = ['model.safetensors']


@pytest.mark.parametrize('model_type', sorted(_UNSUPPORTED_ARCHITECTURES))
def test_measured_failures_are_refused(model_type):
    ok, reason = assess_model(model_type, WEIGHTS, gated=False)
    assert not ok, f'{model_type} breaks the fine-tune path but is offered anyway'
    # The user is not a software engineer: no tracebacks, no class names.
    assert reason and not any(c in reason for c in '_()[]'), \
        f'{model_type} reason reads like a stack trace: {reason!r}'


@pytest.mark.parametrize('model_type', ['gpt2', 'llama', 'qwen3', 'phi3', 'mpt'])
def test_verified_architectures_still_pass(model_type):
    """The rejection list must not catch anything the sweep verified."""
    ok, reason = assess_model(model_type, WEIGHTS, gated=False)
    assert ok, f'{model_type} is verified working but was refused: {reason}'


def test_every_group_has_a_reason():
    missing = set(_UNSUPPORTED_ARCHITECTURES.values()) - set(_UNSUPPORTED_REASONS)
    assert not missing, f'no user-facing reason for group(s): {missing}'


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
