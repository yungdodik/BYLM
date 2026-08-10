"""Memory-saver options an architecture cannot use must not be offered.

Measured by tools/compat_scan.py --quant (see docs/model-compat-scan.md):

* Mixture-of-Experts models crash in bitsandbytes' int8 matmul, because an MoE
  layer hands each expert only the tokens routed to it and cublasLt cannot do
  those row counts. They are fine at 4-bit.
* rwkv cannot have its checkpoint written under EITHER saver, but passes the
  full-size sweep.

These are withdrawn at the hyperparameters step rather than in the model
browser: the model is chosen several steps earlier, and every one of these
models trains correctly at full size. Refusing them outright would remove
working functionality.
"""
import pytest

from backend.pretrained_manager import (_MOE_NO_8BIT, _NO_QUANTIZATION,
                                        assess_model, unsupported_quantization)


@pytest.mark.parametrize('model_type', sorted(_MOE_NO_8BIT))
def test_moe_loses_8bit_but_keeps_4bit(model_type):
    blocked = unsupported_quantization(model_type)
    assert blocked == {'8bit'}, (
        f'{model_type} crashes in the int8 matmul but works at 4-bit; '
        f'withdrawing {blocked} is wrong')


@pytest.mark.parametrize('model_type', sorted(_NO_QUANTIZATION))
def test_rwkv_loses_both_savers(model_type):
    assert unsupported_quantization(model_type) == {'4bit', '8bit'}


@pytest.mark.parametrize('model_type', sorted(_MOE_NO_8BIT | _NO_QUANTIZATION))
def test_these_models_are_still_offered(model_type):
    """The whole point: only the OPTION is withdrawn, not the model."""
    ok, reason = assess_model(model_type, ['model.safetensors'], gated=False)
    assert ok, (f'{model_type} trains fine at full size but was refused '
                f'outright: {reason}')


@pytest.mark.parametrize('model_type', ['gpt2', 'llama', 'qwen2', 'qwen3', 'phi3'])
def test_ordinary_models_keep_every_option(model_type):
    assert unsupported_quantization(model_type) == set()


def test_unknown_family_withdraws_nothing():
    """A model_type we can't resolve must not lose options by accident."""
    assert unsupported_quantization('') == set()
    assert unsupported_quantization(None) == set()


def test_moe_list_matches_the_4bit_sweep():
    """Nothing may be withdrawn at 8-bit that also failed at 4-bit."""
    import json
    from pathlib import Path
    path = Path(__file__).parent.parent / 'compat_scan_4bit.jsonl'
    if not path.exists():
        pytest.skip('4-bit sweep results not present')
    ok4 = {json.loads(l)['model_type'] for l in path.read_text().splitlines()
           if l.strip() and json.loads(l)['status'] == 'ok'}
    missing = _MOE_NO_8BIT - ok4
    assert not missing, (
        f'{missing} are withdrawn at 8-bit on the grounds that 4-bit works, '
        f'but they do not pass the 4-bit sweep')


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
