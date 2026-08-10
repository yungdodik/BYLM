"""A saved checkpoint must contain what was TRAINED, not the base model.

`plain_state_dict()`'s quantized branch used to dequantize the frozen base
weights and skip every '.lora_' key without merging first, so a 4-bit fine-tune
saved the original model and threw the whole run away. Loss fell, training
looked perfect, and the exported model behaved exactly like the starting one --
reported after fine-tuning Qwen2.5-0.5B on tiny-shakespeare and getting base
Qwen behaviour back.

Why no existing test caught it: peft initialises lora_B to ZERO, so an untrained
adapter is a no-op and dropping it changes nothing measurable.
`tests/test_lora.py` knows this (it seeds lora_B by hand) but covers the
hand-written MiniDecoder, not the HuggingFace 4-bit path.

The end-to-end check drives tools/compat_scan.py's probe, which builds the model
through the app's own generate_model_file -> exec_defs -> plain_state_dict. A
reimplementation here would only test the reimplementation.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
TEMPLATE = ROOT / 'backend' / 'templates' / 'block_hf.py'


def test_quantized_branch_merges_before_saving():
    """Static guard, runs anywhere: the merge must not be lost in a refactor."""
    src = TEMPLATE.read_text(encoding='utf-8')
    quantized = src[src.index('def plain_state_dict'):]
    _, _, after_fp32_branch = quantized.partition('import bitsandbytes')
    quant_branch = quantized[:quantized.index('import bitsandbytes')]
    assert 'merge_adapter' in quant_branch or 'merge_adapter' in after_fp32_branch[:400], (
        "the quantized save path must merge_adapter() before dequantizing, or "
        "the checkpoint is the untrained base model and the fine-tune is lost")
    assert 'unmerge_adapter' in quantized, (
        "merge_adapter() must be undone in a finally, or training continues "
        "from merged weights and applies the same delta twice")


def test_probe_seeds_the_adapters():
    """The sweep's fold/reload stage is meaningless without this.

    An untrained adapter is zero, so 'drop the adapters' and 'keep them' give
    identical logits -- which is exactly why 64 architectures were reported as
    verified while the 4-bit save path was discarding every fine-tune.
    """
    src = (ROOT / 'tools' / 'compat_scan.py').read_text(encoding='utf-8')
    assert 'lora_B' in src and 'seeded_adapters' in src, (
        "compat_scan must give the adapters a real delta before folding, or "
        "its reload check cannot detect a save path that drops them")


@pytest.mark.parametrize('quant', ['none', '4bit'])
def test_folded_checkpoint_reproduces_the_trained_model(quant):
    """The real contract, through the app's real path."""
    torch = pytest.importorskip('torch')
    pytest.importorskip('peft')
    if quant == '4bit':
        if not torch.cuda.is_available():
            pytest.skip('the 4-bit path needs a CUDA GPU')
        pytest.importorskip('bitsandbytes')

    hub = pytest.importorskip('huggingface_hub')
    try:
        hub.snapshot_download('gpt2', local_files_only=True)
    except Exception:
        pytest.skip('gpt2 is not cached locally; refusing to download')

    sys.path.insert(0, str(ROOT / 'tools'))
    import compat_scan

    result = compat_scan.probe_one('gpt2', quant)
    assert result['status'] == 'ok', (
        f"the {quant} fine-tune path is broken at stage '{result['stage']}': "
        f"{result['error']}")
    assert result.get('seeded_adapters', 0) > 0, 'adapters were never seeded'
    # Cosine, not max-difference: a 4-bit forward computes in bf16 and the
    # reloaded one in fp32, so the two differ by rounding even when correct.
    assert result['reload_cosine'] > 0.995, (
        f"the saved checkpoint is not the model that was trained "
        f"(cosine {result['reload_cosine']:.4f}); the fine-tune was thrown away")


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
