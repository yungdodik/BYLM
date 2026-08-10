"""A tokenizer with no pad token AND no end-of-text token must still train.

`defs_tail.py` reuses the end-of-text token for padding, which covers GPT-2 and
most decoders. A few older tokenizers (openai-gpt, ctrl, moshi) have neither, so
pad stayed None and `_collate` died with "Asking to pad but the tokenizer does
not have a padding token" — found by tools/compat_scan.py.

This execs the REAL template text rather than a copy of the logic, so it fails
if someone shortens the fallback chain back to `pad_token = eos_token`.
"""
import json
from pathlib import Path

import pytest

TAIL = Path(__file__).parent.parent / 'backend' / 'templates' / 'defs_tail.py'


def _run_tokenizer_block(project_dir: Path):
    """Execute just the tokenizer section of defs_tail.py, as defs.py would."""
    src = TAIL.read_text(encoding='utf-8')
    # The section runs from the top down to the seed line that follows it.
    end = src.index('# Reproducibility')
    ns = {'json': json, '_PROJECT_DIR': project_dir}
    exec(compile(src[:end], str(TAIL), 'exec'), ns)
    return ns['tokenizer']


def _save_stripped_gpt2(dest: Path, drop: tuple):
    """A real cached tokenizer with `drop` special tokens removed."""
    hub = pytest.importorskip('huggingface_hub')
    from transformers import AutoTokenizer
    try:
        snapshot = hub.snapshot_download('gpt2', local_files_only=True)
    except Exception:
        pytest.skip('gpt2 is not cached locally; refusing to download')

    AutoTokenizer.from_pretrained(snapshot).save_pretrained(str(dest))
    cfg_path = dest / 'tokenizer_config.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    for key in drop:
        cfg[key] = None
    # added_tokens_decoder re-registers eos behind the config, so clear it too.
    cfg['added_tokens_decoder'] = {}
    cfg_path.write_text(json.dumps(cfg), encoding='utf-8')
    (dest / 'special_tokens_map.json').write_text('{}', encoding='utf-8')
    (dest / 'metadata.json').write_text(json.dumps(
        {'source': 'pretrained', 'model_name': 'gpt2', 'vocab_size': 50257}),
        encoding='utf-8')


@pytest.mark.parametrize('drop', [
    ('pad_token',),                                        # GPT-2's own case
    ('pad_token', 'eos_token'),                            # openai-gpt, ctrl
    ('pad_token', 'eos_token', 'unk_token', 'bos_token'),  # nothing at all left
])
def test_padding_works_without_special_tokens(tmp_path, drop):
    _save_stripped_gpt2(tmp_path / 'tokenizer', drop)
    tokenizer = _run_tokenizer_block(tmp_path)

    assert tokenizer.pad_token is not None, f'no pad token after dropping {drop}'
    assert tokenizer.pad_token_id is not None

    # The actual failure the user hit: padding a ragged batch.
    batch = tokenizer(['hello there friend', 'hi'], padding='max_length',
                      max_length=8, truncation=True, return_tensors='pt')
    assert batch['input_ids'].shape == (2, 8)
    # A padded position must be masked out, or the model learns to emit filler.
    assert batch['attention_mask'][1].tolist().count(0) > 0

    # Never grow the vocabulary — that would outsize the base embedding table.
    assert len(tokenizer) == 50257, 'the fallback must not add a NEW token'


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
