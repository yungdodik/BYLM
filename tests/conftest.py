"""
Shared pytest fixtures for BYLM test suite.
"""

import json
import sys
from pathlib import Path

# Make the project root importable without installing the package
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def write_word_tokenizer(project: Path, vocab_size: int = 300):
    """A real WordLevel tokenizer, laid out exactly as the app writes one.

    Whitespace pre-tokenizer, so one word is one token and token *counts* in a
    test mean something.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok_dir = project / 'tokenizer'
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab = {'[UNK]': 0, '[PAD]': 1, '[BOS]': 2, '[EOS]': 3}
    for i in range(4, vocab_size):
        vocab[f'w{i}'] = i
    tok = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(tok_dir / 'tokenizer.json'))
    (tok_dir / 'metadata.json').write_text(json.dumps(
        {'source': 'custom', 'type': 'wordlevel', 'vocab_size': vocab_size}))


def make_defs_project(tmp_path: Path, rows=('placeholder row',), *,
                      ctx_len: int = 32, vocab_size: int = 300,
                      hyperparameters: dict = None, build_data: bool = True,
                      module_name: str = 'bylm_test_defs'):
    """Generate a REAL defs.py into `tmp_path`, execute it, return the module.

    Everything the template needs is written for real (config.json, tokenizer,
    a saved dataset of `rows`) so tests can drive `_collate`, the blank-row
    filter and the dataloaders themselves instead of grepping the template.
    CPU only, tiny, no downloads.
    """
    import datasets as hfd

    from backend import architecture_builder
    from backend.model_loader import exec_defs
    from backend.project import Project

    cfg = {'arch_type': 'gpt2', 'vocab_size': vocab_size, 'n_layers': 2,
           'd_model': 16, 'n_heads': 4, 'context_window': ctx_len,
           'base_source': 'scratch'}
    hp = {'learning_rate': 1e-3, 'use_validation': False, 'batch_size': 2}
    hp.update(hyperparameters or {})
    (tmp_path / 'config.json').write_text(json.dumps(
        {'model_config': cfg, 'hyperparameters': hp}))
    write_word_tokenizer(tmp_path, vocab_size)

    (tmp_path / 'datasets').mkdir(exist_ok=True)
    hfd.Dataset.from_dict({'text': list(rows)}).save_to_disk(
        str(tmp_path / 'datasets' / 'preprocessed_data'))

    architecture_builder.generate_model_file(cfg, str(tmp_path))
    try:
        return exec_defs(Project(str(tmp_path)), build_data=build_data,
                         module_name=module_name)
    finally:
        sys.modules.pop(module_name, None)
