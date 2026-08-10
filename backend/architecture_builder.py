"""
architecture_builder: defines model architecture templates and generates defs.py.
"""

import json
from pathlib import Path

ARCHITECTURES = {
    'gpt2': {
        'name': 'GPT-2 Style Decoder (Causal LM)',
        'description': (
            'Autoregressive text generation model. Predicts the next token at each '
            'position. Best for text generation, chatbots, and story writing tasks.'
        ),
        'task': 'causal_lm',
    },
}

SIZE_PRESETS = {
    'tiny': {
        'name': 'Tiny  (~7M params)',
        'n_layers': 4, 'd_model': 256, 'n_heads': 4, 'context_window': 256,
    },
    'small': {
        'name': 'Small (~30M params)',
        'n_layers': 6, 'd_model': 512, 'n_heads': 8, 'context_window': 512,
    },
    'medium': {
        'name': 'Medium (~85M params)',
        'n_layers': 12, 'd_model': 768, 'n_heads': 12, 'context_window': 1024,
    },
    'large': {
        'name': 'Large (~302M params)',
        'n_layers': 24, 'd_model': 1024, 'n_heads': 16, 'context_window': 2048,
    },
}


def get_available_architectures() -> dict:
    return ARCHITECTURES


def get_size_presets() -> dict:
    return SIZE_PRESETS


def validate_config(config: dict) -> tuple:
    """Return (is_valid, [error_messages])."""
    errors = []
    D = int(config.get('d_model', 512))
    H = int(config.get('n_heads', 8))
    V = int(config.get('vocab_size', 30000))
    L = int(config.get('n_layers', 6))
    T = int(config.get('context_window', 512))
    if L < 1:
        errors.append('n_layers must be at least 1.')
    if H < 1:
        errors.append('n_heads must be at least 1.')
    if D % H != 0:
        errors.append(f'd_model ({D}) must be divisible by n_heads ({H}).')
    if V < 100:
        errors.append('vocab_size must be at least 100.')
    if T < 16:
        errors.append('context_window must be at least 16.')
    return len(errors) == 0, errors


def generate_model_file(config: dict, project_path: str) -> str:
    """
    Write a complete, runnable defs.py to the project directory.

    The generated file reads model params and hyperparams from config.json
    at import time, then defines model, tokenizer, optimizer, loss_fn,
    data_train, data_val.

    Returns the path to the written file.
    """
    valid, errors = validate_config(config)
    if not valid:
        raise ValueError('Invalid architecture config:\n' + '\n'.join(errors))

    arch_type = config.get('arch_type', 'gpt2')
    if arch_type not in ARCHITECTURES:
        raise ValueError(
            f"Unknown architecture '{arch_type}'. "
            f"Choose from: {list(ARCHITECTURES)}"
        )

    content = _gpt2_defs_content(config.get('base_source', 'scratch'))
    defs_path = Path(project_path) / 'defs.py'
    defs_path.write_text(content, encoding='utf-8')
    return str(defs_path)


# ------------------------------------------------------------------
# Template
#
# The generated defs.py is head + one model block + tail, all plain .py
# files under backend/templates/ (DATA, not importable modules — the
# head opens config.json next to __file__ at import time, so it only
# makes sense pasted into a project directory, never imported here).
# ------------------------------------------------------------------

_TEMPLATES_DIR = Path(__file__).parent / 'templates'

_BLOCK_FILES = {
    'scratch': 'block_scratch.py',
    'checkpoint': 'block_checkpoint.py',
    'hf': 'block_hf.py',
}


def _read_template(filename: str) -> str:
    return (_TEMPLATES_DIR / filename).read_text(encoding='utf-8')


def _gpt2_defs_content(base_source: str = 'scratch') -> str:
    """Assemble a complete defs.py: shared head + one model block + shared tail."""
    if base_source not in _BLOCK_FILES:
        raise ValueError(
            f"Unknown base_source '{base_source}'. "
            f"Choose from: {sorted(_BLOCK_FILES)}"
        )
    head = _read_template('defs_head.py')
    block = _read_template(_BLOCK_FILES[base_source])
    tail = _read_template('defs_tail.py')
    return head + block + tail
