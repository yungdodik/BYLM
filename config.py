"""
Central configuration for BYLM application.
Paths, settings, and constants should be defined here.
"""

import json
import os
import platform
from pathlib import Path

# Application root path
APP_PATH = Path(__file__).parent.absolute()

# User data directory (platform-specific)
if os.name == 'nt':  # Windows
    USER_DATA_DIR = Path(os.getenv('APPDATA')) / 'BYLM'
    _OLD_DATA_DIR = Path(os.getenv('APPDATA')) / 'ml_app'
else:  # Linux/Mac
    USER_DATA_DIR = Path.home() / '.BYLM'
    _OLD_DATA_DIR = Path.home() / '.ml_app'

USER_DATA_DIR.mkdir(parents=True, exist_ok=True)

# One-time migration: projects/caches used to live under 'ml_app'. Move them
# into BYLM (so everything sits in one folder) and rewrite the registry's
# absolute paths. Guarded on projects/ not existing yet, so it runs only once.
if _OLD_DATA_DIR.exists() and not (USER_DATA_DIR / 'projects').exists():
    import shutil
    for _item in ('projects', 'datasets_cache', 'tokenizers_cache', 'projects.json'):
        _src = _OLD_DATA_DIR / _item
        if _src.exists():
            shutil.move(str(_src), str(USER_DATA_DIR / _item))
    _reg = USER_DATA_DIR / 'projects.json'
    if _reg.exists():
        try:  # rewrite stored absolute paths ml_app -> BYLM (JSON-aware, so the
              # replace works on real backslashes, not JSON-escaped ones)
            _old, _new = str(_OLD_DATA_DIR), str(USER_DATA_DIR)
            _reg_data = json.loads(_reg.read_text())
            _reg_data = {k: (v.replace(_old, _new) if isinstance(v, str) else v)
                         for k, v in _reg_data.items()}
            _reg.write_text(json.dumps(_reg_data, indent=2))
        except Exception:
            pass

# Ensure directories exist
(USER_DATA_DIR / 'datasets_cache').mkdir(parents=True, exist_ok=True)
(USER_DATA_DIR / 'tokenizers_cache').mkdir(parents=True, exist_ok=True)
(USER_DATA_DIR / 'projects').mkdir(parents=True, exist_ok=True)

# Projects registry
PROJECTS_FILE = USER_DATA_DIR / 'projects.json'

# Dataset cache directory
DATASETS_CACHE_DIR = USER_DATA_DIR / 'datasets_cache'

# Shared tokenizer cache directory (pre-trained tokenizers downloaded once,
# then reused across projects instead of re-fetching per project)
TOKENIZERS_CACHE_DIR = USER_DATA_DIR / 'tokenizers_cache'

# Shared pretrained-model-weights cache directory (real GPT-2 weights
# downloaded from HuggingFace once, then reused across projects for
# fine-tuning instead of re-fetching per project)
MODELS_CACHE_DIR = USER_DATA_DIR / 'models_cache'
MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Application version — single source of truth (shown bottom-right on Home).
# Bump this on every meaningful change and add a note in docs/changelog.md.
VERSION = '0.22.15-alpha'

# App-wide UI font. Set as the QGuiApplication default in main.py, so every
# QML Text/control picks it up. Swap this one string to try another face —
# stylish-but-simple options that ship with Windows 11:
#   'Bahnschrift'          geometric / engineering (DIN-like), current default
#   'Segoe UI Variable'    the modern, refined Segoe (very safe, highly legible)
#   'Corbel'               soft humanist sans, friendly
#   'Cascadia Code'        techy monospace (distinctive, heavier)
# Or install a Google font (Inter, Space Grotesk) and name it here.
APP_FONT = 'Bahnschrift'

# ponytail: the DEFAULT_BATCH_SIZE / DEFAULT_LEARNING_RATE / DEFAULT_NUM_EPOCHS
# constants that used to live here were never read (the real defaults come from
# hyperparameter_manager.get_default_hyperparameters) and had drifted stale, so
# they were removed rather than left as a trap.


# ---------------------------------------------------------------------------
# Application settings (%APPDATA%/BYLM/settings.json)
#
# These four functions used to live inside ui/dialogs/settings_dialog.py — a
# QtWidgets dialog from the retired UI. The QML app needed only the load/save
# helpers, so importing that module dragged the whole dead dialog (and QtWidgets)
# along with it. They live here now, next to the other paths, and the dialog is
# gone.
# ---------------------------------------------------------------------------
def _settings_dir() -> Path:
    """OS-appropriate config directory for BYLM's own preferences."""
    system = platform.system()
    if system == 'Windows':
        base = Path(os.environ.get('APPDATA', Path.home()))
    elif system == 'Darwin':
        base = Path.home() / 'Library' / 'Application Support'
    else:
        base = Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local' / 'share'))
    return base / 'BYLM'


SETTINGS_PATH = _settings_dir() / 'settings.json'

SETTINGS_DEFAULTS = {
    # The folder projects are ACTUALLY created in. ProjectManager writes to
    # USER_DATA_DIR/'projects' and nothing consumes this setting, so pointing it
    # anywhere else just advertised a folder that never existed on disk.
    'projects_dir': str(USER_DATA_DIR / 'projects'),
    'device': 'auto',
    'checkpoint_interval': 1,
    'max_checkpoints': 5,
    'log_level': 'info',
    'confirm_delete': True,
}


def load_settings() -> dict:
    """Load settings from disk; fill missing keys with defaults."""
    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH) as f:
                data = json.load(f)
            merged = {**SETTINGS_DEFAULTS, **data}
            # An already-saved settings.json can still carry the old, fictional
            # projects path. Projects only ever live in the real folder, so a
            # stored path that isn't on disk is stale — show the truth.
            if not os.path.isdir(str(merged.get('projects_dir', ''))):
                merged['projects_dir'] = SETTINGS_DEFAULTS['projects_dir']
            return merged
        except Exception:
            pass
    return dict(SETTINGS_DEFAULTS)


def save_settings(settings: dict) -> None:
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SETTINGS_PATH, 'w') as f:
        json.dump(settings, f, indent=2)

