"""Project — owns one project folder on disk.

Every project path, the one config.json reader/writer, and the one checkpoint
selection policy live here. Before this module existed, the same folder
layout was re-derived from string literals in eight modules, with five
independent config.json readers, three writers, and four different "latest
checkpoint" rules that had quietly drifted apart. This is the single owner.

No Qt import, no torch import — pure pathlib + json so it can be used from
backend/ and ui/bridge/ alike.
"""

import json
from pathlib import Path
from typing import Optional


# The folder inside datasets/ that holds the rows training reads. A FIXED
# name, not one derived from the dataset: a real HuggingFace id can contain a
# '/' (which would nest) or a ':' (illegal on Windows), and which dataset this
# is already lives in config.json. Naming it is what lets every reader —
# including the generated defs.py, which cannot import this module — open the
# right folder instead of taking whatever iterdir() hands back first.
PREPARED_DIRNAME = 'preprocessed_data'


def preprocess_fingerprint(cfg: dict) -> dict:
    """The config fields that decide what ends up in `datasets/`.

    Stamped into config.json as `preprocessed_from` when preprocessing saves,
    and compared in `workflow_state()`. Anything that changes the saved rows
    belongs in here; anything else must NOT, or every unrelated edit re-gates
    the wizard. Values are normalised so a missing key and its default compare
    equal — a config written before local datasets existed has no
    `dataset_source` and must not read as "changed".
    """
    return {
        'dataset_source': cfg.get('dataset_source') or 'hub',
        'dataset_name': cfg.get('dataset_name') or '',
        'dataset_path': cfg.get('dataset_path') or '',
        'dataset_columns': cfg.get('dataset_columns') or None,
        # Order, not a set: preprocess_dataset applies methods in the order
        # given, so a reorder is a different result.
        'preprocess_methods': list(cfg.get('preprocess_methods') or []),
        'preprocess_regex': cfg.get('preprocess_regex') or '',
    }


class Project:
    """A single project's folder: paths, config I/O, checkpoint lookup."""

    def __init__(self, path):
        self.path = Path(path)

    # ------------------------------------------------------------------
    # Paths (no I/O)
    # ------------------------------------------------------------------
    @property
    def config_file(self) -> Path:
        return self.path / 'config.json'

    @property
    def defs_file(self) -> Path:
        return self.path / 'defs.py'

    @property
    def datasets_dir(self) -> Path:
        return self.path / 'datasets'

    @property
    def prepared_dataset_dir(self) -> Path:
        """Where this project's ready-to-train rows are saved. The one owner
        of that path — see backend/prepared_dataset.py for reading them."""
        return self.datasets_dir / PREPARED_DIRNAME

    @property
    def tokenizer_dir(self) -> Path:
        return self.path / 'tokenizer'

    @property
    def tokenizer_meta(self) -> Path:
        return self.tokenizer_dir / 'metadata.json'

    @property
    def checkpoints_dir(self) -> Path:
        return self.path / 'checkpoints'

    @property
    def logs_dir(self) -> Path:
        return self.path / 'logs'

    @property
    def exports_dir(self) -> Path:
        return self.path / 'exports'

    # ------------------------------------------------------------------
    # config.json
    # ------------------------------------------------------------------
    def read_config(self) -> dict:
        """Read config.json. Missing file, bad JSON, or any other failure -> {}."""
        try:
            with open(self.config_file) as f:
                return json.load(f)
        except Exception:
            return {}

    def write_config(self, cfg: dict) -> None:
        """Overwrite config.json with `cfg` (full replace, pretty-printed)."""
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config_file, 'w') as f:
            json.dump(cfg, f, indent=2)

    def update_config(self, updates: dict) -> dict:
        """Read config.json, merge `updates` in, write it back, return the result."""
        cfg = self.read_config()
        cfg.update(updates)
        self.write_config(cfg)
        return cfg

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------
    def numbered_checkpoints(self) -> list:
        """checkpoints/*.pth whose stem is all digits, ascending by epoch.

        Excludes best.pth (its stem isn't numeric).
        """
        if not self.checkpoints_dir.exists():
            return []
        return sorted(
            (p for p in self.checkpoints_dir.glob('*.pth') if p.stem.isdigit()),
            key=lambda p: int(p.stem),
        )

    def latest_checkpoint(self) -> Optional[Path]:
        """Highest-numbered checkpoint, or None. Ignores best.pth — the
        resume/retrain path always continues from the latest epoch, not the
        best-scoring one."""
        numbered = self.numbered_checkpoints()
        return numbered[-1] if numbered else None

    def best_checkpoint(self) -> Optional[Path]:
        """checkpoints/best.pth if it exists, else None."""
        best = self.checkpoints_dir / 'best.pth'
        return best if best.exists() else None

    def preferred_checkpoint(self) -> Optional[Path]:
        """best.pth if present, else the latest numbered checkpoint.

        This is the fine-tune-base pick: prefer the checkpoint with the
        lowest validation loss over the one that merely finished last.
        """
        return self.best_checkpoint() or self.latest_checkpoint()

    def all_checkpoints(self) -> list:
        """Every checkpoint file: numbered ones in order, then best.pth."""
        result = list(self.numbered_checkpoints())
        best = self.best_checkpoint()
        if best is not None:
            result.append(best)
        return result

    def has_checkpoint(self) -> bool:
        return bool(self.all_checkpoints())

    def epochs_completed(self) -> int:
        """Highest numeric checkpoint stem + 1 (epochs are 0-based), else 0."""
        numbered = self.numbered_checkpoints()
        return (int(numbered[-1].stem) + 1) if numbered else 0

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    def tokenizer_metadata(self) -> dict:
        """Read tokenizer/metadata.json defensively; {} on any failure."""
        try:
            with open(self.tokenizer_meta) as f:
                return json.load(f)
        except Exception:
            return {}

    def vocab_size(self) -> Optional[int]:
        """vocab_size from the tokenizer metadata, or None if unset/unreadable."""
        try:
            return int(self.tokenizer_metadata().get('vocab_size', 0)) or None
        except (TypeError, ValueError):
            return None

    # ------------------------------------------------------------------
    # Dataset identity (spec §3.1) — every reader defaults so a project on
    # disk before this field existed keeps working with no migration.
    # ------------------------------------------------------------------
    def dataset_source(self) -> str:
        """'hub' or 'local'. Missing (every project saved before this field
        existed) reads as 'hub' — that was the only source there was."""
        return self.read_config().get('dataset_source', 'hub')

    def dataset_path(self) -> str:
        """Absolute path to the local file/folder, or '' for a Hub dataset."""
        return self.read_config().get('dataset_path', '')

    def dataset_columns(self):
        """The saved column choice (guess_columns/ensure_text_column shape),
        or None — missing means "guess", same as passing choice=None."""
        return self.read_config().get('dataset_columns')

    def preprocess_methods(self) -> list:
        """Resolved list of preprocessing method names last applied, or []."""
        return self.read_config().get('preprocess_methods', [])

    def preprocess_regex(self) -> str:
        """The remove_matches pattern last applied, or ''."""
        return self.read_config().get('preprocess_regex', '')

    def dataset_is_prepared(self) -> bool:
        """Are there rows in datasets/, AND were they built from the dataset
        this config names NOW?

        THE validity rule (`prepared_dataset.is_ready` is the front door onto
        it). Swapping the dataset — or the column mapping, or the preprocessing
        options — used to leave the old rows in place with this green, so the
        next steps trained on the previous dataset. A project preprocessed
        before v0.22.7 has no stamp: trust the disk there rather than forcing a
        re-run on every existing project.
        """
        cfg = self.read_config()
        stamp = cfg.get('preprocessed_from')
        return bool(self.datasets_dir.exists()
                    and any(self.datasets_dir.glob('*'))
                    and (stamp is None or stamp == preprocess_fingerprint(cfg)))

    # ------------------------------------------------------------------
    def exists(self) -> bool:
        """Whether this folder is an actual project (has a config.json)."""
        return self.config_file.exists()

    # ------------------------------------------------------------------
    # Workflow gating
    # ------------------------------------------------------------------
    def workflow_state(self) -> dict:
        """Return which workflow stages are complete for this project.
        Used by the main window to progressively enable action buttons.
        """
        state = {
            'dataset_downloaded': False,
            'dataset_preprocessed': False,
            'tokenizer_trained': False,
            'architecture_defined': False,
            'hyperparameters_set': False,
            'has_checkpoint': False,
            # How the last run ENDED ('completed'|'stopped'|'paused'|'') and how
            # many epochs actually finished. A checkpoint existing only proves
            # training ran, NOT that it ran to completion — don't conflate them.
            'training_status': '',
            'epochs_completed': 0,
        }
        cfg = self.read_config()
        state['dataset_downloaded'] = bool(cfg.get('dataset_name'))
        state['hyperparameters_set'] = bool(cfg.get('hyperparameters'))
        state['training_status'] = cfg.get('training_status', '') or ''

        state['dataset_preprocessed'] = self.dataset_is_prepared()
        state['tokenizer_trained'] = self.tokenizer_meta.exists()
        # defs.py is a placeholder created at project creation — only count architecture
        # as defined once model_config has been saved via the Model Config dialog
        state['architecture_defined'] = bool(cfg.get('model_config'))
        state['has_checkpoint'] = self.has_checkpoint()
        # Checkpoints are named "<epoch>.pth" with a 0-based epoch, so the
        # highest one tells us how many epochs finished. Counting files would
        # be wrong: max_checkpoints prunes old ones and checkpoint_interval can
        # skip some. Non-numeric names (e.g. "best.pth") are ignored.
        state['epochs_completed'] = self.epochs_completed()

        return state


# ----------------------------------------------------------------------
# What a workflow_state() MEANS
# ----------------------------------------------------------------------
# The dict above is raw flags. Combining them into an answer is a workflow
# rule, so it lives here with them -- not re-derived by each reader. These
# take the dict rather than a Project so a caller that already has one
# doesn't pay for a second read, and so they can be tested on plain data.

def has_usable_weights(state: dict) -> bool:
    """Whether this project holds a model something can actually load.

    Needs all three: weights to load, the architecture describing their shape,
    and the tokenizer that produced their vocabulary. Missing any one and the
    load fails or, worse, succeeds into a model that emits gibberish. Both
    "projects you can generate from" (Inference) and "your own models you can
    fine-tune from" (the wizard's Model step) mean exactly this.
    """
    return bool(state.get('has_checkpoint')
                and state.get('architecture_defined')
                and state.get('tokenizer_trained'))


def run_outcome(state: dict) -> str:
    """How this project's last training run ended.

    'none' | 'completed' | 'stopped' | 'paused'. A checkpoint existing only
    proves training RAN -- a run killed at epoch 3 leaves one too. Anything
    with weights but no recorded outcome (every project from before the status
    was written) reads as 'stopped', never as 'completed'.
    """
    if not state.get('has_checkpoint'):
        return 'none'
    status = state.get('training_status') or ''
    return status if status in ('completed', 'stopped', 'paused') else 'stopped'
