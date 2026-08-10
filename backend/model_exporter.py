"""
model_exporter: export trained checkpoints to portable formats.

Supported formats
-----------------
pytorch    - Raw .pt state-dict (always available, no extra deps).
safetensors - Compact, safe tensor format (requires `safetensors` package).
"""

import json
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional

from backend.project import Project

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from safetensors.torch import save_file as _st_save
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False


FORMATS = {
    'pytorch': {
        'name': 'PyTorch State Dict (.pt)',
        'description': 'Standard PyTorch weights file. Reload with torch.load().',
        'extension': '.pt',
        'requires': None,
    },
    'safetensors': {
        'name': 'SafeTensors (.safetensors)',
        'description': (
            'Fast, safe tensor format. '
            'Compatible with HuggingFace Transformers and llama.cpp pipelines.'
        ),
        'extension': '.safetensors',
        'requires': 'safetensors',
    },
}


def get_available_formats() -> dict:
    """Return only formats whose dependencies are satisfied."""
    available = {}
    for key, info in FORMATS.items():
        req = info['requires']
        if req is None:
            available[key] = info
        elif req == 'safetensors' and SAFETENSORS_AVAILABLE:
            available[key] = info
    return available


def _checkpoint_order(path):
    """Sort key: numbered checkpoints in EPOCH order, then best.pth last.

    Plain filename sorting is alphabetical, so ten epochs list as
    0, 1, 10, 11, 2, 3... with best.pth wedged in the middle. The saved files
    are named '{epoch}.pth', so compare the number, not the text.
    """
    return (0, int(path.stem)) if path.stem.isdigit() else (1, 0)


def _checkpoint_label(path, epoch) -> str:
    """What to show a user instead of '0.pth · epoch 0'.

    Checkpoints are saved as '{epoch}.pth' with a 0-based epoch, so the file
    written after the first pass over the data is called 0 and reports epoch 0.
    That reads like nothing happened. Count passes, not array indices.
    """
    if path.stem == 'best':
        return 'Best so far'
    if not isinstance(epoch, int):
        return path.name
    passes = epoch + 1
    return f"After {passes} pass" + ("" if passes == 1 else "es") + " over your data"


def get_checkpoints(project_path: str) -> list:
    """
    Return a sorted list of checkpoint dicts from the project.

    Each dict has: path, filename, epoch, step, loss, size_mb.
    """
    if not TORCH_AVAILABLE:
        return []

    ckpt_dir = Project(project_path).checkpoints_dir
    if not ckpt_dir.exists():
        return []

    results = []
    for f in sorted(ckpt_dir.glob('*.pth'), key=_checkpoint_order):
        try:
            ckpt = torch.load(f, map_location='cpu', weights_only=False)
            results.append({
                'path': str(f),
                'filename': f.name,
                'label': _checkpoint_label(f, ckpt.get('epoch')),
                'epoch': ckpt.get('epoch', '?'),
                'step': ckpt.get('global_step', '?'),
                'loss': round(float(ckpt.get('loss', 0)), 4),
                'size_mb': round(f.stat().st_size / 1e6, 1),
            })
        except Exception:
            results.append({
                'path': str(f),
                'filename': f.name,
                'label': f.name,
                'epoch': '?',
                'step': '?',
                'loss': None,
                'size_mb': round(f.stat().st_size / 1e6, 1),
            })
    return results


def export(
    checkpoint_path: str,
    output_dir: str,
    fmt: str,
    model_config: Optional[dict] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Export a checkpoint to the requested format.

    Args:
        checkpoint_path: Path to the .pth checkpoint file.
        output_dir: Directory where the exported file is written.
        fmt: One of 'pytorch', 'safetensors'.
        model_config: model_config dict from config.json (unused; kept
            so callers do not have to change).
        progress_callback: Optional fn(str) for status messages.

    Returns:
        Absolute path to the exported file.
    """
    if not TORCH_AVAILABLE:
        raise ImportError('PyTorch is required for model export.')

    if fmt not in FORMATS:
        raise ValueError(
            f"Unknown format '{fmt}'. Choose from: {list(FORMATS)}"
        )

    def log(msg: str):
        if progress_callback:
            progress_callback(msg)

    log(f"Loading checkpoint '{Path(checkpoint_path).name}'...")
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = ckpt.get('model_state_dict', ckpt)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    stem = Path(checkpoint_path).stem
    ext = FORMATS[fmt]['extension']
    out_file = output_path / f"{stem}{ext}"

    # Write to a temp file in the same directory so the final rename is atomic.
    tmp_fd, tmp_path = tempfile.mkstemp(dir=output_path, suffix='.tmp')
    tmp_file = Path(tmp_path)
    try:
        import os
        os.close(tmp_fd)  # close the raw fd; the writers below reopen by path

        if fmt == 'pytorch':
            log('Saving PyTorch state dict...')
            torch.save(state_dict, tmp_file)

        elif fmt == 'safetensors':
            if not SAFETENSORS_AVAILABLE:
                raise ImportError(
                    "The 'safetensors' package is required. "
                    "Install with: pip install safetensors"
                )
            log('Converting to SafeTensors format...')
            clean = {
                k: v.contiguous().to(torch.float32)
                for k, v in state_dict.items()
                if isinstance(v, torch.Tensor)
            }
            _st_save(clean, str(tmp_file))

        shutil.move(str(tmp_file), str(out_file))

    except Exception:
        tmp_file.unlink(missing_ok=True)
        raise

    # Sidecar metadata (written after successful move)
    meta = {
        'source_checkpoint': str(checkpoint_path),
        'format': fmt,
        'epoch': ckpt.get('epoch'),
        'global_step': ckpt.get('global_step'),
        'loss': ckpt.get('loss'),
        'exported_to': str(out_file),
    }
    with open(out_file.with_suffix('.export_info.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    size_mb = round(out_file.stat().st_size / 1e6, 1)
    log(f"Done: '{out_file.name}' ({size_mb} MB)")
    return str(out_file)
