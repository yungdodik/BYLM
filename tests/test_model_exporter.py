"""
Unit tests for ModelExporter.
Heavy export paths (SafeTensors, ONNX) require optional packages and are skipped
when those packages are not installed.
"""

import json
import pytest
from pathlib import Path

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from backend import model_exporter
from backend.model_exporter import SAFETENSORS_AVAILABLE

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")


@pytest.fixture
def exporter():
    return model_exporter


@pytest.fixture
def mock_checkpoint(tmp_path):
    """Create a minimal .pth checkpoint with a tiny Linear layer."""
    import torch.nn as nn
    model = nn.Linear(4, 4)
    ckpt = {
        'model_state_dict': model.state_dict(),
        'epoch': 2,
        'global_step': 500,
        'loss': 1.2345,
    }
    ckpt_path = tmp_path / 'epoch_2.pth'
    torch.save(ckpt, ckpt_path)
    return ckpt_path


class TestGetAvailableFormats:
    def test_pytorch_always_available(self, exporter):
        fmts = exporter.get_available_formats()
        assert 'pytorch' in fmts

    def test_safetensors_conditional(self, exporter):
        fmts = exporter.get_available_formats()
        if SAFETENSORS_AVAILABLE:
            assert 'safetensors' in fmts
        else:
            assert 'safetensors' not in fmts

    def test_format_info_has_name_and_extension(self, exporter):
        for key, info in exporter.get_available_formats().items():
            assert 'name' in info
            assert 'extension' in info


class TestGetCheckpoints:
    def test_empty_project_returns_empty_list(self, exporter, tmp_path):
        result = exporter.get_checkpoints(str(tmp_path))
        assert result == []

    def test_nonexistent_path_returns_empty_list(self, exporter, tmp_path):
        result = exporter.get_checkpoints(str(tmp_path / 'ghost'))
        assert result == []

    def test_returns_checkpoint_info(self, exporter, tmp_path):
        import torch.nn as nn
        ckpt_dir = tmp_path / 'checkpoints'
        ckpt_dir.mkdir()
        ckpt = {'model_state_dict': nn.Linear(4, 4).state_dict(),
                'epoch': 1, 'global_step': 100, 'loss': 2.5}
        torch.save(ckpt, ckpt_dir / 'epoch_1.pth')

        results = exporter.get_checkpoints(str(tmp_path))
        assert len(results) == 1
        item = results[0]
        assert item['epoch'] == 1
        assert item['loss'] == pytest.approx(2.5, abs=1e-3)
        assert item['size_mb'] >= 0


class TestExportPytorch:
    def test_creates_pt_file(self, exporter, mock_checkpoint, tmp_path):
        out_dir = tmp_path / 'exports'
        out_path = exporter.export(str(mock_checkpoint), str(out_dir), 'pytorch')
        assert Path(out_path).exists()
        assert out_path.endswith('.pt')

    def test_creates_sidecar_json(self, exporter, mock_checkpoint, tmp_path):
        out_dir = tmp_path / 'exports'
        out_path = exporter.export(str(mock_checkpoint), str(out_dir), 'pytorch')
        sidecar = Path(out_path).with_suffix('.export_info.json')
        assert sidecar.exists()
        info = json.loads(sidecar.read_text())
        assert info['format'] == 'pytorch'
        assert info['epoch'] == 2

    def test_progress_callback_called(self, exporter, mock_checkpoint, tmp_path):
        messages = []
        exporter.export(str(mock_checkpoint), str(tmp_path / 'out'), 'pytorch',
                        progress_callback=messages.append)
        assert len(messages) > 0

    def test_unknown_format_raises_value_error(self, exporter, mock_checkpoint, tmp_path):
        with pytest.raises(ValueError):
            exporter.export(str(mock_checkpoint), str(tmp_path), 'no_such_format')


@pytest.mark.skipif(not SAFETENSORS_AVAILABLE, reason="safetensors not installed")
class TestExportSafetensors:
    def test_creates_safetensors_file(self, exporter, mock_checkpoint, tmp_path):
        out_path = exporter.export(str(mock_checkpoint), str(tmp_path / 'out'), 'safetensors')
        assert Path(out_path).exists()
        assert out_path.endswith('.safetensors')
