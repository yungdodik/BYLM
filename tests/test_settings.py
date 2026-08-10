"""
Unit tests for the settings_dialog module-level functions (no Qt required).
"""

import json
import pytest
from pathlib import Path


@pytest.fixture(autouse=True)
def patch_settings_path(monkeypatch, tmp_path):
    """Redirect SETTINGS_PATH so tests never write to real user data."""
    import config as sd
    monkeypatch.setattr(sd, 'SETTINGS_PATH', tmp_path / 'settings.json')


def _sd():
    import config as sd
    return sd


class TestDefaults:
    def test_defaults_have_required_keys(self):
        sd = _sd()
        for key in ('projects_dir', 'device', 'checkpoint_interval',
                    'max_checkpoints', 'log_level', 'confirm_delete'):
            assert key in sd.SETTINGS_DEFAULTS

    def test_device_is_auto(self):
        assert _sd().SETTINGS_DEFAULTS['device'] == 'auto'

    def test_checkpoint_interval_positive(self):
        assert _sd().SETTINGS_DEFAULTS['checkpoint_interval'] >= 1

    def test_confirm_delete_is_bool(self):
        assert isinstance(_sd().SETTINGS_DEFAULTS['confirm_delete'], bool)


class TestLoadSettings:
    def test_returns_defaults_when_no_file(self):
        sd = _sd()
        settings = sd.load_settings()
        assert settings['device'] == sd.SETTINGS_DEFAULTS['device']

    def test_loads_saved_device_value(self, tmp_path):
        sd = _sd()
        custom = dict(sd.SETTINGS_DEFAULTS)
        custom['device'] = 'cpu'
        sd.SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        sd.SETTINGS_PATH.write_text(json.dumps(custom))
        loaded = sd.load_settings()
        assert loaded['device'] == 'cpu'

    def test_missing_keys_filled_from_defaults(self, tmp_path):
        sd = _sd()
        partial = {'device': 'cuda'}
        sd.SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        sd.SETTINGS_PATH.write_text(json.dumps(partial))
        loaded = sd.load_settings()
        for key in sd.SETTINGS_DEFAULTS:
            assert key in loaded


class TestSaveSettings:
    def test_creates_file(self):
        sd = _sd()
        sd.save_settings(dict(sd.SETTINGS_DEFAULTS))
        assert sd.SETTINGS_PATH.exists()

    def test_saves_correct_values(self):
        sd = _sd()
        custom = dict(sd.SETTINGS_DEFAULTS)
        custom['device'] = 'cuda'
        custom['max_checkpoints'] = 10
        sd.save_settings(custom)
        on_disk = json.loads(sd.SETTINGS_PATH.read_text())
        assert on_disk['device'] == 'cuda'
        assert on_disk['max_checkpoints'] == 10

    def test_roundtrip_preserves_all_keys(self):
        sd = _sd()
        sd.save_settings(dict(sd.SETTINGS_DEFAULTS))
        loaded = sd.load_settings()
        for key in sd.SETTINGS_DEFAULTS:
            assert key in loaded
