"""Unit tests for SettingsVM — load defaults, edit, save, reload round-trip.

Headless (offscreen Qt). SETTINGS_PATH is redirected into a temp dir so nothing
touches real user data.

Run:  QT_QPA_PLATFORM=offscreen py -3.13 -m pytest tests/test_settings_vm.py -v
"""

import os
import sys
import json
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt6.QtGui import QGuiApplication  # noqa: E402
from PyQt6.QtCore import QCoreApplication  # noqa: E402

import config as sd  # noqa: E402
from ui.bridge.settings_vm import SettingsVM  # noqa: E402


@pytest.fixture(scope="session")
def app():
    inst = QCoreApplication.instance() or QGuiApplication.instance()
    if inst is None:
        inst = QGuiApplication(sys.argv[:1])
    return inst


@pytest.fixture(autouse=True)
def patch_settings_path(monkeypatch, tmp_path):
    monkeypatch.setattr(sd, "SETTINGS_PATH", tmp_path / "settings.json")


def test_loads_defaults(app):
    vm = SettingsVM()
    assert vm.device == sd.SETTINGS_DEFAULTS["device"]
    assert vm.checkpointInterval == sd.SETTINGS_DEFAULTS["checkpoint_interval"]
    assert vm.maxCheckpoints == sd.SETTINGS_DEFAULTS["max_checkpoints"]
    assert vm.logLevel == sd.SETTINGS_DEFAULTS["log_level"]
    assert vm.projectsDir == sd.SETTINGS_DEFAULTS["projects_dir"]


def test_edit_save_reload_roundtrip(app, tmp_path):
    # Must be a directory that EXISTS: load_settings() treats a stored
    # projects_dir that isn't on disk as stale and replaces it with the real
    # one (that check is what stopped Settings advertising a BYLM folder which
    # was never created).
    custom = tmp_path / "custom" / "projects"
    custom.mkdir(parents=True)
    vm = SettingsVM()
    vm.projectsDir = str(custom)
    vm.device = "cuda"
    vm.checkpointInterval = 7
    vm.maxCheckpoints = 12
    vm.logLevel = "debug"
    vm.save()

    # Persisted to disk.
    on_disk = json.loads(sd.SETTINGS_PATH.read_text())
    assert on_disk["device"] == "cuda"
    assert on_disk["checkpoint_interval"] == 7
    assert on_disk["max_checkpoints"] == 12
    assert on_disk["log_level"] == "debug"
    assert on_disk["projects_dir"] == str(custom)

    # A fresh VM reloads the same values (round-trip equals).
    vm2 = SettingsVM()
    assert vm2.device == "cuda"
    assert vm2.checkpointInterval == 7
    assert vm2.maxCheckpoints == 12
    assert vm2.logLevel == "debug"
    assert vm2.projectsDir == str(custom)


def test_save_preserves_unmanaged_keys(app):
    """confirm_delete isn't surfaced in the UI but must survive a save."""
    vm = SettingsVM()
    vm.device = "cpu"
    vm.save()
    on_disk = json.loads(sd.SETTINGS_PATH.read_text())
    assert "confirm_delete" in on_disk


def test_reload_discards_unsaved_edits(app):
    sd.save_settings({**sd.SETTINGS_DEFAULTS, "device": "cpu"})
    vm = SettingsVM()
    assert vm.device == "cpu"
    vm.device = "cuda"          # unsaved edit
    vm.reload()
    assert vm.device == "cpu"   # back to disk value


def test_option_lists(app):
    vm = SettingsVM()
    assert vm.deviceOptions() == ["auto", "cpu", "cuda"]
    assert vm.logLevelOptions() == ["debug", "info", "warning", "error"]
