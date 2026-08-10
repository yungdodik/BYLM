"""SettingsVM — ViewModel for the Settings page (MVVM).

Wraps the settings store in config.py (load_settings / save_settings — the same
%APPDATA%/BYLM/settings.json the trainer reads). QML
binds to typed properties and calls save(); no logic lives in the view.

Fields (flat, uncategorized): projects folder, training device, checkpoint
interval, max checkpoints, log level. The "Theme" row is a disabled placeholder
handled entirely in QML.

Registered as the context property "settingsVM".
"""

from PyQt6.QtCore import QObject, pyqtSlot, pyqtProperty, pyqtSignal

from config import load_settings, save_settings, SETTINGS_DEFAULTS as DEFAULTS


class SettingsVM(QObject):
    changed = pyqtSignal()
    saved = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._s = load_settings()

    # --- Reload / persist --------------------------------------------------
    @pyqtSlot()
    def reload(self):
        """Re-read settings from disk (discards unsaved edits)."""
        self._s = load_settings()
        self.changed.emit()

    # Keys this VM owns. Everything else in settings.json (e.g. ThemeVM's
    # active_theme / custom_themes) is left untouched on save.
    _MANAGED = ("projects_dir", "device", "checkpoint_interval",
                "max_checkpoints", "log_level", "confirm_delete")

    @pyqtSlot()
    def save(self):
        """Persist this VM's values. Read-modify-write so keys owned by other
        controllers (ThemeVM writes theme keys to the same file) survive."""
        disk = load_settings()
        for k in self._MANAGED:
            if k in self._s:
                disk[k] = self._s[k]
        save_settings(disk)
        self.saved.emit()

    # --- Typed properties bound from QML ----------------------------------
    @pyqtProperty(str, notify=changed)
    def projectsDir(self):
        return str(self._s.get("projects_dir", DEFAULTS["projects_dir"]))

    @projectsDir.setter
    def projectsDir(self, v):
        v = str(v)
        if v != self._s.get("projects_dir"):
            self._s["projects_dir"] = v
            self.changed.emit()

    @pyqtProperty(str, notify=changed)
    def device(self):
        return str(self._s.get("device", DEFAULTS["device"]))

    @device.setter
    def device(self, v):
        v = str(v)
        if v != self._s.get("device"):
            self._s["device"] = v
            self.changed.emit()

    @pyqtProperty(int, notify=changed)
    def checkpointInterval(self):
        return int(self._s.get("checkpoint_interval", DEFAULTS["checkpoint_interval"]))

    @checkpointInterval.setter
    def checkpointInterval(self, v):
        v = int(v)
        if v != self._s.get("checkpoint_interval"):
            self._s["checkpoint_interval"] = v
            self.changed.emit()

    @pyqtProperty(int, notify=changed)
    def maxCheckpoints(self):
        return int(self._s.get("max_checkpoints", DEFAULTS["max_checkpoints"]))

    @maxCheckpoints.setter
    def maxCheckpoints(self, v):
        v = int(v)
        if v != self._s.get("max_checkpoints"):
            self._s["max_checkpoints"] = v
            self.changed.emit()

    @pyqtProperty(str, notify=changed)
    def logLevel(self):
        return str(self._s.get("log_level", DEFAULTS["log_level"]))

    @logLevel.setter
    def logLevel(self, v):
        v = str(v)
        if v != self._s.get("log_level"):
            self._s["log_level"] = v
            self.changed.emit()

    # --- Option lists for QML combos --------------------------------------
    @pyqtSlot(result="QVariantList")
    def deviceOptions(self):
        return ["auto", "cpu", "cuda"]

    @pyqtSlot(result="QVariantList")
    def logLevelOptions(self):
        return ["debug", "info", "warning", "error"]

    # --- Generic setter kept for compatibility ----------------------------
    @pyqtSlot(str, str)
    def setValue(self, key: str, value: str):
        """Persist-in-memory a single value by settings key (string form)."""
        if key in ("checkpoint_interval", "max_checkpoints"):
            try:
                self._s[key] = int(value)
            except (TypeError, ValueError):
                return
        else:
            self._s[key] = value
        self.changed.emit()
