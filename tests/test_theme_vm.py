"""Unit tests for ThemeVM — the built-in theme palettes, and the font-family
setting (options list, default, persist/reload round-trip, unknown names).

Headless (offscreen Qt). SETTINGS_PATH is redirected into a temp dir so
nothing touches real user data.

Run:  QT_QPA_PLATFORM=offscreen py -3.13 -m pytest tests/test_theme_vm.py -v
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
from ui.bridge.theme_vm import (  # noqa: E402
    ThemeVM, FONT_NAMES, DEFAULT_FONT, BUILTIN, TOKENS, DEFAULT_THEME)


def _luminance(hex_color):
    """WCAG relative luminance of '#rrggbb'."""
    def channel(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def _contrast(a, b):
    la, lb = sorted((_luminance(a), _luminance(b)))
    return (lb + 0.05) / (la + 0.05)


def _rgb_distance(a, b):
    ha, hb = a.lstrip("#"), b.lstrip("#")
    return sum((int(ha[i:i + 2], 16) - int(hb[i:i + 2], 16)) ** 2
               for i in (0, 2, 4)) ** 0.5


@pytest.fixture(scope="session")
def app():
    inst = QCoreApplication.instance() or QGuiApplication.instance()
    if inst is None:
        inst = QGuiApplication(sys.argv[:1])
    return inst


@pytest.fixture(autouse=True)
def patch_settings_path(monkeypatch, tmp_path):
    monkeypatch.setattr(sd, "SETTINGS_PATH", tmp_path / "settings.json")


@pytest.mark.parametrize("name", sorted(BUILTIN))
def test_every_builtin_theme_is_complete_and_legible(name, app):
    """A shipped theme must define every token as a real hex colour, keep its
    body text readable on its own background, and keep the two loss lines
    (accent = training, accentAlt = validation) tellable apart on the graph."""
    palette = BUILTIN[name]
    assert set(palette) == set(TOKENS), f"{name} is missing or inventing tokens"
    for token, value in palette.items():
        assert len(value) == 7 and value.startswith("#"), f"{name}.{token}={value}"
        int(value[1:], 16)  # raises if it isn't hex

    assert _contrast(palette["textPrimary"], palette["background"]) >= 7.0, (
        f"{name}: body text is hard to read on its own background")
    # Distance in RGB, not contrast: two lines can differ clearly by hue while
    # matching in brightness (teal vs magenta), which a contrast ratio calls
    # identical. 55 is comfortably below every shipped pair and well above a
    # palette that reuses one colour twice.
    assert _rgb_distance(palette["accent"], palette["accentAlt"]) >= 55, (
        f"{name}: the training and validation loss lines look the same")


def test_builtin_themes_can_be_selected_and_never_deleted(app):
    vm = ThemeVM()
    assert vm.activeTheme == DEFAULT_THEME
    assert set(vm.themeNames) == set(BUILTIN)

    for name in BUILTIN:
        vm.setActiveTheme(name)
        assert vm.activeTheme == name
        assert vm.background == BUILTIN[name]["background"]
        assert vm.deleteTheme(name) is False, "built-ins are not deletable"
        assert name in vm.themeNames


def test_default_font_is_segoe_ui(app):
    vm = ThemeVM()
    assert vm.fontFamily == "Segoe UI" == DEFAULT_FONT


def test_font_options_are_exactly_the_windows_fonts(app):
    vm = ThemeVM()
    values = [opt["value"] for opt in vm.fontOptions()]
    assert values == ["Segoe UI", "Calibri", "Verdana", "Georgia", "Consolas",
                      "Cambria", "Times New Roman"]
    assert set(FONT_NAMES) == set(values)
    # Every option has a plain-language label, not just the bare font name.
    assert all(len(opt["label"]) > len(opt["value"]) for opt in vm.fontOptions())


def test_set_font_family_persists_and_reloads(app):
    vm = ThemeVM()
    vm.setFontFamily("Consolas")
    assert vm.fontFamily == "Consolas"

    on_disk = json.loads(sd.SETTINGS_PATH.read_text())
    assert on_disk["font_family"] == "Consolas"

    vm2 = ThemeVM()
    assert vm2.fontFamily == "Consolas"


def test_unknown_font_name_is_ignored(app):
    vm = ThemeVM()
    vm.setFontFamily("Comic Sans MS")  # not in the shipped list
    assert vm.fontFamily == DEFAULT_FONT


def test_setting_font_does_not_disturb_theme_keys(app):
    """font_family is a separate flat key — must not clobber active_theme /
    custom_themes, same read-modify-write contract ThemeVM already keeps with
    SettingsVM's keys."""
    vm = ThemeVM()
    vm.createTheme("Midnight", {"background": "#000000"})
    vm.setFontFamily("Georgia")

    on_disk = json.loads(sd.SETTINGS_PATH.read_text())
    assert on_disk["active_theme"] == "Midnight"
    assert "Midnight" in on_disk["custom_themes"]
    assert on_disk["font_family"] == "Georgia"
