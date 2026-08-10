"""ThemeVM — app-wide color-theme controller (MVVM).

Owns the ACTIVE color palette. `ui/Theme.qml` (the design-token singleton every
page reads) binds its color tokens to this object, so changing the active theme
here recolors the whole app live. Nine built-in themes ship (see BUILTIN below);
the user can also create custom themes and switch to them.

Also owns the app-wide font family (a single global pick, not per-theme, same
appearance concern Theme.qml already delegates here) — persisted as the flat
key `font_family`.

Persistence lives in the shared settings store (config.load_settings /
save_settings): `active_theme` (str) + `custom_themes` ({name: {token: hex}})
+ `font_family` (str). Both this and SettingsVM read-modify-write that file so
neither clobbers the other's keys.

Registered as the context property "themeController".
"""

from PyQt6.QtCore import QObject, pyqtSlot, pyqtProperty, pyqtSignal

from config import load_settings, save_settings

# The color tokens a theme defines. Shape/motion/typography tokens in Theme.qml
# are NOT themeable (yet) — only colors.
TOKENS = (
    "background", "accent", "accentAlt",
    "surface", "surfaceAlt",
    "textPrimary", "textSecondary", "textMuted", "locked",
)

# Fonts every Windows install ships, picked (and worded) for a non-programmer
# and to fit the app's clean dark/orange look. (value, label) — label is what
# shows in the Settings combo.
FONT_OPTIONS = (
    ("Segoe UI", "Segoe UI — clean default"),
    ("Calibri", "Calibri — soft and rounded"),
    ("Verdana", "Verdana — wide and easy to read"),
    ("Georgia", "Georgia — classic serif"),
    ("Consolas", "Consolas — monospace"),
    ("Cambria", "Cambria — elegant serif"),
    ("Times New Roman", "Times New Roman — traditional serif"),
)
FONT_NAMES = tuple(v for v, _ in FONT_OPTIONS)
DEFAULT_FONT = "Segoe UI"

# Built-in, non-deletable themes. Kept here (not on disk) so a fresh install
# always has valid themes. "BYLM Dark" is the original Theme.qml palette and the
# default; the rest are ready-made alternatives.
#
# Two tokens carry rules rather than taste:
#   * `accent` and `accentAlt` are the training-loss and validation-loss lines on
#     the Dashboard graph, so they must stay clearly distinguishable — a palette
#     whose two brand colors are near-neighbours gets a deliberately separated
#     accentAlt (Monochrome, Sunset).
#   * text drawn on an accent-filled button is NOT a stored token: Theme.qml
#     derives `onAccent` from the accent's brightness, which is what lets the
#     light themes below work at all.
BUILTIN = {
    "BYLM Dark": {
        "background": "#101820", "accent": "#F2AA4C", "accentAlt": "#E06C75",
        "surface": "#1a2632", "surfaceAlt": "#22303d",
        "textPrimary": "#f5f5f5", "textSecondary": "#b8c2cc",
        "textMuted": "#6b7681", "locked": "#666666",
    },
    # The original palette on light grey instead of near-black. Same orange.
    "BYLM Light": {
        "background": "#e9ebed", "accent": "#F2AA4C", "accentAlt": "#C0503F",
        "surface": "#f6f7f8", "surfaceAlt": "#dcdfe3",
        "textPrimary": "#101820", "textSecondary": "#3f4a55",
        "textMuted": "#6b7681", "locked": "#b0b6bc",
    },
    # inspoai.io "best color combinations for mobile apps" #1, #9, #10, #13.
    "Ocean": {
        "background": "#0f1620", "accent": "#1A73E8", "accentAlt": "#4A90D9",
        "surface": "#172231", "surfaceAlt": "#1f2e40",
        "textPrimary": "#F8F9FA", "textSecondary": "#b9c4d0",
        "textMuted": "#6f7d8c", "locked": "#55606d",
    },
    "Monochrome": {
        # Monochrome by design: the palette's own second color (#E8E8E8) is
        # indistinguishable from the white accent on the loss graph, so the
        # validation line gets a mid grey instead.
        "background": "#000000", "accent": "#FFFFFF", "accentAlt": "#8e8e8e",
        "surface": "#141414", "surfaceAlt": "#1f1f1f",
        "textPrimary": "#FFFFFF", "textSecondary": "#b5b5b5",
        "textMuted": "#7a7a7a", "locked": "#4a4a4a",
    },
    "Blurple": {
        "background": "#23272A", "accent": "#5865F2", "accentAlt": "#EB459E",
        "surface": "#2c3136", "surfaceAlt": "#36393f",
        "textPrimary": "#FFFFFF", "textSecondary": "#b9bbbe",
        "textMuted": "#72767d", "locked": "#4f545c",
    },
    "Teal": {
        "background": "#252423", "accent": "#008272", "accentAlt": "#C239B3",
        "surface": "#302f2e", "surfaceAlt": "#3b3a39",
        "textPrimary": "#F3F2F1", "textSecondary": "#c8c6c4",
        "textMuted": "#8a8886", "locked": "#605e5c",
    },
    # #F8B2B2 / #AF719D / #8B639B / #403D88 — all four used.
    "Orchid": {
        "background": "#1e1c3f", "accent": "#F8B2B2", "accentAlt": "#AF719D",
        "surface": "#403D88", "surfaceAlt": "#8B639B",
        "textPrimary": "#f6f0f6", "textSecondary": "#cfc7de",
        "textMuted": "#9a93bb", "locked": "#5d5896",
    },
    # #9CB080 / #618764 / #2B5748 / #273338 — all four used.
    "Forest": {
        "background": "#273338", "accent": "#9CB080", "accentAlt": "#618764",
        "surface": "#2B5748", "surfaceAlt": "#36664f",
        "textPrimary": "#eef1e8", "textSecondary": "#c2ccbb",
        "textMuted": "#8b9686", "locked": "#4b574f",
    },
    # #FF9A86 / #FFB399 / #FFD6A6 / #FFF0BE — a light theme; the palette has no
    # dark tone, so text is a deep warm brown and the validation line is a
    # darkened terracotta (its own neighbours are too close to tell apart).
    "Sunset": {
        "background": "#FFF0BE", "accent": "#FF9A86", "accentAlt": "#B4553C",
        "surface": "#FFF7DA", "surfaceAlt": "#FFD6A6",
        "textPrimary": "#4a2f26", "textSecondary": "#7a5548",
        "textMuted": "#a37f6d", "locked": "#d9bda0",
    },
}
DEFAULT_THEME = "BYLM Dark"


class ThemeVM(QObject):
    themeChanged = pyqtSignal()   # active palette changed -> Theme.qml rebinds
    themesChanged = pyqtSignal()  # the LIST of themes changed (create/delete)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._custom = {}
        self._active = DEFAULT_THEME
        self._font = DEFAULT_FONT
        self._load()

    # --- persistence -------------------------------------------------------
    def _load(self):
        s = load_settings()
        raw = s.get("custom_themes", {}) or {}
        # Keep only well-formed entries so a corrupt file can't break theming.
        self._custom = {
            str(name): {t: str(cols[t]) for t in TOKENS if t in cols}
            for name, cols in raw.items() if isinstance(cols, dict)
        }
        active = s.get("active_theme", DEFAULT_THEME)
        self._active = active if active in self._all() else DEFAULT_THEME
        font = s.get("font_family", DEFAULT_FONT)
        self._font = font if font in FONT_NAMES else DEFAULT_FONT

    def _persist(self):
        """Read-modify-write the shared settings file (only our three keys)."""
        s = load_settings()
        s["active_theme"] = self._active
        s["custom_themes"] = self._custom
        s["font_family"] = self._font
        save_settings(s)

    # --- theme lookup ------------------------------------------------------
    def _all(self):
        """{name: {token: hex}} for every theme (built-in first)."""
        return {**BUILTIN, **self._custom}

    def _palette(self):
        """The active theme's tokens, with any missing token filled from the
        built-in default so no token is ever undefined."""
        return {**BUILTIN[DEFAULT_THEME], **self._all().get(self._active, {})}

    # --- properties QML binds to ------------------------------------------
    @pyqtProperty("QStringList", notify=themesChanged)
    def themeNames(self):
        return list(self._all().keys())

    @pyqtProperty(str, notify=themeChanged)
    def activeTheme(self):
        return self._active

    # One string property per color token (Theme.qml binds color: to these).
    @pyqtProperty(str, notify=themeChanged)
    def background(self): return self._palette()["background"]
    @pyqtProperty(str, notify=themeChanged)
    def accent(self): return self._palette()["accent"]
    @pyqtProperty(str, notify=themeChanged)
    def accentAlt(self): return self._palette()["accentAlt"]
    @pyqtProperty(str, notify=themeChanged)
    def surface(self): return self._palette()["surface"]
    @pyqtProperty(str, notify=themeChanged)
    def surfaceAlt(self): return self._palette()["surfaceAlt"]
    @pyqtProperty(str, notify=themeChanged)
    def textPrimary(self): return self._palette()["textPrimary"]
    @pyqtProperty(str, notify=themeChanged)
    def textSecondary(self): return self._palette()["textSecondary"]
    @pyqtProperty(str, notify=themeChanged)
    def textMuted(self): return self._palette()["textMuted"]
    @pyqtProperty(str, notify=themeChanged)
    def locked(self): return self._palette()["locked"]

    # App-wide font family. Reuses themeChanged (font is the same "recolor the
    # whole UI live" appearance concern as the color tokens above) rather than
    # adding a second signal Theme.qml would need to bind against.
    @pyqtProperty(str, notify=themeChanged)
    def fontFamily(self): return self._font

    # --- slots QML calls ---------------------------------------------------
    @pyqtSlot(result="QVariantList")
    def fontOptions(self):
        """[{value, label}] for the Settings font combo, plain-language labels
        for a non-programmer."""
        return [{"value": v, "label": lbl} for v, lbl in FONT_OPTIONS]

    @pyqtSlot(str)
    def setFontFamily(self, name):
        name = str(name)
        if name in FONT_NAMES and name != self._font:
            self._font = name
            self._persist()
            self.themeChanged.emit()
    @pyqtSlot(str, result="QVariantMap")
    def paletteOf(self, name):
        """Tokens for `name` (default palette if unknown) — seeds the editor."""
        return {**BUILTIN[DEFAULT_THEME], **self._all().get(str(name), {})}

    @pyqtSlot(str)
    def setActiveTheme(self, name):
        name = str(name)
        if name in self._all() and name != self._active:
            self._active = name
            self._persist()
            self.themeChanged.emit()

    @pyqtSlot(str, "QVariantMap", result=bool)
    def createTheme(self, name, colors):
        """Create/overwrite a custom theme and switch to it. Missing tokens are
        filled from the built-in default. Returns False on an empty/reserved
        name (BYLM Dark is not overwritable)."""
        name = str(name).strip()
        if not name or name in BUILTIN:
            return False
        cols = dict(colors) if colors else {}
        self._custom[name] = {t: str(cols.get(t, BUILTIN[DEFAULT_THEME][t]))
                              for t in TOKENS}
        self._active = name
        self._persist()
        self.themesChanged.emit()
        self.themeChanged.emit()
        return True

    @pyqtSlot(str, result=bool)
    def deleteTheme(self, name):
        """Delete a custom theme. Built-in is protected. If the active theme is
        deleted, fall back to the default."""
        name = str(name)
        if name in self._custom:
            del self._custom[name]
            if self._active == name:
                self._active = DEFAULT_THEME
            self._persist()
            self.themesChanged.emit()
            self.themeChanged.emit()
            return True
        return False
