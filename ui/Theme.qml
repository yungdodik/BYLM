pragma Singleton
import QtQuick

// Theme.qml — the single design-token sheet for the whole app.
//
// Registration approach (documented per spec):
//   This file is a `pragma Singleton`. It is registered via the sibling
//   `ui/qmldir` line `singleton Theme 1.0 Theme.qml`. main.py calls
//   engine.addImportPath(<parent-of-ui>) so QML can `import ui` and then
//   reference `Theme.background`, `Theme.accent`, etc. from any page.
//   Chosen because it keeps tokens in ONE reusable file with zero per-page
//   plumbing — every screen reads the same singleton.
QtObject {
    // Colors come from the active theme (themeController / ThemeVM) so switching
    // or creating a theme in Settings recolors the whole app live. The literals
    // here are the built-in "BYLM Dark" palette and act as the fallback when the
    // controller isn't registered (e.g. headless QML checks in tests). Because
    // themeController.* are NOTIFYable properties, these bindings re-evaluate the
    // instant the active theme changes.
    readonly property bool _themed: (typeof themeController !== "undefined") && themeController !== null

    // Core palette (spec colors)
    readonly property color background: _themed ? themeController.background : "#101820"
    readonly property color accent:     _themed ? themeController.accent     : "#F2AA4C"
    // Secondary series color (e.g. validation-loss line on the loss graph)
    readonly property color accentAlt:  _themed ? themeController.accentAlt  : "#E06C75"

    // Surfaces / cards
    readonly property color surface:      _themed ? themeController.surface    : "#1a2632"
    readonly property color surfaceAlt:   _themed ? themeController.surfaceAlt : "#22303d"

    // Text
    readonly property color textPrimary:   _themed ? themeController.textPrimary   : "#f5f5f5"
    readonly property color textSecondary: _themed ? themeController.textSecondary : "#b8c2cc"
    readonly property color textMuted:     _themed ? themeController.textMuted     : "#6b7681"

    // Locked / disabled dots
    readonly property color locked: _themed ? themeController.locked : "#666666"

    // Text and icons drawn ON an accent-filled shape (buttons, the header band,
    // the Home cards). Every page used `background` for this, which only reads
    // while the background is dark — on a light theme it put pale text on a pale
    // button. Derived from the accent's perceived brightness instead, so it is
    // legible under every palette and no theme has to store it.
    readonly property color onAccent:
        (0.299 * accent.r + 0.587 * accent.g + 0.114 * accent.b) > 0.6
            ? "#101820" : "#ffffff"

    // App-wide font family, set on the Settings page and applied live. Plain
    // QtQuick Text/Controls don't auto-inherit a parent's font, so every page
    // binds font.family to this token explicitly (see docs/changelog.md).
    readonly property string fontFamily: _themed ? themeController.fontFamily : "Segoe UI"

    // Shape + motion
    readonly property int  radius:       14
    readonly property int  radiusLarge:  22
    readonly property int  animDuration: 220

    // Typography sizes
    readonly property int fontSmall:  13
    readonly property int fontBody:   16
    readonly property int fontTitle:  28
    readonly property int fontHero:   40
}
