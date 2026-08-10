"""QML bridge ViewModels (MVVM). QObject wrappers that QML talks to instead of
touching backend directly.

Deliberately empty: re-exporting the ViewModels here made `import
ui.bridge.wizard_rules` drag in every QObject and therefore PyQt6, which defeats
the point of keeping the wizard's rules, step table and draft Qt-free. Import
the submodule you actually want.
"""
