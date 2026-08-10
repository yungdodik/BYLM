# ui/ — QML front-end (v0.6+)

The UI is **QML (Qt Quick)** driven by Python **ViewModels** (MVVM). QML draws;
the ViewModels hold all logic and talk directly to `backend/` (the old thin
`controllers/` glue layer was removed — its two real behaviours, `rename_project`
and workflow-state gating, moved onto `ProjectManager`/`Project`).
Full spec: see `../CLAUDE.md` → "# QML Redesign Spec — v0.6.x (Plan of Record)".

## Layout
```
main.qml            ApplicationWindow + StackView (card-stack nav, slide anims)
Theme.qml           singleton design tokens (colors #101820/#F2AA4C, radius, anim)
qmldir              registers the Theme singleton
pages/              one screen each: Home, NewProject, Projects, Settings,
                    Dashboard, Inference
pages/wizard/       the New Project wizard's per-step views (Name, Branch,
                    Dataset, Preprocess, Tokenizer, Architecture, Model, Hyperparameters)
components/         reusable QML: NavHeader (home btn + gear), StepDots
                    (vertical progress), LossCanvas (live loss chart)
bridge/             Python QObject ViewModels (the logic):
                      app_controller.py  nav + version
                      new_project_vm.py  wizard: branch, per-step save, gating, resume
                      training_vm.py     Dashboard: live training, loss/val/perplexity, export
                      projects_model.py  My Projects list (QAbstractListModel), stage summaries
                      settings_vm.py     Settings load/save
```

## How it's wired
- `main.py` sets `QT_QUICK_CONTROLS_STYLE=Basic`, builds the ViewModels, exposes them
  to QML as context properties (`appController`, `projectsModel`, ...), then loads `main.qml`.
- QML calls VM `@pyqtSlot` methods and binds to `pyqtProperty` values; VMs emit signals
  that QML `Connections` react to (e.g. `openProjectRequested` → push Dashboard).

## Rules
- **All logic goes in `bridge/` ViewModels** (they're unit-testable headless); keep QML thin.
- Read colors/sizes from `Theme.*` — never hardcode.
- `backend/` stays UI-agnostic; don't put Qt in it.

## The old Widgets UI
`main_window.py`, `dialogs/`, `widgets/` are the **retired** PyQt6 Widgets UI, kept only
as porting reference. They are not loaded by `main.py`. Prefer deleting them once nothing
else needs porting.

## Tests
- Per-screen VM tests + `tests/test_integration_e2e.py` (full lifecycle) +
  `tests/test_qml_headless.py` (QML loads clean). Run headless:
  `QT_QPA_PLATFORM=offscreen py -3.13 -m pytest`
