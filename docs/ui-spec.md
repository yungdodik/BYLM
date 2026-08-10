# UI Spec — QML

Authoritative description of the current UI. Read this before any UI work.
Component reference: [architecture.md](architecture.md).

Back to [CLAUDE.md](../CLAUDE.md).

## Foundation
- **Render layer:** `ui/` is built in **QML (Qt Quick)** using the
  **`QtQuick.Controls.Basic`** style (fully restyleable; the default desktop
  style is not).
- `backend/` has no Qt imports; only `ui/` talks to Qt.
- **Architecture = MVVM.** One QObject ViewModel per screen in `ui/bridge/`,
  each wrapping the existing backend. QML never talks to backend
  directly — only through these ViewModels (`setContextProperty` /
  `qmlRegisterType`). Project list = a `QAbstractListModel` (`ProjectsModel`).
- **Navigation:** a single `ApplicationWindow` hosting a **`StackView`** (card
  stack: push = slide in, pop = Back/Home). No modal dialogs — everything is a
  page inside one window.

## Theme (`ui/Theme.qml`, a singleton design-token sheet)
Every screen reads tokens from here; theming = edit one file (or switch themes
in Settings). Base tokens: `background` `#101820`, `accent` `#F2AA4C`, plus
text colors, `radius`, `animDuration`. Nine built-in themes ship (see Settings
below); custom themes add more at runtime.

## Screens
**Home** — logo placeholder (top-left), settings gear (top-right), three
centered rounded accent cards (**Start new project · My projects ·
Inference**), build-version line bottom-right (grey, from `config.VERSION`).

**New Project wizard** — one window, one step visible at a time, with a
vertical dot progress sidebar on the right (accent = done/current, grey `#666`
= locked). **Back** (grey) + **Next** (accent) bottom-right. Home button
top-left exits anytime (progress already saved).
- **Branches after Name:** *"Fine-tune existing model, or build from
  scratch?"* — shows only the fitting steps:
  - *From scratch:* Name → Dataset → Preprocess → Train tokenizer → Design
    architecture → Hyperparameters
  - *Fine-tune:* Name → Dataset → Preprocess → Pick base model →
    Hyperparameters
  - The Base model step offers a ready-made model (GPT-2 small/medium/large,
    downloaded once into a shared cache) or one of the user's own trained
    models (its tokenizer and `model_config` are copied verbatim — every
    dimension must match the checkpoint). Either way the base is frozen and
    only small **LoRA** adapters train; with the 4-bit/8-bit memory saver on,
    that's QLoRA. Adapters are merged back into the weights on save, so
    checkpoints, Inference and Export are identical to a from-scratch run's.
- **Back-only free movement** (completed steps editable; locked steps stay
  locked, per workflow gating). **Next** saves that step to disk then
  advances (auto-save per step). On the final step Next becomes **Finish** →
  lands on that project's Dashboard.

**Dataset step — three sources.** A third `sourceToggle` button, **"My own
dataset"**, sits beside "Recommended for a first model" and "Search all
datasets online". Picking it swaps the panel for a dashed drop zone (drag a
file or folder, or two "browse for a file" / "browse for a folder" links —
one entry point either way, `pick(path)` routes on `Path.is_dir()`). After a
pick, the zone collapses to a chip (📁/📄 + path + `Change…` / `Re-read`),
below which sits: the summary line (`1,204 files · 380 MB · 12,450
examples` — always "examples", never "rows"), a notice stack (refusal →
size warning → encoding guess → dead-path note → collapsed failure list,
worst-to-mildest), the column-choice control, then the shared `PreviewPane`.
The selection parse runs off-thread and reports byte progress into the
existing `DownloadBus` strip, its verb now settable and set to `"Reading"`.

**The column-choice control** (Hub, local and catalog alike, always visible):
a checkbox list of columns, each with its first value, prefilled from
`guess_columns`; a mode switch between "one column of writing" (default,
multi-select) and "a question and its answer in two columns" (named
prompt/context/answer dropdowns). `.txt`/`.md` sources show nothing; a folder
of structured files with mixed headers shows one sentence instead and picks
automatically per file.

**Preprocess step — rebuilt.** Two presets — "Clean it up (recommended)" (six
cleaners on by default) and "Leave my text exactly as it is" (all off) — plus
a collapsed **Advanced** list: the fixed nine-row pipeline (declaration order
is pipeline order) each with an `InfoButton` describing what it does to the
text, plus the `remove_matches` regex field. Touching any individual box
flips the preset header to **Custom**. The regex field validates inline
(`Next` blocked on an invalid pattern) and sits next to a "Regex help" link to
regex101.com — the app's first `Qt.openUrlExternally` call. Filter effects
(`remove_duplicates`) have no diff to show in the preview pane, so they report
as a counted note underneath it instead (*"412 of 12,450 rows are
duplicates"*), sourced from the selection-time parse, never a fresh pass per
click. `drop_empty_rows` is never shown — it always runs, last.

**My Projects** — rows = name + stage-aware summary line (`120M · WikiText ·
AdamW · Finished (6 epochs)`; `WikiText · Setup 3/6`; `… · Training — epoch
3/6`). Half-configured projects are resumable. Row click = Launch (resume
wizard if unfinished, else Dashboard). 3-dot menu: Launch / Rename / Delete /
Properties (read-only spec sheet — all editing happens in the wizard).
Training is never auto-started from this menu.

**Dashboard** — single adaptive screen: description/specs (top), graph
(middle), logs (bottom); buttons swap by state — *Start training* (idle) →
*Pause · Stop* (running) → *Export · Run inference · Retrain* (done).
Training is launched only here, by deliberate press.
- **Graph:** training loss + validation loss, with perplexity as a readout —
  never "accuracy" (not meaningful for LMs). Drawn with a custom QML `Canvas`
  (ports the old QPainter loss-curve logic).

**Inference** — runs the user's own trained projects, nothing else:
- **Project** dropdown — only projects that have a checkpoint *and* an
  architecture *and* a tokenizer. Arriving from a Dashboard preselects that
  project.
- **Checkpoint** dropdown — from `ModelExporter.get_checkpoints`
  (`<project>/checkpoints/*.pth`), last entry preselected (`best.pth` when one
  exists).
- **Prompt** box → **Generate / Stop / Clear**, output streamed piece by piece
  into a read-only pane.
- **Knobs:** *How much to write* (max new tokens) and *Creativity*
  (temperature), each with a plain-language InfoButton. Top-k is fixed at 40,
  not exposed.
- A standing note explains that a small locally-trained model mostly writes
  nonsense — the expected result, not a bug.

**Settings** — flat, uncategorized list: Projects folder · Training device ·
Checkpoint interval · Max checkpoints · Log level · **Theme** (9 built-ins +
"New…" custom-theme editor) · **Font** (6 fonts every Windows install ships).
- Theme colors live in `ThemeVM.BUILTIN`; `Theme.qml` binds to them, so a
  switch recolors the app live. `accent`/`accentAlt` double as the
  training/validation loss lines — they must stay visually distinct. Text
  drawn *on* an accent fill uses `Theme.onAccent`, derived from the accent's
  brightness — never `Theme.background`, which only reads on a dark theme.

## Cross-cutting
- **Home/logo button:** logo placeholder on Home only; every other page shows
  a Home button in that corner (pops StackView to root).
- **Dropdowns:** always `AppComboBox` (components/), never a plain
  `ComboBox` — the Basic style sizes the popup to the control, so long
  entries get elided in the open list.
- **Version:** `config.VERSION` is the single source of truth, shown on Home.

## File layout
```
ui/
  main.qml              ApplicationWindow + StackView host
  Theme.qml             singleton design tokens
  pages/                Home / NewProject / Projects / Settings / Dashboard / Inference .qml
  components/           reusable QML (StepDots, LossCanvas, ProjectRow, NavHeader, ...)
  bridge/               app_controller.py, projects_model.py, new_project_vm.py,
                         training_vm.py, inference_vm.py, settings_vm.py,
                         theme_vm.py  (QObject ViewModels)
main.py                 -> QQmlApplicationEngine
```

## Deferred (in scope, later)
- Swapping between several adapters on one base model, which the
  merge-on-save design trades away.
