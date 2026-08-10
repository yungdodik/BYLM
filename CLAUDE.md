# BYLM — Build Your Language Model

Desktop app (Windows/macOS/Linux) that lets a non-programmer **train or fine-tune
a language model locally**, with no code: pick a dataset, clean it, train a
tokenizer, design an architecture, set hyperparameters, train, export. It all
runs on the user's own machine — no cloud, no telemetry.

**Version:** 0.22.15-alpha · **Status:** feature-complete. Both paths (scratch,
and fine-tune with LoRA/QLoRA) work end to end — Hub dataset or your own files,
preprocess, train, resume, Inference, export.

## Detailed docs — keep THIS file 150–200 lines, put detail in these
| File | What's in it |
|------|--------------|
| [docs/architecture.md](docs/architecture.md) | Data flow, every backend module + its API, the wizard's Qt-free rule layer, error-handling rules, full workflow-gating table |
| [docs/ui-spec.md](docs/ui-spec.md) | **Authoritative UI spec** — screens, theme tokens, navigation. Read before any UI work |
| [docs/changelog.md](docs/changelog.md) | Every fix per version, plus superseded design decisions |
| [docs/roadmap.md](docs/roadmap.md) | Phases, deferred features, performance/security notes, open questions |
| [docs/model-compat-scan.md](docs/model-compat-scan.md) | `tools/compat_scan.py` — which Hub architectures the fine-tune path really supports; why pre-quantized repos are refused |

## Running it
```
py -3.13 main.py              # start the app  (NEVER `python` — not on PATH here)
py -3.13 -m pytest tests -q   # 682 passed, 1 skipped, all must pass
py -3.13 build_exe.py         # PyInstaller one-folder build via BYLM.spec
```

## Layout
```
main.py           entry point -> QQmlApplicationEngine (build_engine)
config.py         paths, VERSION, app settings store (load_settings/save_settings)
backend/          all real work; no Qt imports. `__init__.py` is EMPTY on
                  purpose — import the submodule, never re-export here.
                  project, project_manager, dataset_manager, dataset_search,
                  dataset_preprocessor, local_dataset, tokenizer_manager,
                  architecture_builder, hyperparameter_manager,
                  pretrained_manager, model_trainer, model_exporter
                  prepared_dataset a project's ready-to-train rows: where they
                                   are, are they valid, build them (the four
                                   dataset modules are ingredients behind it)
                  dataset_choice   which columns, may we advance: the guess,
                                   the refusal, the notice lines
                  model_loader     the one way to load a trained project
                  text_generator   the inference sampling loop (KV-cached)
                  estimates        params / memory / dataset-fit math
                  context_window   how long the examples really are
                  capabilities     what precisions this machine can run
                  hf_mode          the global online/offline flag + its lock
  templates/      the defs.py source: defs_head + one block_* + defs_tail
ui/
  main.qml        ApplicationWindow + StackView host
  Theme.qml       design tokens (singleton, registered via ui/qmldir)
  pages/          Home, NewProject, Projects, Dashboard, Settings, Inference
  pages/wizard/   the 8 wizard steps (table in bridge/wizard_steps.py)
  components/     StepDots, LossCanvas, PreviewPane, NavHeader, InfoButton,
                  AppComboBox (every dropdown — plain ComboBox elides)
  bridge/         QObject ViewModels — the ONLY thing QML talks to. Empty
                  `__init__.py`, same rule as backend's. Plus three Qt-free
                  modules — wizard_steps (step table), wizard_rules (one
                  validate per step), project_draft (all wizard state + its
                  config.json round-trip) — and jobs.py / download_bus.py
tools/  compat_scan.py, the Hub-arch sweep
tests/  pytest suite (headless; QML checks run offscreen)
```
User data lives outside the repo in `%APPDATA%/ml_app/` (projects, dataset and
tokenizer caches, `projects.json`); app preferences in `%APPDATA%/BYLM/settings.json`.

## Architecture in one paragraph
**MVVM.** `backend/` knows nothing about the UI. Each screen has one QObject
ViewModel in `ui/bridge/` (`AppController`, `ProjectsModel`, `NewProjectVM`,
`TrainingVM`, `InferenceVM`, `SettingsVM`, `ThemeVM`, plus `DatasetSearchVM` and
`ModelSearchVM` for the two Hub browsers — the wizard's own `ModelSearchVM`
instance is its own context property, `wizardModelSearch`), all registered in
`main.build_engine`. QML is a thin view: it binds to properties and calls
`@pyqtSlot` methods; it **never imports backend directly**. Navigation is a
single `StackView` — pages push/pop, no modal dialogs.

---

## Rules that bite if you break them

**Shell:** always `py -3.13`. `python` is not on PATH on this machine.

**Version:** `config.VERSION` is the single source of truth (shown on Home). Bump
it on every meaningful change and note it in [the changelog](docs/changelog.md),
in one or two sentences: what changed, plus the single trap worth remembering.
`MAJOR.FEATURE.FIX` — **each part counts independently, it is not decimal.** 9
does not roll over: 0.9.9 → 0.9.10 for a fix, only a real feature makes it
0.10.0. Never bump a digit the change didn't earn.

**Workflow gating is sequential.** Each step unlocks the next; the wizard and
`Project.workflow_state()` both enforce it. Order: dataset → preprocess →
tokenizer → architecture → hyperparameters → train → export. Full flag table in
[docs/architecture.md](docs/architecture.md).

**One gate per step, and it returns a sentence.** Each step has exactly one
`wizard_rules.validate_<step>(draft, state)` returning why Next is blocked, else
`None`; `canAdvance` IS "that reason is None" and `next()` shows it. Never add a
second bool arm for the button — the pair that existed before drifted. `apply`
and `preview` are bound onto the step table by `bind_handlers()` at the bottom of
`new_project_vm.py`, so a step without one fails at import, not on the button.

**A project's rows have one owner: `backend/prepared_dataset.py`.** Where they
are, whether they're still valid, and building them all go through it; the four
dataset modules are ingredients behind it. Never re-derive the folder — it is
`Project.PREPARED_DIRNAME` (the generated `defs.py`, which cannot import
`backend/`, copies that name as a literal).

**`vocab_size` belongs to the tokenizer, never the architecture UI.** Read from
`tokenizer/metadata.json` at save time; add no vocab field to that step.

**Training starts only on a deliberate press on the Dashboard.** Never auto-start
it from project load, the projects list, or a menu.

**Long jobs run off the UI thread** (`QThread`), and a `QThread` must outlive its
own `run()` — hold it in a set, release it on `finished`, never from a handler
firing inside `run()`. Freeing one early aborts the process.

**Every HuggingFace download goes through `hf_mode.online()`.** Offline mode is a
process-global flag and cache probes run on their own thread, so an unguarded
download gets switched off mid-flight ("OfflineModeIsEnabled").

**Free the GPU.** Anything that loads a model must release it on every exit path
(`ModelTrainer.release()` in a `finally`), including stop, pause and crash.

**Never score padding.** Examples are padded to the full context window, so most
positions in a batch are `[PAD]`; the generated `_collate` masks them to `-100`
(`ignore_index`) via the tokenizer's `attention_mask`. Remove that and the model
learns to emit filler — loss looks great, generation returns nothing (v0.7.1).
On an instruction dataset `_collate` also masks the prompt up to `### Response:`,
but always leaves **at least one scored position per row**: an all-`-100` row
makes the `reduction='mean'` loss NaN and quietly kills every weight.

**Both sides must build the same instruction prefix.** `format_instruct` is the
ONE formatter — it writes the saved 'text' column and wraps the typed question at
inference, so what inference sends is byte-for-byte the start of what training
saw. It collapses whitespace itself, whatever cleaners are on, because a typed
prompt never passes through the preprocessing menu. Columns are matched by NAME,
never column order (alpaca-cleaned lists 'output' first). `padding_side` stays
`'right'`, which the prompt mask assumes.

**The context window is the memory lever, and it is per-branch.** The control
sits where a tokenizer already exists: scratch on the Tokenizer step, fine-tune
on Hyperparameters (which therefore patches `model_config` and regenerates
defs.py). Fine-tuning one of your OWN checkpoints offers no control at all — the
saved embedding table's size IS the window. "Fit to my data" is
`context_window.suggest_window`: `max_tokens` ceiled to a multiple of 128, never
`max_tokens - 1` — an instruction row's appended EOS isn't in the measured text.

**Resuming a quantized run restores adapters, not weights.** A 4-bit/8-bit resume
rebuilds the model quantized (it still has to fit the card), so uncompressed
weights won't go into its packed layers; checkpoints carry `adapter_state_dict`
and resume loads that. A pre-v0.19.1 checkpoint has no adapters — refuse it
plainly rather than silently discarding the fine-tune.

**A LoRA checkpoint must look like any other checkpoint.**
`ModelTrainer._plain_state_dict()` folds the adapters into the base weights on
save and unfolds them right after, so Inference, Export and `text_generator`
never learn LoRA exists. `tests/test_lora.py` asserts a plain model loads a LoRA
checkpoint with `strict=True` — never weaken that to `strict=False`, a key
mismatch yields a *random* model that emits gibberish.
[Details](docs/architecture.md#fine-tuning-lora--qlora).

**`defs.py` is one head + one of three model blocks + one shared tail.** The
block is chosen by `model_config['base_source']` (`scratch`/`checkpoint`/`hf`).
Put anything common in the TAIL, never in a block: the padding-mask fix and the
`BUILD_DATA` guard have to be right in all three, and copies drift. Its two
options are **seeded, never environment variables**: `exec_defs` sets
`BUILD_DATA`/`QUANTIZE` on the module *before* `exec_module` runs it, and the
head reads them with `globals().get(NAME, True)`, so running defs.py by hand
still gets the defaults. There is no `BYLM_BUILD_DATA`/`BYLM_QUANTIZE` any more —
don't go back to process-global env vars, two loads would share them.

**Inference must not build training data.** `defs.py` defines the model *and* the
dataloaders; anything that execs it just to get weights passes `build_data=False`
(which also forces `QUANTIZE` off — a non-training caller is about to load
uncompressed weights). Never define a second `GPTDecoder` elsewhere to dodge it.

**Graphs plot loss and perplexity, never "accuracy"** — meaningless for an LM.

**The user is not a software engineer.** Explain concepts in plain language, in
the UI and in conversation. Info buttons say what a setting *does*, not its name.

## Code conventions
- `pathlib.Path` for paths, f-strings, type hints, PEP 8.
- Validate input at the boundary; error messages say what to *do* ("lower the
  batch size from 32 to 16"), not what threw. A preview or estimate must never
  crash a step — catch it and surface it as text.
- Non-trivial logic leaves one runnable test behind in `tests/`.
- General cross-project discipline lives in the vault note `[[coding-guidelines]]`.

## Context navigation (Graphify)
`graphify-out/wiki/index.md` (or `graph.json`) for structure, then the vault for
decisions, then raw source — always raw source when editing. Rebuild with
`graphify . --update`. **Never hand-edit `graphify-out/`.**

---

**Last updated:** August 9, 2026
