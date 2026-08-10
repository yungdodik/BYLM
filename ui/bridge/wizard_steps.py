"""wizard_steps — the single table of wizard-step facts, shared by NewProjectVM,
ProjectsModel and NewProject.qml.

One row per step carries everything that step knows: id, title, QML file, the
disk-completion check, the rule that says whether Next may be pressed
(`validate`, from wizard_rules), the Next handler (`apply`) and the preview
builder (`preview`). Adding a step is one row; a missing piece is a loud error
at import, not a silently-skipped step — which is what the string-formatted
`getattr(self, f"_next_{sid}")` lookups used to give.

`apply`/`preview` are NewProjectVM methods (they touch signals and worker
threads), so this module can't import them — that would be circular. They are
bound into the table by `bind_handlers()`, called at the bottom of
new_project_vm.py, which raises if any step is missing one.

Plain data module: no Qt import (imported by non-Qt tests).

Two steps — "name" and "branch" — are complete based on VM state (a created
project path / a committed build mode) rather than anything on disk, so their
`done` here is a stub (`lambda state: True`, never consulted) and NewProjectVM
keeps an explicit check for those two ids. Every other step's completion is a
pure function of the on-disk workflow-state dict (`ProjectController.
get_workflow_state`), so it lives here once instead of in two separate
if-chains.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

from ui.bridge import wizard_rules


@dataclass
class Step:
    id: str
    title: str
    qml: str                        # relative to ui/pages/, e.g. "wizard/DatasetStep.qml"
    done: Callable[[dict], bool]    # workflow-state dict -> is this step complete
    validate: Callable              # (draft, state) -> blocking message or None
    apply: Optional[Callable] = field(default=None, compare=False)   # (vm) -> None
    preview: Optional[Callable] = field(default=None, compare=False)  # (vm) -> None


# ---- steps ------------------------------------------------------------------
# "name" / "branch": completion depends on VM state, not the state dict; the
# VM keeps its own explicit check, this entry only supplies title/qml/order.
_NAME = Step("name", "Name", "wizard/NameStep.qml", lambda state: True,
             wizard_rules.validate_name)
_BRANCH = Step("branch", "Build type", "wizard/BranchStep.qml", lambda state: True,
               wizard_rules.validate_branch)
# Placeholder third dot shown before a branch is picked. Never navigable (see
# NewProjectVM's comment on _next_branch), so it has no QML file, no apply, and
# is never done.
_CONFIGURE = Step("configure", "Configure", "", lambda state: False,
                  wizard_rules.validate_configure)
_DATASET = Step("dataset", "Dataset", "wizard/DatasetStep.qml",
                lambda state: bool(state.get("dataset_downloaded")),
                wizard_rules.validate_dataset)
_PREPROCESS = Step("preprocess", "Preprocess", "wizard/PreprocessStep.qml",
                   lambda state: bool(state.get("dataset_preprocessed")),
                   wizard_rules.validate_preprocess)
_TOKENIZER = Step("tokenizer", "Tokenizer", "wizard/TokenizerStep.qml",
                  lambda state: bool(state.get("tokenizer_trained")),
                  wizard_rules.validate_tokenizer)
_ARCHITECTURE = Step("architecture", "Architecture", "wizard/ArchitectureStep.qml",
                     lambda state: bool(state.get("architecture_defined")),
                     wizard_rules.validate_architecture)
_MODEL = Step("model", "Base model", "wizard/ModelStep.qml",
              lambda state: bool(state.get("architecture_defined")),
              wizard_rules.validate_model)
_HYPERPARAMETERS = Step("hyperparameters", "Hyperparameters",
                        "wizard/HyperparametersStep.qml",
                        lambda state: bool(state.get("hyperparameters_set")),
                        wizard_rules.validate_hyperparameters)

SCRATCH_STEPS = (_NAME, _BRANCH, _DATASET, _PREPROCESS,
                 _TOKENIZER, _ARCHITECTURE, _HYPERPARAMETERS)
FINETUNE_STEPS = (_NAME, _BRANCH, _DATASET, _PREPROCESS,
                  _MODEL, _HYPERPARAMETERS)
# Shown before a branch (scratch/finetune) has been committed.
INITIAL_STEPS = (_NAME, _BRANCH, _CONFIGURE)

_BY_ID = {s.id: s for s in (*INITIAL_STEPS, *SCRATCH_STEPS, *FINETUNE_STEPS)}


def by_id(step_id: str):
    """The Step row, or None for an id that isn't in any mode's list."""
    return _BY_ID.get(step_id)


def bind_handlers(handlers: dict):
    """Attach the VM's Next handlers / preview builders to the table.

    `handlers` is {step_id: (apply, preview)} — `preview` may be None for a step
    with no preview pane, `apply` only for "configure" (never navigable). Every
    id in the table must appear, so a step added without its handler fails at
    import instead of silently doing nothing when Next is pressed.
    """
    missing = set(_BY_ID) - set(handlers)
    if missing:
        raise RuntimeError(
            f"wizard steps with no Next handler: {sorted(missing)}")
    for step_id, (apply_fn, preview_fn) in handlers.items():
        step = _BY_ID[step_id]
        step.apply = apply_fn
        step.preview = preview_fn


def steps_for(mode: str) -> tuple:
    """The step tuple for a committed build mode; anything else (including
    '' before a branch is picked) gets the placeholder INITIAL_STEPS."""
    if mode == "scratch":
        return SCRATCH_STEPS
    if mode == "finetune":
        return FINETUNE_STEPS
    return INITIAL_STEPS


def step_ids(mode: str) -> list:
    return [s.id for s in steps_for(mode)]


def title_for(mode: str, step_id: str) -> str:
    """Titles are the same step-to-step regardless of mode (mode only decides
    which steps are shown), so this looks up the global table directly."""
    step = _BY_ID.get(step_id)
    return step.title if step else ""


def qml_for(step_id: str) -> str:
    step = _BY_ID.get(step_id)
    return step.qml if step else ""


def is_done(step_id: str, state: dict) -> bool:
    """Whether `step_id` is complete per the on-disk workflow-state dict.

    NOT valid for "name"/"branch" — those depend on VM state, not `state`;
    callers must special-case them before reaching here.
    """
    step = _BY_ID.get(step_id)
    return bool(step and step.done(state))
