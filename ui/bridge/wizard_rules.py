"""wizard_rules — one rule per wizard step, asked two ways.

Each `validate(draft, state)` returns **the reason the user can't advance**, or
None if they can:

    canAdvance  ==  validate(...) is None
    next()      ==  msg = validate(...); show it and stop, or run the apply

That replaces the old pair — a bool if-chain in `NewProjectVM._is_valid` and a
second, differently-worded copy inside each `_next_<id>` handler — which had
already drifted (the Hub branch of the Dataset step never re-checked the column
choice the bool arm checked). The message text here is the handler's, verbatim:
it is what the user reads.

No Qt: `draft` is a plain ProjectDraft and `state` is a plain dict, so every
rule is testable without a QGuiApplication (tests/test_wizard_rules.py).

`state` is the project's workflow-state dict plus three things a rule needs but
the draft can't know on its own:
  vocab_size        the tokenizer's vocabulary size (None if untrained)
  own_models        paths of this user's own finished projects
  model_catalog     {repo_id: row} for every Hub search result seen so far
  pretrained_models the pinned base-model catalog's keys
Build one with `blank_state(**overrides)`; the VM builds a lazy one so an
expensive lookup only happens for the step that asks for it.
"""

import re

import backend.architecture_builder as architecture_builder
import backend.hyperparameter_manager as hyperparameter_manager
import backend.tokenizer_manager as tokenizer_manager
from backend import dataset_choice
from backend.project_manager import validate_project_name


def blank_state(**overrides) -> dict:
    state = {"dataset_downloaded": False, "dataset_preprocessed": False,
             "tokenizer_trained": False, "architecture_defined": False,
             "hyperparameters_set": False, "has_checkpoint": False,
             "vocab_size": None, "own_models": (), "model_catalog": {},
             "pretrained_models": ()}
    state.update(overrides)
    return state


class lazy_state(dict):
    """A state dict whose expensive entries are only computed if asked for.

    `canAdvance` is re-evaluated on every keystroke, and only the Model step
    ever needs the list of the user's own trained projects (a glob over every
    project folder). Rules read those keys with `state[...]`, not `.get()`.
    """

    def __init__(self, base, **providers):
        super().__init__(base)
        self._providers = providers

    def __missing__(self, key):
        if key not in self._providers:
            raise KeyError(key)
        value = self[key] = self._providers[key]()
        return value


def regex_error(pattern) -> str:
    """'' = valid (used both for "no error" and "field empty")."""
    if not pattern:
        return ""
    try:
        re.compile(pattern)
        return ""
    except re.error as e:
        return f"That pattern isn't valid: {e}"


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------
def validate_name(draft, state):
    if draft.project_path:            # revisiting an already-created project
        return None
    ok, msg = validate_project_name(draft.name_input.strip())
    return None if ok else msg


def validate_branch(draft, state):
    if draft.mode_input in ("scratch", "finetune"):
        return None
    return "Choose whether to fine-tune or build from scratch."


def validate_configure(draft, state):
    # The placeholder dot shown before a branch is picked. Never navigable.
    return "Choose whether to fine-tune or build from scratch."


def validate_dataset(draft, state):
    if draft.dataset_source == "local":
        if not draft.dataset_input:
            return "Pick a file or a folder."
        reason = draft.dataset_block_reason()
        if reason == dataset_choice.NOT_READY:
            return "Still reading the files — wait for it to finish."
        return reason or None
    if not (draft.dataset_input or draft.config().get("dataset_name")):
        return "Select a dataset."
    # Same column rule as the local branch — the Hub picker offers the choice
    # too (spec §4.2), and the old Hub Next handler never re-checked it.
    choice = draft.dataset_columns
    if choice and choice.get("mode") == "plain" and not choice.get("columns"):
        return "Pick at least one column to train on."
    return None


def validate_preprocess(draft, state):
    if not state.get("dataset_downloaded"):
        return "Download a dataset first."
    if "remove_matches" in draft.preprocess_methods:
        err = regex_error(draft.preprocess_regex)
        if err:
            return err
    return None


def validate_tokenizer(draft, state):
    if not state.get("dataset_preprocessed"):
        return "Clean your dataset first."
    if draft.tokenizer_mode == "pretrained":
        if draft.base_tokenizer not in tokenizer_manager.get_available_pretrained():
            return "Pick a pre-trained tokenizer."
        return None
    if not draft.tokenizer_type:
        return "Pick a tokenizer type."
    return None


def validate_architecture(draft, state):
    vocab = state["vocab_size"]
    if not (state.get("tokenizer_trained") and vocab):
        return "Train a tokenizer first — vocab size comes from it."
    valid, errors = architecture_builder.validate_config(
        draft.architecture_config(vocab))
    if not valid:
        return "; ".join(errors)
    return None


def validate_model(draft, state):
    if draft.base_source == "checkpoint":
        if draft.base_checkpoint not in state["own_models"]:
            return "Select one of your own trained projects."
        return None
    if draft.base_model in state["pretrained_models"]:
        return None
    # A Hub search result is valid only once it's a row we've actually seen (so
    # it isn't stale text left in the box) AND assess_model (baked into
    # search_models' `supported`) says it's usable.
    row = state["model_catalog"].get(draft.base_model)
    if not row or not row.get("supported"):
        return "Select a base model."
    return None


def effective_hyperparams(draft) -> dict:
    """What the Hyperparameters step validates and saves — the user's edits, or
    the defaults if they never touched the form."""
    return dict(draft.hyperparams) or \
        hyperparameter_manager.get_default_hyperparameters("small", 100000)


def validate_hyperparameters(draft, state):
    ok, warnings = hyperparameter_manager.validate_hyperparameters(
        effective_hyperparams(draft), draft.config().get("model_config", {}))
    if not ok:
        return "; ".join(warnings) or "Invalid hyperparameters."
    return None
