"""The wizard's gating rules, tested as plain data.

No QGuiApplication, no offscreen platform, no project folder: a rule takes a
ProjectDraft and a state dict and returns the sentence the user reads, so the
whole of "may I press Next, and if not why not" is exercised without Qt.

If a rule ever needs a VM to test, the seam is in the wrong place.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.bridge import wizard_rules as rules      # noqa: E402
from ui.bridge import wizard_steps               # noqa: E402
from ui.bridge.project_draft import ProjectDraft  # noqa: E402


def _draft(**fields):
    return ProjectDraft(**fields)


# ---------------------------------------------------------------------------
# Name
# ---------------------------------------------------------------------------
def test_empty_project_name_is_refused_with_the_reason():
    assert rules.validate_name(_draft(name_input="  "),
                               rules.blank_state()) == "Invalid project name"


def test_a_legal_name_advances():
    assert rules.validate_name(_draft(name_input="my-model_1"),
                               rules.blank_state()) is None


def test_an_already_created_project_never_re_checks_its_name():
    """Revisiting the Name step of a project that exists must not block on the
    "already been created" rule its own folder now triggers."""
    assert rules.validate_name(_draft(project_path="/p", name_input=""),
                               rules.blank_state()) is None


# ---------------------------------------------------------------------------
# Branch
# ---------------------------------------------------------------------------
def test_no_branch_picked():
    assert rules.validate_branch(_draft(), rules.blank_state()) == \
        "Choose whether to fine-tune or build from scratch."
    assert rules.validate_branch(_draft(mode_input="scratch"),
                                 rules.blank_state()) is None


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def test_no_dataset_picked():
    assert rules.validate_dataset(_draft(), rules.blank_state()) == \
        "Select a dataset."


def test_no_local_file_picked():
    assert rules.validate_dataset(_draft(dataset_source="local"),
                                  rules.blank_state()) == "Pick a file or a folder."


def test_a_hub_pick_with_zero_columns_ticked_is_refused():
    """The drift this refactor closed: the bool arm checked the column choice,
    the Hub Next handler didn't, so Next ran on a choice that selects nothing."""
    draft = _draft(dataset_input="wikitext-2",
                   dataset_columns={"mode": "plain", "columns": []})
    assert rules.validate_dataset(draft, rules.blank_state()) == \
        "Pick at least one column to train on."
    draft.dataset_columns = {"mode": "plain", "columns": ["text"]}
    assert rules.validate_dataset(draft, rules.blank_state()) is None


def test_a_local_pick_whose_parse_has_not_landed_says_so():
    draft = _draft(dataset_source="local", dataset_input="C:/notes")
    assert rules.validate_dataset(draft, rules.blank_state()) == \
        "Still reading the files — wait for it to finish."


# ---------------------------------------------------------------------------
# Preprocess
# ---------------------------------------------------------------------------
def test_preprocess_needs_a_downloaded_dataset():
    assert rules.validate_preprocess(_draft(), rules.blank_state()) == \
        "Download a dataset first."


def test_an_invalid_remove_matches_pattern_blocks_with_the_regex_error():
    draft = _draft(preprocess_methods=["remove_matches"], preprocess_regex="[unclosed")
    msg = rules.validate_preprocess(draft,
                                    rules.blank_state(dataset_downloaded=True))
    assert msg.startswith("That pattern isn't valid: ")


def test_a_valid_pattern_advances():
    draft = _draft(preprocess_methods=["remove_matches"], preprocess_regex=r"\d+")
    assert rules.validate_preprocess(
        draft, rules.blank_state(dataset_downloaded=True)) is None


def test_a_broken_pattern_nobody_asked_to_use_does_not_block():
    """remove_matches unticked: the box's contents are inert."""
    draft = _draft(preprocess_methods=["lowercase"], preprocess_regex="[unclosed")
    assert rules.validate_preprocess(
        draft, rules.blank_state(dataset_downloaded=True)) is None


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
def test_an_unknown_pretrained_tokenizer_is_refused():
    draft = _draft(tokenizer_mode="pretrained", base_tokenizer="not-a-tokenizer")
    assert rules.validate_tokenizer(
        draft, rules.blank_state(dataset_preprocessed=True)) == \
        "Pick a pre-trained tokenizer."


def test_a_known_pretrained_tokenizer_advances():
    import backend.tokenizer_manager as tokenizer_manager
    name = next(iter(tokenizer_manager.get_available_pretrained()))
    draft = _draft(tokenizer_mode="pretrained", base_tokenizer=name)
    assert rules.validate_tokenizer(
        draft, rules.blank_state(dataset_preprocessed=True)) is None


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------
def test_architecture_without_a_tokenizer_says_where_vocab_comes_from():
    assert rules.validate_architecture(_draft(), rules.blank_state()) == \
        "Train a tokenizer first — vocab size comes from it."


def test_architecture_dimensions_are_checked_before_next_not_after():
    state = rules.blank_state(tokenizer_trained=True, vocab_size=8000)
    assert rules.validate_architecture(
        _draft(arch_layers=6, arch_dmodel=512, arch_heads=8,
               arch_context=512), state) is None
    # d_model must divide by the head count.
    assert rules.validate_architecture(
        _draft(arch_layers=6, arch_dmodel=513, arch_heads=8,
               arch_context=512), state)


# ---------------------------------------------------------------------------
# Base model
# ---------------------------------------------------------------------------
def test_an_unsupported_hub_model_is_refused():
    state = rules.blank_state(model_catalog={
        "org/ok": {"supported": True},
        "org/nope": {"supported": False},
    })
    assert rules.validate_model(_draft(base_model="org/nope"), state) == \
        "Select a base model."
    # Text nobody ever searched for is refused too — not just unsupported rows.
    assert rules.validate_model(_draft(base_model="someone/typo"), state) == \
        "Select a base model."
    assert rules.validate_model(_draft(base_model="org/ok"), state) is None


def test_a_pinned_model_needs_no_search():
    state = rules.blank_state(pretrained_models=("gpt2-small",))
    assert rules.validate_model(_draft(base_model="gpt2-small"), state) is None


def test_continuing_your_own_model_needs_one_of_your_projects():
    state = rules.blank_state(own_models={"/projects/mine"})
    assert rules.validate_model(_draft(base_source="checkpoint"), state) == \
        "Select one of your own trained projects."
    assert rules.validate_model(
        _draft(base_source="checkpoint", base_checkpoint="/projects/mine"),
        state) is None


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
def test_invalid_hyperparameters_report_what_is_wrong():
    draft = _draft(hyperparams={"batch_size": 0, "num_epochs": 3})
    assert rules.validate_hyperparameters(draft, rules.blank_state()) == \
        "Batch size must be >= 1"


def test_untouched_hyperparameters_fall_back_to_valid_defaults():
    assert rules.validate_hyperparameters(_draft(), rules.blank_state()) is None


# ---------------------------------------------------------------------------
# The table wires a rule to every step
# ---------------------------------------------------------------------------
def test_every_step_in_every_mode_carries_a_rule():
    for mode in ("", "scratch", "finetune"):
        for sid in wizard_steps.step_ids(mode):
            assert callable(wizard_steps.by_id(sid).validate), sid


def test_binding_rejects_a_step_with_no_handler():
    try:
        wizard_steps.bind_handlers({"name": (None, None)})
    except RuntimeError as e:
        assert "no Next handler" in str(e)
    else:
        raise AssertionError("a missing handler must not bind silently")


# ---------------------------------------------------------------------------
# The draft round-trips through config.json
# ---------------------------------------------------------------------------
def test_draft_load_and_to_config_are_inverses():
    """Adding a wizard input is one dataclass field, not "a property, a writer
    and a line in resumeProject" — which is only true while these two agree."""
    draft = ProjectDraft(
        project_path="/p", project_name="p", mode="finetune", mode_input="finetune",
        dataset_source="local", dataset_input="/data/notes",
        dataset_columns={"mode": "plain", "columns": ["a"]},
        preprocess_methods=["lowercase"], preprocess_regex=r"\d+",
        preprocess_chosen=True, tokenizer_mode="pretrained", base_tokenizer="gpt2",
        vocab_size=50257, arch_layers=4, arch_dmodel=256, arch_heads=4,
        arch_context=128, hp_context=128, base_source="hf",
        base_model="org/hub-model", hyperparams={"batch_size": 8})
    back = ProjectDraft.from_config(draft.to_config(), "/p")
    assert back == draft


def test_a_deliberate_clean_nothing_survives_the_round_trip():
    """[] and "never asked" are both an empty list — only preprocess_chosen
    tells them apart, and it has to come back."""
    draft = ProjectDraft(project_path="/p", preprocess_chosen=True)
    assert ProjectDraft.from_config(draft.to_config(), "/p").preprocess_chosen
    assert not ProjectDraft.from_config(
        ProjectDraft(project_path="/p").to_config(), "/p").preprocess_chosen
