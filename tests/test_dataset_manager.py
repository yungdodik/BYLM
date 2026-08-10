"""DatasetManager: saved-folder naming and cleanup.

Covers the bug where a real HF id ('/' or ':') broke the saved folder name
(NESTED folder / illegal Windows path char), and where switching datasets
left stale folders behind for iterdir() to pick arbitrarily. No network:
resolve() and the preprocessor are monkeypatched to hand back an in-memory
Dataset instead of touching the Hub.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import datasets as hf_datasets  # noqa: E402
import backend.dataset_manager as dc_mod  # noqa: E402


def _fake_dataset_manager(monkeypatch, text):
    dm = dc_mod.DatasetManager()
    fake = hf_datasets.Dataset.from_dict({"text": [text]})
    monkeypatch.setattr(
        dm, "resolve",
        lambda dataset_name, source_path=None, choice=None: fake)
    monkeypatch.setattr(
        dc_mod.dataset_preprocessor, "preprocess_dataset",
        lambda dataset, methods, project_path, progress_callback=None, regex='': dataset,
    )
    return dm


def test_preprocess_and_save_survives_slash_colon_names_and_dedupes(
    tmp_path, monkeypatch,
):
    project_path = str(tmp_path / "proj")

    # A real HF id with a slash -> used to create a NESTED folder that
    # defs_tail.py's iterdir() would descend into and fail to load.
    dm = _fake_dataset_manager(monkeypatch, "hello world")
    ok, msg = dm.preprocess_and_save("openai/openai_humaneval", [], project_path)
    assert ok, msg

    # A dataset:config name with a colon -> illegal on Windows, used to raise
    # NotADirectoryError [WinError 267] from save_to_disk.
    dm2 = _fake_dataset_manager(monkeypatch, "goodbye world")
    ok, msg = dm2.preprocess_and_save(
        "wikitext:wikitext-2-raw-v1", [], project_path)
    assert ok, msg

    datasets_dir = Path(project_path) / "datasets"
    entries = list(datasets_dir.iterdir())

    # Exactly one folder survives: switching datasets must not leave two,
    # or iterdir() at train time picks whichever is left arbitrarily.
    assert len(entries) == 1

    # Mirrors what backend/templates/defs_tail.py:107 does at train time —
    # if this can't open, training would have died with the same error.
    loaded = hf_datasets.load_from_disk(str(entries[0]))
    assert loaded[0]["text"] == "goodbye world"


def test_instruct_format_flag_true_for_instruction_dataset(tmp_path, monkeypatch):
    project_path = str(tmp_path / "proj")

    dm = dc_mod.DatasetManager()
    fake = hf_datasets.Dataset.from_dict({
        "instruction": ["What is a language model?"],
        "output": ["A program that predicts text."],
    })
    # resolve() normally runs ensure_text_column as part of loading; here it's
    # done up front so the fake dataset arrives already carrying the built
    # 'text' column, same as a real dolly/alpaca-cleaned load would.
    from backend.dataset_preprocessor import ensure_text_column
    monkeypatch.setattr(
        dm, "resolve",
        lambda dataset_name, source_path=None, choice=None: ensure_text_column(fake))
    monkeypatch.setattr(
        dc_mod.dataset_preprocessor, "preprocess_dataset",
        lambda dataset, methods, project_path, progress_callback=None, regex='': dataset,
    )

    ok, msg = dm.preprocess_and_save("dolly", [], project_path)
    assert ok, msg

    from backend.project import Project
    cfg = Project(project_path).read_config()
    assert cfg.get("instruct_format") is True


def test_instruct_format_flag_false_for_plain_dataset(tmp_path, monkeypatch):
    project_path = str(tmp_path / "proj")

    dm = _fake_dataset_manager(monkeypatch, "just a plain sentence, no marker.")
    ok, msg = dm.preprocess_and_save("wikitext-2", [], project_path)
    assert ok, msg

    from backend.project import Project
    cfg = Project(project_path).read_config()
    assert not cfg.get("instruct_format")


def test_preprocess_and_save_writes_methods_and_regex(tmp_path, monkeypatch):
    project_path = str(tmp_path / "proj")
    dm = _fake_dataset_manager(monkeypatch, "hello there, general text.")

    ok, msg = dm.preprocess_and_save(
        "wikitext-2", ["strip_html", "tidy_whitespace"], project_path,
        regex=r"^\d+$")
    assert ok, msg

    from backend.project import Project
    cfg = Project(project_path).read_config()
    assert cfg["preprocess_methods"] == ["strip_html", "tidy_whitespace"]
    assert cfg["preprocess_regex"] == r"^\d+$"


def test_preprocess_stamp_matches_the_state_it_is_compared_against(tmp_path, monkeypatch):
    """Round-trip: the stamp preprocess_and_save writes must satisfy
    workflow_state() on the very next read (the methods it fingerprints are in
    the same write, not yet on disk), and must stop satisfying it the moment
    the dataset changes underneath."""
    project_path = str(tmp_path / "proj")
    dm = _fake_dataset_manager(monkeypatch, "hello there, general text.")

    ok, msg = dm.preprocess_and_save("wikitext-2", ["tidy_whitespace"], project_path)
    assert ok, msg

    from backend.project import Project
    project = Project(project_path)
    assert project.workflow_state()["dataset_preprocessed"] is True

    project.update_config({"dataset_name": "tiny_shakespeare"})
    assert project.workflow_state()["dataset_preprocessed"] is False


# ---------------------------------------------------------------------------
# source_path: the local branch must provably never reach _resolve_id /
# split_dataset_id / load_dataset (spec §3.2's short-circuit).
# ---------------------------------------------------------------------------
def _blow_up(*a, **k):
    raise AssertionError("Hub code path reached with a local source_path")


def test_resolve_with_a_local_file_never_touches_the_hub_path(tmp_path, monkeypatch):
    import backend.dataset_search as search_mod

    monkeypatch.setattr(search_mod, "split_dataset_id", _blow_up)
    monkeypatch.setattr(dc_mod, "load_dataset", _blow_up)

    f = tmp_path / "notes.txt"
    f.write_text("Paragraph one.\n\nParagraph two, some more writing here.")

    dm = dc_mod.DatasetManager()
    ds = dm.resolve("irrelevant-catalog-key", source_path=str(f))
    assert list(ds.column_names) == ["text"]
    assert len(ds) >= 1


def test_resolve_with_a_local_folder_never_touches_the_hub_path(tmp_path, monkeypatch):
    import backend.dataset_search as search_mod

    monkeypatch.setattr(search_mod, "split_dataset_id", _blow_up)
    monkeypatch.setattr(dc_mod, "load_dataset", _blow_up)

    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.txt").write_text("First file's writing, long enough to count.")
    (folder / "b.txt").write_text("Second file's writing, also long enough.")

    dm = dc_mod.DatasetManager()
    ds = dm.resolve("irrelevant-catalog-key", source_path=str(folder))
    assert list(ds.column_names) == ["text"]
    assert len(ds) == 2


def test_download_dataset_with_source_path_never_touches_the_hub_path(tmp_path, monkeypatch):
    import backend.dataset_search as search_mod

    monkeypatch.setattr(search_mod, "split_dataset_id", _blow_up)
    monkeypatch.setattr(dc_mod, "load_dataset", _blow_up)

    f = tmp_path / "notes.txt"
    f.write_text("Some writing that becomes the training text.")

    dm = dc_mod.DatasetManager()
    ds = dm.download_dataset("irrelevant-catalog-key", source_path=str(f))
    assert list(ds.column_names) == ["text"]


def test_local_instruction_file_gets_the_instruct_template(tmp_path):
    """The structured readers always synthesize a 'text' column, and a column
    named 'text' outranks everything in guess_columns — so without
    local_choice, an instruction-shaped local file trains as a raw joined
    blob: no template, instruct_format false, prompt never masked out of the
    loss, and Inference wrapping questions in a shape the model never saw."""
    f = tmp_path / "mine.jsonl"
    f.write_text("\n".join(
        '{"instruction": "Explain step %d.", "output": "Step %d is easy."}' % (i, i)
        for i in range(1, 6)), encoding="utf-8")

    dm = dc_mod.DatasetManager()
    ds = dm.resolve("ignored", source_path=str(f))

    assert ds[0]["text"].startswith("### Instruction:")
    assert "### Response:" in ds[0]["text"]

    # Same file, second pick: Dataset.from_generator serves it from cache, so
    # the row generator never runs and LocalLoadResult.columns comes back
    # None. The training text must not change because of that.
    again = dm.resolve("ignored", source_path=str(f))
    assert again[0]["text"] == ds[0]["text"]


def test_local_plain_file_keeps_the_readers_rows(tmp_path):
    """Only an instruct guess overrides the reader — a plain guess would
    re-join the same columns and undo the row-budget split for nothing."""
    f = tmp_path / "table.csv"
    f.write_text("title,body\nA title here,Some writing long enough to count.\n",
                 encoding="utf-8")

    ds = dc_mod.DatasetManager().resolve("ignored", source_path=str(f))

    assert "### Response:" not in ds[0]["text"]
    assert "Some writing long enough to count." in ds[0]["text"]


# ---------------------------------------------------------------------------
# _preview_samples: the final training text, not raw columns.
# ---------------------------------------------------------------------------
def test_preview_samples_shows_final_text_not_raw_columns():
    dm = dc_mod.DatasetManager()
    # A dataset that has already been through ensure_text_column, as every
    # real caller hands it in — only 'text' survives.
    ds = hf_datasets.Dataset.from_dict({"text": ["row one", "row two", ""]})
    samples = dm._preview_samples(ds, num_samples=2)
    assert samples == [{"text": "row one"}, {"text": "row two"}]


# ---------------------------------------------------------------------------
# Folder preview: one row per file, round-robin, label = relative path.
# ---------------------------------------------------------------------------
def test_folder_preview_round_robins_with_relative_path_labels(tmp_path):
    folder = tmp_path / "vault"
    folder.mkdir()
    (folder / "a.txt").write_text("Alpha file writing, long enough to be a row.")
    sub = folder / "sub"
    sub.mkdir()
    (sub / "b.txt").write_text("Bravo file writing, long enough to be a row too.")
    (folder / "z.txt").write_text("Zulu file writing, long enough to be a row also.")

    dm = dc_mod.DatasetManager()
    samples = dm.preview_dataset(source_path=str(folder), num_samples=3)

    labels = [s["label"] for s in samples]
    # Sorted case-insensitively by relative path (local_dataset.list_files):
    # a.txt, sub/b.txt, z.txt — one row from each, not all three from a.txt.
    assert labels == ["a.txt", str(Path("sub") / "b.txt"), "z.txt"]
    assert len(set(labels)) == 3
