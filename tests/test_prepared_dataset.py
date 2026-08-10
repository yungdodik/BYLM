"""backend/prepared_dataset.py — the one front door onto a project's rows.

The point of these: "is this project's dataset ready, and where is it" is
answerable with no download, no GPU and no Qt app. Everything here runs on a
tmp_path project and an in-memory Dataset.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import datasets as hfd  # noqa: E402

from backend import prepared_dataset as pd  # noqa: E402
from backend.project import Project, preprocess_fingerprint  # noqa: E402


def _project(tmp_path, **cfg):
    p = Project(tmp_path / "proj")
    p.write_config({"project_name": "proj", **cfg})
    return p


def _rows(*texts):
    return hfd.Dataset.from_dict({"text": list(texts)})


# ---------------------------------------------------------------------------
# Where the rows are
# ---------------------------------------------------------------------------
class TestDirectory:
    def test_is_the_one_fixed_name_under_the_project(self, tmp_path):
        project = _project(tmp_path)
        assert pd.directory(project) == project.datasets_dir / "preprocessed_data"

    def test_accepts_a_path_or_a_string_too(self, tmp_path):
        project = _project(tmp_path)
        assert pd.directory(str(project.path)) == pd.directory(project.path) \
            == pd.directory(project)

    def test_falls_back_to_a_folder_named_before_the_name_was_fixed(self, tmp_path):
        """Projects preprocessed by an older BYLM (and tools/compat_scan.py)
        have a folder called something else. Exactly one place knows that."""
        project = _project(tmp_path)
        legacy = project.datasets_dir / "wikitext-2_preprocessed"
        legacy.mkdir(parents=True)
        assert pd.directory(project) == legacy

    def test_the_fixed_name_wins_over_a_stale_legacy_folder(self, tmp_path):
        """The reason nothing has to delete the whole datasets/ folder any
        more: a leftover can no longer be picked by accident."""
        project = _project(tmp_path)
        (project.datasets_dir / "wikitext-2_preprocessed").mkdir(parents=True)
        pd.save(_rows("the current rows"), project)
        assert pd.directory(project) == project.prepared_dataset_dir
        assert pd.load(project)["text"] == ["the current rows"]


# ---------------------------------------------------------------------------
# Is it still valid
# ---------------------------------------------------------------------------
class TestIsReady:
    def test_no_rows_means_not_ready(self, tmp_path):
        assert pd.is_ready(_project(tmp_path)) is False

    def test_rows_with_a_matching_stamp_are_ready(self, tmp_path):
        cfg = {"dataset_name": "wikitext-2", "preprocess_methods": ["lowercase"]}
        project = _project(tmp_path, **cfg)
        pd.save(_rows("hello"), project)
        project.update_config(
            {"preprocessed_from": preprocess_fingerprint(project.read_config())})
        assert pd.is_ready(project) is True

    def test_changing_the_dataset_underneath_stops_it_being_ready(self, tmp_path):
        project = _project(tmp_path, dataset_name="wikitext-2")
        pd.save(_rows("hello"), project)
        project.update_config(
            {"preprocessed_from": preprocess_fingerprint(project.read_config())})
        project.update_config({"dataset_name": "tiny_shakespeare"})
        assert pd.is_ready(project) is False

    def test_an_unstamped_project_is_trusted(self, tmp_path):
        """Preprocessed before v0.22.7 — no stamp, don't force a re-run."""
        project = _project(tmp_path, dataset_name="wikitext-2")
        pd.save(_rows("hello"), project)
        assert pd.is_ready(project) is True

    def test_agrees_with_workflow_gating(self, tmp_path):
        """One rule, not two: the wizard's gate and this door must never
        disagree about whether a dataset is ready."""
        project = _project(tmp_path, dataset_name="wikitext-2")
        assert pd.is_ready(project) == project.workflow_state()["dataset_preprocessed"]
        pd.save(_rows("hello"), project)
        assert pd.is_ready(project) == project.workflow_state()["dataset_preprocessed"]


# ---------------------------------------------------------------------------
# Reading them back
# ---------------------------------------------------------------------------
class TestLoadAndTexts:
    def test_missing_dataset_says_so_in_plain_language(self, tmp_path):
        with pytest.raises(FileNotFoundError) as err:
            pd.load(_project(tmp_path))
        message = str(err.value)
        assert "prepared dataset" in message
        assert not any(c in message for c in "_()[]"), f"reads like code: {message}"

    def test_a_datasetdict_comes_back_as_its_training_split(self, tmp_path):
        project = _project(tmp_path)
        pd.save(hfd.DatasetDict({"train": _rows("a", "b"),
                                 "test": _rows("c")}), project)
        loaded = pd.load(project)
        assert loaded["text"] == ["a", "b"]

    def test_texts_skips_blank_rows(self, tmp_path):
        project = _project(tmp_path)
        pd.save(_rows("real writing", "   ", "", "more writing"), project)
        assert list(pd.texts(project)) == ["real writing", "more writing"]

    def test_save_replaces_rather_than_merges(self, tmp_path):
        project = _project(tmp_path)
        pd.save(_rows("old", "old two", "old three"), project)
        pd.save(_rows("new"), project)
        assert pd.load(project)["text"] == ["new"]
        assert len(list(project.datasets_dir.iterdir())) == 1


# ---------------------------------------------------------------------------
# What a source holds — the one routing point
# ---------------------------------------------------------------------------
class TestSource:
    def test_from_config_reads_a_hub_project(self, tmp_path):
        source = pd.Source.from_config({"dataset_name": "wikitext-2"})
        assert source.is_local is False
        assert source.name == "wikitext-2"

    def test_from_config_ignores_a_stale_path_on_a_hub_project(self):
        """The anti-drift rule: a Hub pick after a local one must not be read
        as local just because the old path is still lying in the config."""
        source = pd.Source.from_config({"dataset_source": "hub",
                                        "dataset_name": "alpaca",
                                        "dataset_path": r"C:\old\folder"})
        assert source.is_local is False
        assert source.path == ""

    def test_from_config_defaults_a_pre_local_config_to_hub(self):
        assert pd.Source.from_config({"dataset_name": "dolly"}).is_local is False

    def test_a_local_source_never_asks_the_hub(self, tmp_path, monkeypatch):
        import backend.dataset_search as search_mod
        import backend.dataset_manager as dm_mod

        def blow_up(*a, **k):
            raise AssertionError("Hub code path reached for a local source")

        monkeypatch.setattr(search_mod, "split_dataset_id", blow_up)
        monkeypatch.setattr(dm_mod, "load_dataset", blow_up)

        f = tmp_path / "notes.txt"
        f.write_text("Paragraph one, with enough writing in it to be a row.")
        ds = pd.rows(pd.Source("ignored-key", str(f), None, True))
        assert list(ds.column_names) == ["text"]

    def test_a_hub_source_goes_through_the_manager_it_was_given(self):
        seen = {}

        class FakeManager:
            def resolve(self, dataset_name, choice=None):
                seen["name"] = dataset_name
                return _rows("from the cache")

        ds = pd.rows(pd.Source("wikitext-2"), manager=FakeManager())
        assert seen["name"] == "wikitext-2"
        assert ds["text"] == ["from the cache"]


class TestPreview:
    def test_shows_the_final_text_not_raw_columns(self):
        out = pd.samples(_rows("row one", "row two", ""), num_samples=2)
        assert out == [{"text": "row one"}, {"text": "row two"}]

    def test_a_folder_gives_one_row_per_file_with_a_label(self, tmp_path):
        folder = tmp_path / "vault"
        (folder / "sub").mkdir(parents=True)
        (folder / "a.txt").write_text("Alpha writing, long enough to be a row.")
        (folder / "sub" / "b.txt").write_text("Bravo writing, long enough too.")
        out = pd.preview(pd.Source("vault", str(folder), None, True), num_samples=2)
        assert [s["label"] for s in out] == ["a.txt", str(Path("sub") / "b.txt")]

    def test_a_broken_source_comes_back_as_one_error_row_not_a_crash(self, tmp_path):
        out = pd.preview(pd.Source("x", str(tmp_path / "nope.txt"), None, True))
        assert len(out) == 1 and "error" in out[0]


# ---------------------------------------------------------------------------
# Building it
# ---------------------------------------------------------------------------
class TestPrepare:
    class FakeManager:
        """The Hub ingredient, without the Hub."""
        def __init__(self, *texts):
            self.texts = texts

        def resolve(self, dataset_name, choice=None):
            return _rows(*self.texts)

    def test_prepare_writes_rows_the_gate_then_accepts(self, tmp_path):
        project = _project(tmp_path, dataset_name="wikitext-2")
        ok, msg = pd.prepare(project, pd.Source("wikitext-2"), ["tidy_whitespace"],
                             manager=self.FakeManager("Hello   there."))
        assert ok, msg
        assert pd.is_ready(project) is True
        assert pd.load(project)["text"] == ["Hello there."]

    def test_the_stamp_records_what_built_the_rows(self, tmp_path):
        project = _project(tmp_path, dataset_name="wikitext-2")
        pd.prepare(project, pd.Source("wikitext-2"), ["lowercase"], regex=r"^\d+$",
                   manager=self.FakeManager("SHOUTING"))
        cfg = project.read_config()
        assert cfg["preprocess_methods"] == ["lowercase"]
        assert cfg["preprocess_regex"] == r"^\d+$"
        assert cfg["preprocessed_from"] == preprocess_fingerprint(cfg)

    def test_blank_rows_never_reach_the_saved_dataset(self, tmp_path):
        """drop_empty_rows is forced last — a blank row saved here is an
        all-padding row at training time, the NaN-loss case."""
        project = _project(tmp_path, dataset_name="wikitext-2")
        pd.prepare(project, pd.Source("wikitext-2"), [],
                   manager=self.FakeManager("keep me", "   ", ""))
        assert pd.load(project)["text"] == ["keep me"]

    def test_an_instruction_dataset_is_flagged_on_the_saved_text(self, tmp_path):
        project = _project(tmp_path, dataset_name="dolly")

        class InstructManager:
            def resolve(self, dataset_name, choice=None):
                from backend.dataset_preprocessor import ensure_text_column
                return ensure_text_column(hfd.Dataset.from_dict({
                    "instruction": ["What is a language model?"],
                    "output": ["A program that predicts text."]}))

        pd.prepare(project, pd.Source("dolly"), [], manager=InstructManager())
        assert project.read_config()["instruct_format"] is True

    def test_a_failure_comes_back_as_a_message_not_an_exception(self, tmp_path):
        class Broken:
            def resolve(self, dataset_name, choice=None):
                raise RuntimeError("the cache is gone")

        ok, msg = pd.prepare(_project(tmp_path), pd.Source("wikitext-2"), [],
                             manager=Broken())
        assert ok is False and "the cache is gone" in msg

    def test_progress_is_reported_for_the_whole_run(self, tmp_path):
        seen = []
        pd.prepare(_project(tmp_path), pd.Source("wikitext-2"), ["lowercase"],
                   progress=seen.append, manager=self.FakeManager("Hi"))
        assert any("Loading" in s for s in seen)
        assert any("Saving" in s for s in seen)


# ---------------------------------------------------------------------------
# The readers that used to find the folder four different ways
# ---------------------------------------------------------------------------
def test_every_reader_opens_the_same_folder(tmp_path):
    """tokenizer training, context-window measuring and the generated
    training file must agree on where the rows are."""
    from backend import tokenizer_manager

    project = _project(tmp_path, dataset_name="wikitext-2")
    pd.prepare(project, pd.Source("wikitext-2"), [],
               manager=TestPrepare.FakeManager("first row", "second row"))

    assert list(tokenizer_manager._load_text_iterator(str(project.path))) == [
        "first row", "second row"]

    # What backend/templates/defs_tail.py does at train time, verbatim.
    tail = (Path(__file__).parent.parent / "backend" / "templates"
            / "defs_tail.py").read_text(encoding="utf-8")
    assert "'preprocessed_data'" in tail or '"preprocessed_data"' in tail
    ds_dir = project.path / "datasets"
    ds_path = ds_dir / "preprocessed_data"
    if not ds_path.exists():
        ds_path = next(ds_dir.iterdir())
    assert ds_path == pd.directory(project)
    assert hfd.load_from_disk(str(ds_path))["text"] == ["first row", "second row"]


def test_dataset_manager_still_answers_for_older_callers(tmp_path, monkeypatch):
    """The wizard and the tests still ask DatasetManager; it must route to the
    same door rather than keep a second implementation."""
    import backend.dataset_manager as dm_mod

    dm = dm_mod.DatasetManager()
    monkeypatch.setattr(dm, "resolve",
                        lambda name, source_path=None, choice=None: _rows("a row"))
    project_path = str(tmp_path / "proj")
    ok, msg = dm.preprocess_and_save("wikitext-2", [], project_path)
    assert ok, msg
    assert pd.load(project_path)["text"] == ["a row"]
    assert json.loads((Path(project_path) / "config.json").read_text())[
        "preprocess_methods"] == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
