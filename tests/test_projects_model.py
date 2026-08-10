"""Unit tests for ProjectsModel (My Projects) + rename/delete/launch wiring.

Headless (offscreen Qt, no QML). Config paths are redirected into a temp dir by
patching backend.project_manager.USER_DATA_DIR / PROJECTS_FILE BEFORE the model
touches them — so nothing is written to the real APPDATA. Projects are built by
hand (config.json + filesystem markers) at three workflow stages, and we assert
the stage-aware summary strings, stage tags, rename/delete via the model, and the
AppController.launchProject decision per stage.

Run:  QT_QPA_PLATFORM=offscreen py -3.13 -m pytest tests/test_projects_model.py -v
"""

import os
import sys
import json
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt6.QtGui import QGuiApplication  # noqa: E402
from PyQt6.QtCore import QCoreApplication  # noqa: E402

import backend.project_manager as pm_mod  # noqa: E402
from ui.bridge.projects_model import (  # noqa: E402
    ProjectsModel, _size_label, _pretty_dataset, _pretty_optimizer,
)
from ui.bridge.app_controller import AppController  # noqa: E402


MODEL_CONFIG = {
    "type": "custom", "arch_type": "gpt2", "vocab_size": 8000,
    "n_layers": 6, "d_model": 512, "n_heads": 8, "context_window": 512,
}
HYPERPARAMS = {"optimizer": "adamw", "num_epochs": 6,
               "batch_size": 8, "learning_rate": 1e-4}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def app():
    inst = QCoreApplication.instance() or QGuiApplication.instance()
    if inst is None:
        inst = QGuiApplication(sys.argv[:1])
    return inst


@pytest.fixture
def tmp_projects(tmp_path, monkeypatch):
    root = tmp_path / "ml_app"
    (root / "projects").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pm_mod, "USER_DATA_DIR", root, raising=True)
    monkeypatch.setattr(pm_mod, "PROJECTS_FILE", root / "projects.json", raising=True)
    return root


def _make_project(root, name, config, *, preprocessed=False,
                  tokenizer=False, checkpoint=False):
    """Create a project folder with config.json + the requested fs markers."""
    pdir = root / "projects" / name
    pdir.mkdir(parents=True, exist_ok=True)
    cfg = {"project_name": name, "created": "2026-07-20T10:00:00"}
    cfg.update(config)
    (pdir / "config.json").write_text(json.dumps(cfg))
    if preprocessed:
        d = pdir / "datasets" / "wikitext-2_preprocessed"
        d.mkdir(parents=True, exist_ok=True)
        (d / "dataset_info.json").write_text("{}")
    if tokenizer:
        t = pdir / "tokenizer"
        t.mkdir(parents=True, exist_ok=True)
        (t / "metadata.json").write_text(json.dumps(
            {"source": "custom", "type": "bpe", "vocab_size": 8000}))
    if checkpoint:
        c = pdir / "checkpoints"
        c.mkdir(parents=True, exist_ok=True)
        (c / "1.pth").write_text("x")
    return str(pdir)


def _register(root, mapping):
    (root / "projects.json").write_text(json.dumps(mapping))


def _rows(model):
    out = {}
    for i in range(model.rowCount()):
        idx = model.index(i, 0)
        out[model.data(idx, ProjectsModel.NameRole)] = {
            "summary": model.data(idx, ProjectsModel.SummaryRole),
            "stage": model.data(idx, ProjectsModel.StageRole),
            "path": model.data(idx, ProjectsModel.PathRole),
        }
    return out


# ---------------------------------------------------------------------------
# Stage-aware summary strings
# ---------------------------------------------------------------------------
def test_summaries_three_stages(app, tmp_projects):
    root = tmp_projects
    p_setup = _make_project(
        root, "proj_setup",
        {"build_mode": "scratch", "dataset_name": "wikitext-2"},
        preprocessed=True)                       # dataset+preprocess done only
    p_ready = _make_project(
        root, "proj_ready",
        {"build_mode": "scratch", "dataset_name": "wikitext-2",
         "model_config": MODEL_CONFIG, "hyperparameters": HYPERPARAMS},
        preprocessed=True, tokenizer=True)       # fully configured, untrained
    p_done = _make_project(
        root, "proj_done",
        {"build_mode": "scratch", "dataset_name": "wikitext-2",
         "model_config": MODEL_CONFIG, "hyperparameters": HYPERPARAMS,
         "last_checkpoint": 6, "training_status": "completed"},
        preprocessed=True, tokenizer=True, checkpoint=True)
    _register(root, {"proj_setup": p_setup, "proj_ready": p_ready,
                     "proj_done": p_done})

    model = ProjectsModel()
    rows = _rows(model)

    size = _size_label(MODEL_CONFIG)             # e.g. "51M" — exact model math
    assert size and size.endswith("M")

    # mid-setup: name+branch+dataset+preprocess = 4 of 7 scratch steps
    assert rows["proj_setup"]["summary"] == "WikiText-2 · Setup 4/7"
    assert rows["proj_setup"]["stage"] == "setup"

    # configured, untrained
    assert rows["proj_ready"]["summary"] == f"{size} · WikiText-2 · AdamW · Ready to train"
    assert rows["proj_ready"]["stage"] == "ready"

    # trained to completion — only ever reported for training_status=completed
    assert rows["proj_done"]["summary"] == f"{size} · WikiText-2 · AdamW · Finished (6 epochs)"
    assert rows["proj_done"]["stage"] == "finished"


def test_interrupted_run_is_not_reported_as_finished(app, tmp_projects):
    """A run stopped during epoch 2 of 6 must not read "Finished (6 epochs)".

    Checkpoint 1.pth means epochs 0 and 1 finished, so 2 of the planned 6.
    """
    root = tmp_projects
    p = _make_project(
        root, "proj_stopped",
        {"build_mode": "scratch", "dataset_name": "wikitext-2",
         "model_config": MODEL_CONFIG, "hyperparameters": HYPERPARAMS,
         "training_status": "stopped"},
        preprocessed=True, tokenizer=True, checkpoint=True)
    (Path(p) / "checkpoints" / "1.pth").write_bytes(b"fake")
    _register(root, {"proj_stopped": p})

    rows = _rows(ProjectsModel())
    size = _size_label(MODEL_CONFIG)
    assert rows["proj_stopped"]["summary"] == \
        f"{size} · WikiText-2 · AdamW · Stopped (2/6 epochs)"
    assert rows["proj_stopped"]["stage"] == "stopped"


def test_checkpoint_without_recorded_outcome_is_not_finished(app, tmp_projects):
    """Projects predating training_status have a checkpoint but no outcome;
    absent proof of completion they must not claim to be finished."""
    root = tmp_projects
    p = _make_project(
        root, "legacy_proj",
        {"build_mode": "scratch", "dataset_name": "wikitext-2",
         "model_config": MODEL_CONFIG, "hyperparameters": HYPERPARAMS},
        preprocessed=True, tokenizer=True, checkpoint=True)
    _register(root, {"legacy_proj": p})
    assert _rows(ProjectsModel())["legacy_proj"]["stage"] == "stopped"


def test_finetune_midsetup_total_is_six(app, tmp_projects):
    root = tmp_projects
    p = _make_project(
        root, "ft_setup",
        {"build_mode": "finetune", "dataset_name": "alpaca"},
        preprocessed=True)
    _register(root, {"ft_setup": p})
    model = ProjectsModel()
    rows = _rows(model)
    # name+branch+dataset+preprocess = 4 of 6 finetune steps
    assert rows["ft_setup"]["summary"] == "Alpaca · Setup 4/6"


def test_helpers():
    assert _pretty_dataset("wikitext-2") == "WikiText-2"
    assert _pretty_dataset("unknown_ds") == "unknown_ds"
    assert _pretty_optimizer("adamw") == "AdamW"
    assert _pretty_optimizer("sgd") == "SGD"


# ---------------------------------------------------------------------------
# Rename / delete via the model
# ---------------------------------------------------------------------------
def test_rename_moves_folder_and_registry(app, tmp_projects):
    root = tmp_projects
    old = _make_project(root, "old_name", {"build_mode": "scratch"})
    _register(root, {"old_name": old})
    model = ProjectsModel()

    assert model.renameProject("old_name", "new_name") is True

    # Folder moved, old gone.
    assert not Path(old).exists()
    assert (root / "projects" / "new_name" / "config.json").exists()
    # Registry updated.
    registry = json.loads((root / "projects.json").read_text())
    assert "old_name" not in registry and "new_name" in registry
    # config.json project_name synced.
    cfg = json.loads((root / "projects" / "new_name" / "config.json").read_text())
    assert cfg["project_name"] == "new_name"
    # Model refreshed.
    assert "new_name" in _rows(model) and "old_name" not in _rows(model)


def test_rename_duplicate_is_rejected(app, tmp_projects):
    root = tmp_projects
    a = _make_project(root, "aaa", {})
    b = _make_project(root, "bbb", {})
    _register(root, {"aaa": a, "bbb": b})
    model = ProjectsModel()
    # Renaming onto an existing name fails, leaves both intact.
    assert model.renameProject("aaa", "bbb") is False
    assert Path(a).exists() and Path(b).exists()


def test_delete_removes_project(app, tmp_projects):
    root = tmp_projects
    a = _make_project(root, "todelete", {})
    b = _make_project(root, "keep", {})
    _register(root, {"todelete": a, "keep": b})
    model = ProjectsModel()

    assert model.deleteProject("todelete") is True
    assert not Path(a).exists()
    registry = json.loads((root / "projects.json").read_text())
    assert "todelete" not in registry and "keep" in registry
    assert "todelete" not in _rows(model) and "keep" in _rows(model)


def test_project_properties(app, tmp_projects):
    root = tmp_projects
    p = _make_project(
        root, "props_proj",
        {"build_mode": "scratch", "dataset_name": "wikitext-2",
         "model_config": MODEL_CONFIG, "hyperparameters": HYPERPARAMS,
         "tokenizer": {"type": "bpe", "vocab_size": 8000},
         "training_status": "completed"},
        preprocessed=True, tokenizer=True, checkpoint=True)
    _register(root, {"props_proj": p})
    model = ProjectsModel()
    props = model.projectProperties(p)
    assert props["name"] == "props_proj"
    assert props["dataset"] == "WikiText-2"
    assert props["model"] == "custom"
    assert props["checkpoints"] == "1"
    assert props["status"] == "Finished"
    assert "AdamW" in props["hyperparams"]

    # Missing fields read "not set yet".
    bare = _make_project(root, "bare_proj", {})
    empty = model.projectProperties(bare)
    assert empty["hyperparams"] == "not set yet"
    assert empty["dataset"] == "not set yet"


# ---------------------------------------------------------------------------
# launchProject decision per stage (AppController)
# ---------------------------------------------------------------------------
def test_launch_configured_opens_dashboard(app, tmp_projects):
    root = tmp_projects
    p = _make_project(
        root, "cfg", {"model_config": MODEL_CONFIG, "hyperparameters": HYPERPARAMS})
    _register(root, {"cfg": p})
    ac = AppController(version="test")

    opened, resumed = [], []
    ac.openProjectRequested.connect(lambda x: opened.append(x))
    ac.resumeProjectRequested.connect(lambda x: resumed.append(x))

    assert ac.launchProject(p) == "dashboard"
    assert opened == [p] and resumed == []


def test_launch_halfconfigured_resumes_wizard(app, tmp_projects):
    root = tmp_projects
    p = _make_project(
        root, "half", {"build_mode": "scratch", "dataset_name": "wikitext-2"},
        preprocessed=True)
    _register(root, {"half": p})
    ac = AppController(version="test")

    opened, resumed = [], []
    ac.openProjectRequested.connect(lambda x: opened.append(x))
    ac.resumeProjectRequested.connect(lambda x: resumed.append(x))

    assert ac.launchProject(p) == "wizard"
    assert resumed == [p] and opened == []


def test_rows_sorted_by_last_edited(app, tmp_projects):
    """Most recently touched project first, with a human date label."""
    import os, time
    root = tmp_projects
    old = _make_project(root, "older", {"dataset_name": "wikitext-2"})
    new = _make_project(root, "newer", {"dataset_name": "wikitext-2"})
    _register(root, {"older": old, "newer": new})

    # Make "older" genuinely older than "newer".
    past = time.time() - 7200
    os.utime(os.path.join(old, "config.json"), (past, past))

    m = ProjectsModel()
    names = [m.data(m.index(i, 0), ProjectsModel.NameRole)
             for i in range(m.rowCount())]
    assert names[0] == "newer", names
    edited = m.data(m.index(0, 0), ProjectsModel.EditedRole)
    assert edited, "no last-edited label"
