"""End-to-end integration test — proves the screens are actually WIRED together,
not just individually correct. Drives one full project lifecycle THROUGH the real
ViewModels (headless, offscreen), mocking only torch/network/tokenizer backend
methods (exactly as the per-screen VM tests do):

  NewProjectVM (create scratch, walk all 7 steps, Finish)
     -> AppController.openProject fires with the path
     -> TrainingVM.loadProject: state idle, specs strip populated
     -> fake training stream: idle -> training -> done, loss/val/perplexity fill
     -> ProjectsModel.refresh: the project appears with a stage-aware summary
     -> AppController.launchProject routes configured=dashboard / half-done=wizard
     -> NewProjectVM.resumeProject lands the half-done project on its first gap

Run:  QT_QPA_PLATFORM=offscreen py -3.13 -m pytest tests/test_integration_e2e.py -v
"""

import os
import sys
import json
import math
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt6.QtGui import QGuiApplication  # noqa: E402
from PyQt6.QtCore import QCoreApplication  # noqa: E402

import backend.dataset_manager as dc_mod  # noqa: E402
import backend.project_manager as pm_mod  # noqa: E402
import backend.tokenizer_manager as tok_mod  # noqa: E402
import backend.model_trainer as mt_mod  # noqa: E402

from ui.bridge.new_project_vm import NewProjectVM  # noqa: E402
from ui.bridge.training_vm import TrainingVM  # noqa: E402
from ui.bridge.projects_model import ProjectsModel  # noqa: E402
from ui.bridge.app_controller import AppController  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures (mirror the per-screen VM tests)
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


@pytest.fixture
def patched(tmp_projects, monkeypatch):
    """Recording fakes for the heavy backend ops that also write the fs markers
    the wizard's gating checks — proving wiring without torch/tokenizers/network."""
    calls = {"download": [], "preprocess": [], "train_tok": []}

    def fake_download(self, dataset_name, config=None, project_path=None,
                      progress_callback=None, **kw):
        calls["download"].append({"dataset": dataset_name})
        if progress_callback:
            progress_callback("downloading (mock)")
        return {"mock_dataset": dataset_name}

    def fake_preprocess(self, dataset_name, methods, project_path,
                        progress_callback=None, regex='', source_path=None,
                        choice=None):
        calls["preprocess"].append({"methods": list(methods)})
        d = Path(project_path) / "datasets" / f"{dataset_name}_preprocessed"
        d.mkdir(parents=True, exist_ok=True)
        (d / "dataset_info.json").write_text("{}")
        return True, "preprocessed (mock)"

    def fake_train_tok(tokenizer_type, project_path, vocab_size,
                       special_tokens=None, progress_callback=None):
        calls["train_tok"].append({"vocab_size": vocab_size})
        tok_dir = Path(project_path) / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)
        (tok_dir / "metadata.json").write_text(json.dumps(
            {"source": "custom", "type": tokenizer_type, "vocab_size": vocab_size}))
        return str(tok_dir)

    monkeypatch.setattr(dc_mod.DatasetManager, "download_dataset", fake_download)
    monkeypatch.setattr(dc_mod.DatasetManager, "preprocess_and_save", fake_preprocess)
    monkeypatch.setattr(tok_mod, "train_tokenizer", fake_train_tok)
    return calls


def make_fake_trainer(script, result=None):
    class FakeTrainer:
        def __init__(self, project_path, config):
            self.project_path = project_path
            self.config = config

        def setup_training(self):
            return True

        def train(self, resume_from_checkpoint=None, progress_callback=None,
                  stop_event=None):
            for m in script:
                if stop_event is not None and stop_event.is_set():
                    break
                if progress_callback:
                    progress_callback(m)
            return result if result is not None else {"success": True}

    return FakeTrainer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _advance(vm, app, timeout=30):
    vm.next()
    t0 = time.time()
    while vm.busy and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()


def _pump_until(app, predicate, timeout=10):
    t0 = time.time()
    while not predicate() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    return predicate()


def _configure_scratch(app, name):
    """Walk a fresh scratch project through all 7 wizard steps. Returns the VM."""
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = name
    _advance(vm, app)                 # name -> branch
    vm.modeInput = "scratch"
    _advance(vm, app)                 # -> dataset
    vm.datasetInput = "wikitext-2"
    _advance(vm, app)                 # -> preprocess
    vm.preprocessMethods = ["normalize_whitespace"]
    _advance(vm, app)                 # -> tokenizer
    vm.tokenizerMode = "custom"       # exercise the custom-training path
    vm.tokenizerType = "bpe"
    vm.vocabSize = 8000
    _advance(vm, app)                 # -> architecture
    vm.archLayers = 6
    vm.archDModel = 512
    vm.archHeads = 8
    vm.archContext = 512
    _advance(vm, app)                 # -> hyperparameters (last)
    return vm


# ---------------------------------------------------------------------------
# THE end-to-end lifecycle
# ---------------------------------------------------------------------------
def test_full_lifecycle_wizard_to_dashboard_to_projects(app, patched, tmp_projects,
                                                         monkeypatch):
    # --- 1. Wizard: create + fully configure a scratch project ------------
    app_ctl = AppController(version="0.6.0-alpha")
    opened = []
    app_ctl.openProjectRequested.connect(lambda p: opened.append(p))

    vm = _configure_scratch(app, "e2e_demo")
    # Wizard Finish is wired to AppController.openProject in the real app; do the
    # same connection and press Finish on the last step.
    vm.finished.connect(app_ctl.openProject)
    assert vm.isLastStep is True
    _advance(vm, app)                 # Finish

    project_path = vm.projectPath
    assert project_path and Path(project_path, "config.json").exists()
    # Finish -> openProject fired with the path (Dashboard would be pushed in QML)
    assert opened == [project_path]
    assert app_ctl.currentProjectPath == project_path

    # --- 2. Dashboard loads the just-finished project ----------------------
    tvm = TrainingVM()
    tvm.projectPath = project_path
    assert tvm.state == "idle"                      # configured, no checkpoint yet
    specs = tvm.specs
    assert specs["name"] == "e2e_demo"
    assert specs["dataset"] == "wikitext-2"
    assert specs["optimizer"]                        # populated from hyperparams
    assert specs["params"].endswith("M")

    # --- 3. Run a scripted training stream through the SAME VM -------------
    script = [
        {"epoch": 0, "total_epochs": 2, "step": 1, "total_steps": 2,
         "loss": 3.0, "global_step": 1},
        {"epoch": 0, "total_epochs": 2, "step": 2, "total_steps": 2,
         "loss": 2.4, "val_loss": 2.6, "global_step": 2},
        {"epoch": 1, "total_epochs": 2, "step": 2, "total_steps": 2,
         "loss": 2.0, "val_loss": 2.3, "global_step": 4},
    ]
    monkeypatch.setattr(mt_mod, "ModelTrainer",
                        make_fake_trainer(script, {"success": True}))
    states = []
    tvm.stateChanged.connect(lambda: states.append(tvm.state))
    tvm.start()
    assert _pump_until(app, lambda: tvm.state in ("done", "error"))
    assert tvm.state == "done"
    assert "training" in states
    assert len(tvm.trainPoints) == 3
    assert len(tvm.valPoints) == 2
    assert abs(tvm.perplexity - math.exp(2.0)) < 1e-6

    # --- 4. My Projects lists it with a stage-aware summary ---------------
    pm = ProjectsModel()               # instantiated after patch -> tmp registry
    pm.refresh()
    rows = {pm.data(pm.index(i), ProjectsModel.NameRole):
            pm.data(pm.index(i), ProjectsModel.SummaryRole)
            for i in range(pm.rowCount())}
    assert "e2e_demo" in rows
    # Fully configured, no checkpoint on disk yet -> "Ready to train"
    assert rows["e2e_demo"].endswith("Ready to train")
    assert "wikitext-2".replace("wikitext-2", "WikiText-2") in rows["e2e_demo"]

    # Drop a checkpoint file -> summary flips to Finished
    ck = Path(project_path) / "checkpoints"
    ck.mkdir(exist_ok=True)
    (ck / "0.pth").write_bytes(b"fake")
    pm.refresh()
    summary = {pm.data(pm.index(i), ProjectsModel.NameRole):
               pm.data(pm.index(i), ProjectsModel.SummaryRole)
               for i in range(pm.rowCount())}["e2e_demo"]
    assert "Finished" in summary

    # --- 5. Launch routing: configured -> dashboard -----------------------
    assert app_ctl.launchProject(project_path) == "dashboard"


def test_launch_half_configured_routes_to_wizard_and_resumes(app, patched,
                                                             tmp_projects):
    # Build a half-configured project: name+branch+dataset+preprocess done,
    # nothing past preprocess -> first gap is the tokenizer step (scratch).
    from backend.project_manager import ProjectManager
    pc = ProjectManager()
    path = pc.create_project("half_demo")
    cfg = json.loads((Path(path) / "config.json").read_text())
    cfg.update({"build_mode": "scratch", "dataset_name": "wikitext-2"})
    (Path(path) / "config.json").write_text(json.dumps(cfg))
    d = Path(path) / "datasets" / "wikitext-2_preprocessed"
    d.mkdir(parents=True, exist_ok=True)
    (d / "dataset_info.json").write_text("{}")

    app_ctl = AppController()
    resumed = []
    app_ctl.resumeProjectRequested.connect(lambda p: resumed.append(p))

    # Not fully configured -> launch routes to the wizard, not the dashboard.
    assert app_ctl.launchProject(path) == "wizard"
    assert resumed == [path]

    # Resuming lands on the first incomplete step (tokenizer for scratch).
    rvm = NewProjectVM()
    rvm.resumeProject(path)
    assert rvm.mode == "scratch"
    assert rvm.currentStepId == "tokenizer"
    assert rvm.datasetInput == "wikitext-2"
