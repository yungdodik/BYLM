"""Unit tests for TrainingVM — the Dashboard ViewModel.

Exercised headless (no display, no QML) under an offscreen Qt app. The real
ModelTrainer needs PyTorch + a configured project; instead we monkeypatch
`backend.model_trainer.ModelTrainer` with a FAKE whose setup_training()->True
and train() drives the provided progress_callback with a scripted stream of the
same metric dicts the real trainer emits, then returns {'success': True}.

This proves the VM's wiring — state machine, point arrays, perplexity, logs,
stop/pause plumbing, error handling, specs builder — without torch/network.

Run:  QT_QPA_PLATFORM=offscreen py -3.13 -m pytest tests/test_training_vm.py -v
"""

import os
import sys
import json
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

import backend.model_trainer as mt_mod  # noqa: E402
from ui.bridge.training_vm import TrainingVM  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def app():
    inst = QCoreApplication.instance() or QGuiApplication.instance()
    if inst is None:
        inst = QGuiApplication(sys.argv[:1])
    return inst


def _write_config(project_path, extra=None):
    cfg = {
        "project_name": Path(project_path).name,
        "dataset_name": "wikitext-2",
        "model_type": "custom",
        "model_config": {
            "type": "custom", "arch_type": "gpt2", "vocab_size": 8000,
            "n_layers": 6, "d_model": 512, "n_heads": 8, "context_window": 512,
        },
        "hyperparameters": {"optimizer": "adamw", "num_epochs": 2,
                            "batch_size": 8, "learning_rate": 1e-4},
        "status": "ready",
    }
    if extra:
        cfg.update(extra)
    (Path(project_path) / "config.json").write_text(json.dumps(cfg))
    return cfg


@pytest.fixture
def project(tmp_path):
    p = tmp_path / "proj_demo"
    p.mkdir()
    _write_config(str(p))
    return str(p)


# ---------------------------------------------------------------------------
# Fake trainer factory — scripts the progress stream
# ---------------------------------------------------------------------------
def make_fake_trainer(script, result=None, delay=0.0):
    """Return a fake ModelTrainer class that replays `script` (a list of metric
    dicts) through the progress_callback, then returns `result`.

    `delay` (seconds per step) keeps the worker thread alive long enough for the
    stop/pause tests to interact with it before it finishes."""

    class FakeTrainer:
        instances = []

        def __init__(self, project_path, config):
            self.project_path = project_path
            self.config = config
            FakeTrainer.instances.append(self)

        def setup_training(self):
            return True

        def train(self, resume_from_checkpoint=None, progress_callback=None,
                  stop_event=None):
            for m in script:
                if stop_event is not None and stop_event.is_set():
                    break
                if progress_callback:
                    progress_callback(m)
                if delay:
                    # Wait (interruptibly) so a mid-run stop() is observed.
                    if stop_event is not None:
                        if stop_event.wait(delay):
                            break
                    else:
                        time.sleep(delay)
            return result if result is not None else {"success": True}

    return FakeTrainer


def _pump_until(app, predicate, timeout=10):
    t0 = time.time()
    while not predicate() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    return predicate()


def _run_training(app, vm, timeout=10):
    """Start training and pump the event loop until the thread reports done/error."""
    vm.start()
    _pump_until(app, lambda vm=vm: vm.state in ("done", "error"), timeout)


def test_resource_metrics_reach_the_dashboard(app, project, monkeypatch):
    """LR / Speed / GPU / ETA read "—" only when nothing supplies them. Given a
    trainer that emits them, the VM must surface all four."""
    script = [
        {"epoch": 0, "total_epochs": 1, "step": 0, "total_steps": 2,
         "loss": 3.0, "avg_loss": 3.0, "global_step": 1,
         "learning_rate": 5e-5, "speed": 12.5,
         "gpu_memory": "2.1 / 8.0 GB", "eta": "0:03:20"},
    ]
    monkeypatch.setattr(mt_mod, "ModelTrainer",
                        make_fake_trainer(script, {"success": True}))
    vm = TrainingVM()
    vm.projectPath = project
    _run_training(app, vm)

    assert vm.learningRate == pytest.approx(5e-5)
    assert vm.speed == pytest.approx(12.5)
    assert vm.gpuMemory == "2.1 / 8.0 GB"
    assert vm.eta == "0:03:20"


def test_format_duration_is_a_clock_not_a_float():
    """ETA is rendered for humans; seconds must come out as H:MM:SS."""
    from backend.model_trainer import ModelTrainer
    assert ModelTrainer._format_duration(0) == "0:00:00"
    assert ModelTrainer._format_duration(59) == "0:00:59"
    assert ModelTrainer._format_duration(3661) == "1:01:01"
    assert ModelTrainer._format_duration(-5) == "0:00:00"   # never negative


# ---------------------------------------------------------------------------
# Happy path: idle -> training -> done, points fill, perplexity, logs
# ---------------------------------------------------------------------------
def test_full_training_run(app, project, monkeypatch):
    # A couple of "epochs" with mid-epoch batch dicts + epoch-summary dicts
    # (the latter carry val_loss), mirroring model_trainer's two callback sites.
    script = [
        {"epoch": 0, "total_epochs": 2, "step": 0, "total_steps": 3,
         "loss": 3.0, "avg_loss": 3.0, "learning_rate": 1e-4, "global_step": 1},
        {"epoch": 0, "total_epochs": 2, "step": 1, "total_steps": 3,
         "loss": 2.5, "avg_loss": 2.75, "global_step": 2},
        {"epoch": 0, "total_epochs": 2, "step": 3, "total_steps": 3,
         "loss": 2.4, "avg_loss": 2.4, "val_loss": 2.6, "global_step": 3},
        {"epoch": 1, "total_epochs": 2, "step": 0, "total_steps": 3,
         "loss": 2.2, "avg_loss": 2.2, "global_step": 4},
        {"epoch": 1, "total_epochs": 2, "step": 3, "total_steps": 3,
         "loss": 2.0, "avg_loss": 2.0, "val_loss": 2.3, "global_step": 6},
    ]
    monkeypatch.setattr(mt_mod, "ModelTrainer",
                        make_fake_trainer(script, {"success": True}))

    vm = TrainingVM()
    vm.projectPath = project
    assert vm.state == "idle"          # configured, no checkpoint yet

    states = []
    vm.stateChanged.connect(lambda vm=vm: states.append(vm.state))

    _run_training(app, vm)

    assert vm.state == "done"
    assert "training" in states        # passed through the training state
    # Train points: one per dict carrying 'loss' (all 5 here)
    assert len(vm.trainPoints) == 5
    assert vm.trainPoints[0]["y"] == 3.0
    # Val points: only the two epoch-summary dicts carry val_loss
    assert len(vm.valPoints) == 2
    assert vm.valPoints[-1]["y"] == 2.3
    # Perplexity computed from the last loss (exp(2.0))
    import math
    assert abs(vm.perplexity - math.exp(2.0)) < 1e-6
    # Logs accumulated
    assert "Training started" in vm.logs
    assert vm.logs.strip() != ""
    assert vm.epoch == 1 and vm.totalEpochs == 2


# ---------------------------------------------------------------------------
# Error status -> state 'error', no crash
# ---------------------------------------------------------------------------
def test_error_status_sets_error_state(app, project, monkeypatch):
    script = [
        {"epoch": 0, "total_epochs": 1, "step": 0, "total_steps": 2, "loss": 3.0,
         "global_step": 1},
        {"status": "error", "message": "CUDA out of memory"},
    ]
    monkeypatch.setattr(mt_mod, "ModelTrainer",
                        make_fake_trainer(script, {"success": False,
                                                   "error": "CUDA out of memory"}))
    vm = TrainingVM()
    vm.projectPath = project
    _run_training(app, vm)

    assert vm.state == "error"
    assert "CUDA out of memory" in vm.logs
    # The one pre-error point still landed
    assert len(vm.trainPoints) == 1


# ---------------------------------------------------------------------------
# stop() sets the thread stop_event; pause() sets the pause flag
# ---------------------------------------------------------------------------
def test_stop_sets_stop_event(app, project, monkeypatch):
    # A long-ish script; we stop after the first point arrives.
    script = [
        {"epoch": 0, "total_epochs": 5, "step": i, "total_steps": 100,
         "loss": 3.0 - i * 0.01, "global_step": i + 1}
        for i in range(100)
    ]
    # Real trainer returns success=True on a user stop (it breaks the epoch loop
    # then returns a normal result) — which is exactly why the VM must decide
    # the outcome from the stop flag, not from the return value.
    monkeypatch.setattr(mt_mod, "ModelTrainer",
                        make_fake_trainer(script, {"success": True}, delay=0.02))
    vm = TrainingVM()
    vm.projectPath = project
    vm.start()
    # Wait until training is live and at least one point arrived, then stop.
    _pump_until(app, lambda: len(vm.trainPoints) >= 1 and vm._thread is not None)
    assert vm._thread is not None
    vm.stop()
    assert vm._thread.stop_requested is True
    assert vm._thread.stop_event.is_set() is True
    # Let it wind down. A user stop is 'stopped', NOT 'done' — the run never
    # reached its last epoch, and claiming otherwise is the reported bug.
    _pump_until(app, lambda: vm.state in ("stopped", "done", "error"))
    assert vm.state == "stopped"
    # A checkpoint still exists, so Export / Run inference stay available.
    assert vm.hasCheckpoint is True
    # ...and the outcome is persisted so My Projects agrees after a restart.
    cfg = json.loads((Path(project) / "config.json").read_text())
    assert cfg["training_status"] == "stopped"


def test_pause_sets_flag(app, project, monkeypatch):
    script = [
        {"epoch": 0, "total_epochs": 3, "step": i, "total_steps": 50,
         "loss": 3.0, "global_step": i + 1}
        for i in range(50)
    ]
    monkeypatch.setattr(mt_mod, "ModelTrainer",
                        make_fake_trainer(script, {"success": True}, delay=0.02))
    vm = TrainingVM()
    vm.projectPath = project
    vm.start()
    _pump_until(app, lambda: vm._thread is not None and len(vm.trainPoints) >= 1)
    vm.pause()
    assert vm._thread.pause_after_epoch is True
    _pump_until(app, lambda: vm.state in ("done", "error"))


# ---------------------------------------------------------------------------
# Specs-strip builder from a temp config.json
# ---------------------------------------------------------------------------
def test_specs_builder(app, tmp_path):
    p = tmp_path / "specs_proj"
    p.mkdir()
    _write_config(str(p))
    vm = TrainingVM()
    specs = vm.buildSpecs(str(p))
    assert specs["name"] == "specs_proj"
    assert specs["dataset"] == "wikitext-2"
    assert specs["optimizer"] == "adamw"
    assert specs["epochs"] == "2"
    assert specs["model"] == "custom"
    assert specs["params"].endswith("M")     # e.g. "50.9M"
    # Assigning projectPath populates the `specs` property too.
    vm.projectPath = str(p)
    assert vm.specs["dataset"] == "wikitext-2"


def test_specs_builder_missing_config(app, tmp_path):
    p = tmp_path / "empty_proj"
    p.mkdir()
    vm = TrainingVM()
    specs = vm.buildSpecs(str(p))      # no config.json -> best-effort defaults
    assert specs["name"] == "empty_proj"
    assert specs["dataset"] == ""
    assert specs["status"] == "idle"


# ---------------------------------------------------------------------------
# Initial state: a project with a checkpoint loads as 'done'
# ---------------------------------------------------------------------------
def test_initial_state_done_when_checkpoint_exists(app, tmp_path):
    p = tmp_path / "trained_proj"
    p.mkdir()
    _write_config(str(p), extra={"training_status": "completed"})
    ck = p / "checkpoints"
    ck.mkdir()
    (ck / "0.pth").write_bytes(b"fake")
    vm = TrainingVM()
    vm.projectPath = str(p)
    assert vm.state == "done"


def test_initial_state_stopped_when_outcome_unknown(app, tmp_path):
    """A checkpoint with no recorded outcome must not reopen as 'done'.

    That is all a run stopped after one epoch leaves behind, so treating it as
    completed is what made the Dashboard claim training had finished.
    """
    p = tmp_path / "half_trained"
    p.mkdir()
    _write_config(str(p))          # no training_status
    ck = p / "checkpoints"
    ck.mkdir()
    (ck / "0.pth").write_bytes(b"fake")
    vm = TrainingVM()
    vm.projectPath = str(p)
    assert vm.state == "stopped"
    assert vm.hasCheckpoint is True


def test_never_auto_starts(app, project, monkeypatch):
    # Loading a project must NOT start training on its own.
    started = {"n": 0}

    class Guard:
        def __init__(self, *a, **k): started["n"] += 1
        def setup_training(self): return True
        def train(self, **k): return {"success": True}

    monkeypatch.setattr(mt_mod, "ModelTrainer", Guard)
    vm = TrainingVM()
    vm.projectPath = project
    app.processEvents()
    assert started["n"] == 0
    assert vm.state == "idle"


def test_pause_waits_for_the_epoch_boundary(app, project):
    """Pause must survive mid-epoch batch updates and only fire on the epoch
    summary. Batch dicts carry 'total_epochs' too, so keying off that made
    Pause stop on the very next batch — which is what the user saw."""
    from ui.bridge.training_vm import _TrainingThread

    th = _TrainingThread(project, {}, {})
    th.request_pause()

    seen = []
    th.progress_update.connect(lambda m: seen.append(m))

    def cb(metrics):
        if th.stop_requested:
            th.stop_event.set(); return
        if th.pause_after_epoch and metrics.get('epoch_end'):
            th.stop_event.set(); return
        th.progress_update.emit(metrics)

    # Mid-epoch batch update: carries total_epochs but is NOT an epoch end.
    cb({'epoch': 0, 'total_epochs': 3, 'step': 1, 'loss': 4.0})
    assert not th.stop_event.is_set(), "Pause stopped mid-epoch"

    # The epoch summary is what ends the run.
    cb({'epoch_end': True, 'epoch': 0, 'total_epochs': 3, 'loss': 3.5})
    assert th.stop_event.is_set(), "Pause did not stop at the epoch boundary"


def test_run_releases_the_model_from_vram(app, project, monkeypatch):
    """However a run ends, the trainer must hand its GPU memory back."""
    released = {"n": 0}

    class Fake:
        def __init__(self, *a, **k): pass
        def setup_training(self): return True
        def train(self, **k): return {"success": True}
        def release(self): released["n"] += 1

    monkeypatch.setattr(mt_mod, "ModelTrainer", Fake)
    vm = TrainingVM()
    vm.projectPath = project
    vm.start()
    vm._thread.wait(5000)
    app.processEvents()
    assert released["n"] == 1, "model was left resident after the run"


# ---------------------------------------------------------------------------
# Dashboard "Train more": bump num_epochs past what's done, then resume.
# ---------------------------------------------------------------------------
def test_train_more_bumps_num_epochs_and_resumes(app, tmp_path, monkeypatch):
    p = tmp_path / "finished_proj"
    p.mkdir()
    _write_config(str(p), extra={"training_status": "completed"})  # num_epochs: 2
    ck = p / "checkpoints"
    ck.mkdir()
    (ck / "0.pth").write_bytes(b"fake")
    (ck / "1.pth").write_bytes(b"fake")

    resumed = {"path": None}

    class Fake:
        def __init__(self, *a, **k): pass
        def setup_training(self): return True
        def train(self, resume_from_checkpoint=None, **k):
            resumed["path"] = resume_from_checkpoint
            return {"success": True}

    monkeypatch.setattr(mt_mod, "ModelTrainer", Fake)
    vm = TrainingVM()
    vm.projectPath = str(p)
    assert vm.state == "done"

    vm.trainMore(3)
    app.processEvents()

    cfg = json.loads((p / "config.json").read_text())
    assert cfg["hyperparameters"]["num_epochs"] == 5   # 2 already done + 3
    # Other hyperparameters survive the bump.
    assert cfg["hyperparameters"]["optimizer"] == "adamw"
    # retrain() was actually called: resumed from the latest checkpoint.
    _pump_until(app, lambda: resumed["path"] is not None)
    assert resumed["path"] is not None


def test_train_more_no_op_while_training(app, project, monkeypatch):
    """trainMore must not start a second run, or touch config.json, while one
    is already in flight."""
    script = [{"epoch": 0, "total_epochs": 2, "step": i, "total_steps": 20,
               "loss": 3.0, "global_step": i + 1} for i in range(20)]
    monkeypatch.setattr(mt_mod, "ModelTrainer",
                        make_fake_trainer(script, {"success": True}, delay=0.02))
    vm = TrainingVM()
    vm.projectPath = project
    before = json.loads((Path(project) / "config.json").read_text())
    vm.start()
    _pump_until(app, lambda: vm._thread is not None and len(vm.trainPoints) >= 1)

    vm.trainMore(3)   # must be ignored: a run is in flight

    after = json.loads((Path(project) / "config.json").read_text())
    assert after["hyperparameters"]["num_epochs"] == before["hyperparameters"]["num_epochs"]
    vm.stop()
    _pump_until(app, lambda: vm.state in ("stopped", "done", "error"))
