"""TrainingVM — ViewModel for the Dashboard (MVVM).

ALL Dashboard logic lives here so it is unit-testable headless (no display, no
QML). QML binds to the properties and calls the @pyqtSlot methods; it never
touches the backend directly. This absorbs what used to live in TrainingDialog:

  * load a project by ``projectPath`` -> build the specs strip from config.json
  * a state machine: idle | training | done | error (Dashboard buttons swap on it)
  * start(): port of TrainingThread — build merged_config with settings injection,
    run ModelTrainer on a QThread, forward progress dicts to live properties
  * pause() (after epoch) / stop() (mid-epoch, saves checkpoint) / retrain()
    (resume from the last checkpoint)
  * live metrics: loss, val loss, perplexity (= exp(loss), overflow-guarded),
    learning rate, speed, gpu memory, ETA, epoch/step progress, growing logs
  * point arrays (trainPoints / valPoints) feeding the LossCanvas
  * export: checkpoint list + formats + off-thread export

Training is launched ONLY from the Dashboard by a deliberate press — never
auto-started. Registered as the context property "trainingVM".
"""

import math
import threading
from pathlib import Path

from PyQt6.QtCore import QObject, QThread, pyqtSlot, pyqtProperty, pyqtSignal

from backend.project import Project, run_outcome
from ui.bridge.jobs import run_job, keep_alive


# ---------------------------------------------------------------------------
# The stop/pause/outcome state machine. Plain Python, no Qt — a QThread must
# outlive its own run(), but nothing about THIS logic depends on threading;
# it just decides, given the requested flags and the metrics dict a training
# step just reported, whether to halt and why. Kept separate from
# _TrainingThread so it can be unit-tested with no Qt, no thread, no event
# loop (see tests/test_training_run_state.py).
# ---------------------------------------------------------------------------
class TrainingRunState:
    def __init__(self):
        self.stop_requested = False
        self.pause_after_epoch = False
        # Scheduled stop: run until this epoch index has finished, then stop.
        # None = no schedule. Tracked against the epoch currently in flight.
        self.stop_after_epoch = None
        self._scheduled_triggered = False
        self._last_epoch = 0
        self.stop_event = threading.Event()

    def request_stop(self):
        """Request immediate training stop (mid-epoch)."""
        self.stop_requested = True
        self.stop_event.set()

    def request_pause(self):
        """Request training to pause after the current epoch finishes."""
        self.pause_after_epoch = True

    def request_stop_after(self, n_epochs):
        """Schedule a graceful stop after `n_epochs` more full epochs.

        1 = 'after this epoch' (finish the one now running), 2 = one more after
        that, and so on. 0 (or less) means stop now.
        """
        if n_epochs <= 0:
            self.request_stop()
            return
        self.stop_after_epoch = self._last_epoch + (n_epochs - 1)

    def outcome_of_run(self):
        """Why the epoch loop ended -> (outcome, user-facing message).

        Stop wins over pause: pressing Stop while a pause is pending ends the
        run immediately, so it is a stop, not a pause.
        """
        if self.stop_requested or self._scheduled_triggered:
            return 'stopped', 'Training stopped by user'
        if self.pause_after_epoch:
            return 'paused', 'Training paused after the current epoch'
        return 'completed', 'Training completed successfully'

    def should_halt(self, metrics):
        """Update epoch tracking from a progress dict and decide whether the
        run should stop now.

        Returns True iff the caller should set stop_event and swallow this
        metrics dict instead of forwarding it to the UI.
        """
        if self.stop_requested:
            self.stop_event.set()
            return True
        # Track the epoch currently in flight so a scheduled stop knows where
        # "now" is when the user picks "after N epochs".
        ep = metrics.get('epoch')
        if ep is not None:
            self._last_epoch = int(ep)
        # Pause / scheduled-stop both act at an epoch boundary. Only the
        # once-per-epoch summary carries 'epoch_end'; batch updates carry
        # 'total_epochs' too, so keying off that made Pause stop on the very
        # next batch instead.
        if metrics.get('epoch_end'):
            if self.pause_after_epoch:
                self.stop_event.set()
                return True
            if (self.stop_after_epoch is not None and ep is not None
                    and int(ep) >= self.stop_after_epoch):
                self._scheduled_triggered = True
                self.stop_event.set()
                return True
        return False


# ---------------------------------------------------------------------------
# Ported training thread (from ui/dialogs/training_dialog.TrainingThread).
# Kept inside the VM so the Dashboard never imports the old widget dialog.
# ModelTrainer is imported at run() time so tests can monkeypatch
# backend.model_trainer.ModelTrainer with a fake.
#
# This one stays a QThread subclass rather than going through jobs.run_job:
# training is a long streaming job (many progress_update signals, not one
# fire-and-forget call), and request_stop/request_pause/outcome_of_run are
# real domain state, not thread plumbing. It owns the run loop; every
# stop/pause/outcome decision is delegated to TrainingRunState.
# ---------------------------------------------------------------------------
class _TrainingThread(QThread):
    progress_update = pyqtSignal(dict)
    training_finished = pyqtSignal(bool, str)

    def __init__(self, project_path, config, hyperparams, resume_from=None):
        super().__init__()
        self.project_path = project_path
        self.config = config
        self.hyperparams = hyperparams
        self.resume_from = resume_from
        self.trainer = None
        self._state = TrainingRunState()

    # ---- delegate to the extracted state machine --------------------------
    @property
    def stop_requested(self):
        return self._state.stop_requested

    @property
    def pause_after_epoch(self):
        return self._state.pause_after_epoch

    @property
    def stop_after_epoch(self):
        return self._state.stop_after_epoch

    @property
    def stop_event(self):
        return self._state.stop_event

    def request_stop(self):
        self._state.request_stop()

    def request_pause(self):
        self._state.request_pause()

    def request_stop_after(self, n_epochs):
        self._state.request_stop_after(n_epochs)

    def outcome_of_run(self):
        return self._state.outcome_of_run()

    def run(self):
        try:
            import backend.model_trainer as mt  # late import -> monkeypatchable
            self.trainer = mt.ModelTrainer(self.project_path, self.config)

            if not self.trainer.setup_training():
                self.training_finished.emit(False, "Failed to setup training")
                return

            def progress_callback(metrics):
                if self._state.should_halt(metrics):
                    return
                self.progress_update.emit(metrics)

            result = self.trainer.train(
                resume_from_checkpoint=self.resume_from or self.config.get('last_checkpoint'),
                progress_callback=progress_callback,
                stop_event=self.stop_event,
            )

            if not isinstance(result, dict) or not result.get('success'):
                error_msg = (result or {}).get('error', 'Training did not complete') \
                    if isinstance(result, dict) else 'Training did not complete'
                self.progress_update.emit({'status': 'error', 'message': error_msg})
                self.training_finished.emit(False, f"Training failed: {error_msg}")
                return

            # train() returns success even when the epoch loop broke out early
            # on the stop event, so "it returned" does NOT mean "it finished".
            # Only this thread knows why the loop ended — say so honestly.
            outcome, message = self.outcome_of_run()
            self.progress_update.emit({'status': outcome, 'message': message})
            self.training_finished.emit(True, message)

        except Exception as e:
            self.progress_update.emit({'status': 'error', 'message': str(e)})
            self.training_finished.emit(False, f"Training error: {str(e)}")

        finally:
            # However the run ended — completed, stopped mid-epoch, paused, or
            # crashed — the model has no reason to stay resident in VRAM. The
            # checkpoint on disk is what a resume reads from, not this object.
            # getattr: test fakes stand in for ModelTrainer and need not implement it.
            release = getattr(self.trainer, 'release', None)
            if callable(release):
                try:
                    release()
                except Exception:
                    pass
            self.trainer = None


class TrainingVM(QObject):
    # ---- notify signals ---------------------------------------------------
    stateChanged = pyqtSignal()
    specsChanged = pyqtSignal()
    projectChanged = pyqtSignal()
    metricsChanged = pyqtSignal()
    pointsChanged = pyqtSignal()
    logsChanged = pyqtSignal()
    # export
    exportBusyChanged = pyqtSignal()
    exportLogChanged = pyqtSignal()
    exportFinished = pyqtSignal(bool, str)
    # nav helper: ask QML to push the Inference placeholder
    inferenceRequested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._thread = None
        self._export_thread = None
        self._reset()

    def _reset(self):
        self._state = "idle"          # idle | training | done | error
        self._project_path = ""
        self._specs = {}
        self._last_resume = False     # how the last launch was started; retry() repeats it
        # live metrics
        self._loss = 0.0
        self._val_loss = 0.0
        self._perplexity = 0.0
        self._lr = 0.0
        self._speed = 0.0
        self._gpu_memory = ""
        self._eta = ""
        self._epoch = 0
        self._total_epochs = 0
        self._step = 0
        self._total_steps = 0
        self._logs = ""
        self._train_points = []       # [{"x": int, "y": float}, ...]
        self._val_points = []
        # export
        self._export_busy = False
        self._export_log = ""

    # ======================================================================
    # State machine
    # ======================================================================
    @pyqtProperty(str, notify=stateChanged)
    def state(self):
        return self._state

    def _set_state(self, s):
        if s != self._state:
            self._state = s
            self.stateChanged.emit()

    @pyqtProperty(bool, notify=stateChanged)
    def hasCheckpoint(self):
        """Whether a usable checkpoint exists — true for a completed run AND for
        an interrupted one, which is why Export/Inference key off this rather
        than off state === 'done'."""
        return self._state in ("done", "stopped", "paused")

    # ======================================================================
    # Project / specs
    # ======================================================================
    @pyqtProperty(str, notify=projectChanged)
    def projectPath(self):
        return self._project_path

    @projectPath.setter
    def projectPath(self, path):
        path = path or ""
        # Reload even if the same path (Dashboard reopened) to refresh specs.
        self._project_path = path
        self.projectChanged.emit()
        self._load_project()

    @pyqtSlot(str)
    def loadProject(self, path):
        """Explicit loader (same as assigning projectPath)."""
        self.projectPath = path

    @pyqtProperty("QVariantMap", notify=specsChanged)
    def specs(self):
        return dict(self._specs)

    def _load_project(self):
        """Build the specs strip and pick the initial state from disk."""
        if self._thread is not None and self._thread.isRunning():
            # Don't stomp a live run's derived state; just rebuild specs.
            self._specs = self.buildSpecs(self._project_path)
            self.specsChanged.emit()
            return
        self._specs = self.buildSpecs(self._project_path)
        self.specsChanged.emit()
        # Reset transient run data on (re)load — including how the last launch
        # was started, which belongs to the project being left behind.
        self._last_resume = False
        self._train_points = []
        self._val_points = []
        self._logs = ""
        self.pointsChanged.emit()
        self.logsChanged.emit()
        # Initial state from how the last run actually ended (see run_outcome).
        # The Dashboard's own word for a finished run is "done".
        try:
            wf = Project(self._project_path).workflow_state() \
                if self._project_path else {}
        except Exception:
            wf = {}
        outcome = run_outcome(wf)
        self._set_state({"none": "idle", "completed": "done"}.get(outcome, outcome))

    @pyqtSlot(str, result="QVariantMap")
    def buildSpecs(self, project_path):
        """Build the specs-strip summary from a project's config.json.

        Returns keys: name, model, params, dataset, optimizer, epochs, status.
        Never raises — a missing/corrupt config yields best-effort defaults.
        """
        out = {
            "name": "", "model": "", "params": "", "dataset": "",
            "optimizer": "", "epochs": "", "status": "idle",
        }
        if not project_path:
            return out
        p = Path(project_path)
        out["name"] = p.name
        cfg = Project(p).read_config()

        out["name"] = cfg.get("project_name") or p.name
        out["dataset"] = cfg.get("dataset_name", "") or ""
        out["status"] = cfg.get("status", "") or "idle"

        mc = cfg.get("model_config", {}) or {}
        model_type = mc.get("type") or cfg.get("model_type") or ""
        out["model"] = model_type
        # Parameter count via backend.estimates (pure math, no torch) — the
        # same formatter the Projects list uses, so the two screens agree.
        if mc:
            try:
                from backend import estimates
                out["params"] = estimates.format_param_count(mc)
            except Exception:
                out["params"] = ""

        hp = cfg.get("hyperparameters", {}) or {}
        out["optimizer"] = hp.get("optimizer", "") or ""
        epochs = hp.get("num_epochs", "")
        out["epochs"] = str(epochs) if epochs != "" else ""
        return out

    # ======================================================================
    # Live metric properties
    # ======================================================================
    @pyqtProperty(float, notify=metricsChanged)
    def loss(self):
        return self._loss

    @pyqtProperty(float, notify=metricsChanged)
    def valLoss(self):
        return self._val_loss

    @pyqtProperty(float, notify=metricsChanged)
    def perplexity(self):
        return self._perplexity

    @pyqtProperty(float, notify=metricsChanged)
    def learningRate(self):
        return self._lr

    @pyqtProperty(float, notify=metricsChanged)
    def speed(self):
        return self._speed

    @pyqtProperty(str, notify=metricsChanged)
    def gpuMemory(self):
        return self._gpu_memory

    @pyqtProperty(str, notify=metricsChanged)
    def eta(self):
        return self._eta

    @pyqtProperty(int, notify=metricsChanged)
    def epoch(self):
        return self._epoch

    @pyqtProperty(int, notify=metricsChanged)
    def totalEpochs(self):
        return self._total_epochs

    @pyqtProperty(int, notify=metricsChanged)
    def step(self):
        return self._step

    @pyqtProperty(int, notify=metricsChanged)
    def totalSteps(self):
        return self._total_steps

    @pyqtProperty(float, notify=metricsChanged)
    def progress(self):
        """Overall fraction 0..1 across epochs+steps, for a progress bar."""
        if self._total_epochs <= 0:
            return 0.0
        per = 1.0 / self._total_epochs
        frac = self._epoch * per
        if self._total_steps > 0:
            frac += per * (self._step / self._total_steps)
        return max(0.0, min(1.0, frac))

    @pyqtProperty(str, notify=logsChanged)
    def logs(self):
        return self._logs

    @pyqtProperty("QVariantList", notify=pointsChanged)
    def trainPoints(self):
        return list(self._train_points)

    @pyqtProperty("QVariantList", notify=pointsChanged)
    def valPoints(self):
        return list(self._val_points)

    # ======================================================================
    # Perplexity (overflow-guarded exp(loss))
    # ======================================================================
    @staticmethod
    def _ppl(loss):
        try:
            if loss is None:
                return 0.0
            # exp(709.7) is near float max; clamp to avoid OverflowError.
            return math.exp(min(float(loss), 700.0))
        except (OverflowError, ValueError, TypeError):
            return float("inf")

    # ======================================================================
    # Buttons -> actions
    # ======================================================================
    @pyqtSlot()
    def start(self):
        """Launch training for the active project. The ONLY entry point that
        starts a run (never auto-started). No-op if already training."""
        self._launch(resume=False)

    @pyqtSlot()
    def retrain(self):
        """Resume training from the project's last checkpoint."""
        self._launch(resume=True)

    @pyqtSlot()
    def retry(self):
        """Run the launch that just failed again — the same way it was launched.

        The error button says "Retry", so it has to repeat what was tried. It
        used to call start(), which restarts from epoch 0: a failed "Train more"
        then quietly threw away the finished run and retrained the whole thing.
        """
        self._launch(resume=self._last_resume)

    @pyqtSlot(int)
    def trainMore(self, n_epochs):
        """"Train more" (Dashboard, state == done): raise num_epochs past what
        the last run already finished, persist it the same way the wizard's
        Hyperparameters step does, then resume from the last checkpoint.
        No-op while a run is already in flight (retrain()'s own guard would
        catch this too, but checking here avoids writing config.json for
        nothing)."""
        if self._thread is not None and self._thread.isRunning():
            return
        if not self._project_path or n_epochs <= 0:
            return
        cfg = self._read_config()
        hp = dict(cfg.get("hyperparameters", {}) or {})
        done = int(hp.get("num_epochs") or self._total_epochs or 0)
        hp["num_epochs"] = done + int(n_epochs)
        self._write_config({"hyperparameters": hp})
        self.retrain()

    def _launch(self, resume):
        if self._thread is not None and self._thread.isRunning():
            return
        if not self._project_path:
            self._append_log("No project loaded.")
            self._set_state("error")
            return

        cfg = self._read_config()
        model_config = cfg.get("model_config", {}) or {}
        hyperparams = cfg.get("hyperparameters", {}) or {}
        if not model_config:
            self._append_log("Model configuration not set.")
            self._set_state("error")
            return
        if not hyperparams:
            self._append_log("Hyperparameters not configured.")
            self._set_state("error")
            return

        # Settings injection (device / checkpoint interval / max checkpoints).
        try:
            from config import load_settings
            settings = load_settings()
        except Exception:
            settings = {}
        merged_config = {
            **model_config,
            "device": settings.get("device", "auto"),
            "checkpoint_interval": settings.get("checkpoint_interval", 1),
            "max_checkpoints": settings.get("max_checkpoints", 5),
            "last_checkpoint": cfg.get("last_checkpoint"),
        }

        resume_from = self._latest_checkpoint() if resume else None
        if resume and not resume_from:
            self._append_log("No checkpoint to resume from.")
            self._set_state("error")
            return

        # Fresh run: clear the graph + logs.
        self._train_points = []
        self._val_points = []
        self.pointsChanged.emit()
        self._logs = ""
        self.logsChanged.emit()

        self._set_state("training")
        self._last_resume = resume
        self._append_log("Resuming training..." if resume else "Training started...")

        self._thread = _TrainingThread(
            self._project_path, merged_config, hyperparams, resume_from=resume_from
        )
        self._thread.progress_update.connect(self._on_progress)
        self._thread.training_finished.connect(self._on_finished)
        keep_alive(self, self._thread)
        self._thread.start()

    @pyqtSlot()
    def pause(self):
        """Pause after the current epoch finishes."""
        if self._thread is not None and self._thread.isRunning():
            self._thread.request_pause()
            self._append_log("Pausing after current epoch...")

    @pyqtSlot()
    def stop(self):
        """Stop immediately (mid-epoch). The trainer saves a checkpoint."""
        if self._thread is not None and self._thread.isRunning():
            self._thread.request_stop()
            self._append_log("Stopping training...")

    @pyqtSlot(int)
    def stopAfter(self, n_epochs):
        """Schedule when training stops: 0 = now, 1 = after this epoch,
        2 = after two more epochs, etc. Lets the user let the current epoch
        finish cleanly instead of cutting it off (which is what Stop does)."""
        if self._thread is None or not self._thread.isRunning():
            return
        self._thread.request_stop_after(n_epochs)
        if n_epochs <= 0:
            self._append_log("Stopping training...")
        elif n_epochs == 1:
            self._append_log("Will stop after the current epoch finishes.")
        else:
            self._append_log(f"Will stop after {n_epochs} more epochs.")

    @pyqtSlot()
    def runInference(self):
        """Ask the view to push the Inference placeholder page."""
        self.inferenceRequested.emit()

    # ======================================================================
    # Progress plumbing (queued from the training thread)
    # ======================================================================
    @pyqtSlot(dict)
    def _on_progress(self, metrics):
        status = metrics.get("status")
        if status == "error":
            self._append_log(f"Error: {metrics.get('message', 'Unknown error')}")
            self._set_state("error")
            return
        if status == "batch_error":
            self._append_log(
                f"Batch {metrics.get('batch', '?')} error: "
                f"{metrics.get('message', 'Unknown error')}"
            )
            return
        if status in ("completed", "stopped", "paused"):
            self._append_log(metrics.get("message", "Training ended"))
            return

        changed = False
        step = metrics.get("global_step", metrics.get("step"))

        if metrics.get("total_epochs") is not None:
            self._total_epochs = int(metrics["total_epochs"]); changed = True
        if metrics.get("total_steps") is not None:
            self._total_steps = int(metrics["total_steps"]); changed = True
        if metrics.get("epoch") is not None:
            self._epoch = int(metrics["epoch"]); changed = True
        if metrics.get("step") is not None:
            self._step = int(metrics["step"]); changed = True

        if "loss" in metrics:
            self._loss = float(metrics["loss"])
            self._perplexity = self._ppl(self._loss)
            changed = True
            if step is not None:
                self._train_points.append({"x": int(step), "y": self._loss})
                self.pointsChanged.emit()

        if "val_loss" in metrics:
            self._val_loss = float(metrics["val_loss"])
            changed = True
            if step is not None:
                self._val_points.append({"x": int(step), "y": self._val_loss})
                self.pointsChanged.emit()

        if "learning_rate" in metrics:
            self._lr = float(metrics["learning_rate"]); changed = True
        if "speed" in metrics:
            self._speed = float(metrics["speed"]); changed = True
        if "gpu_memory" in metrics:
            self._gpu_memory = str(metrics["gpu_memory"]); changed = True
        if "eta" in metrics:
            self._eta = str(metrics["eta"]); changed = True

        if "message" in metrics:
            self._append_log(str(metrics["message"]))

        if changed:
            self.metricsChanged.emit()

    @pyqtSlot(bool, str)
    def _on_finished(self, success, message):
        if success:
            # "done" ONLY for a run that reached its last epoch. A stopped or
            # paused run also leaves a checkpoint, but calling that "done" is
            # what made the UI claim training had completed.
            outcome = (self._thread.outcome_of_run()[0]
                       if self._thread is not None else "completed")
            self._append_log(message)
            self._set_state("done" if outcome == "completed" else outcome)
            self._persist_outcome(outcome)
            # The run left a checkpoint -> rebuild specs.
            self._specs = self.buildSpecs(self._project_path)
            self.specsChanged.emit()
        else:
            self._append_log(message)
            # A user stop still leaves a checkpoint -> report it as stopped,
            # unless we already flagged an error from a progress event.
            if self._state != "error":
                if self._thread is not None and self._thread.stop_requested:
                    self._set_state("stopped")
                    self._persist_outcome("stopped")
                    self._specs = self.buildSpecs(self._project_path)
                    self.specsChanged.emit()
                else:
                    self._set_state("error")
        # NB: do NOT drop the thread reference here — this handler runs from
        # inside the worker's run(), and freeing a QThread before run() returns
        # aborts the process ("QThread: Destroyed while thread is still
        # running"). jobs.keep_alive releases it on `finished` instead; until then
        # the object stays assigned but reports isRunning() == False, which is
        # all _launch's guard needs.

    def _persist_outcome(self, outcome):
        """Record how the run ended so My Projects stays honest across restarts.

        Without this the only on-disk evidence is "a checkpoint exists", which
        cannot distinguish a finished run from one stopped after one epoch.
        """
        try:
            self._write_config({"training_status": outcome})
        except Exception:
            pass  # a failed status write must never take down the run

    # ======================================================================
    # Export
    # ======================================================================
    @pyqtProperty(bool, notify=exportBusyChanged)
    def exportBusy(self):
        return self._export_busy

    @pyqtProperty(str, notify=exportLogChanged)
    def exportLog(self):
        return self._export_log

    @pyqtSlot(result="QVariantList")
    def exportCheckpoints(self):
        """List checkpoints available to export (path/filename/epoch/step/loss)."""
        if not self._project_path:
            return []
        try:
            from backend import model_exporter
            return model_exporter.get_checkpoints(self._project_path)
        except Exception:
            return []

    @pyqtSlot(result="QVariantList")
    def exportFormats(self):
        """List export formats whose dependencies are satisfied."""
        try:
            from backend import model_exporter
            return [dict(key=k, **v)
                    for k, v in model_exporter.get_available_formats().items()]
        except Exception:
            return []

    @pyqtSlot(str, str)
    @pyqtSlot(str, str, str)
    def startExport(self, checkpoint_path, fmt, output_dir=""):
        """Export a checkpoint off-thread. output_dir defaults to <project>/exports."""
        if self._export_thread is not None and self._export_thread.isRunning():
            return
        if not output_dir:
            output_dir = str(Path(self._project_path) / "exports")
        model_config = self._read_config().get("model_config", {}) or {}
        self._export_log = ""
        self.exportLogChanged.emit()
        self._export_busy = True
        self.exportBusyChanged.emit()

        def work(report):
            from backend import model_exporter
            return model_exporter.export(
                checkpoint_path, output_dir, fmt, model_config,
                progress_callback=report,
            )

        self._export_thread = run_job(
            self, work, self._on_export_done, on_progress=self._on_export_log)

    def _on_export_log(self, msg):
        self._export_log += (str(msg) + "\n")
        self.exportLogChanged.emit()

    def _on_export_done(self, ok, message, result):
        self._export_busy = False
        self.exportBusyChanged.emit()
        msg = result if ok else message
        self._on_export_log(("Saved to: " + msg) if ok else ("Error: " + msg))
        self.exportFinished.emit(ok, msg)
        # NB: the thread reference is released on `finished` (see jobs.py's
        # keep_alive), never here — this handler runs from inside the
        # worker's run().

    # ======================================================================
    # Helpers
    # ======================================================================
    def _read_config(self):
        if not self._project_path:
            return {}
        return Project(self._project_path).read_config()

    def _write_config(self, updates):
        """Merge `updates` into the project's config.json (same shape as
        NewProjectVM._write_config, so per-step saves and run outcomes agree)."""
        if not self._project_path:
            return
        Project(self._project_path).update_config(updates)

    def _latest_checkpoint(self):
        if not self._project_path:
            return None
        ckpt = Project(self._project_path).latest_checkpoint()
        return str(ckpt) if ckpt else None

    def _append_log(self, msg):
        self._logs += (str(msg) + "\n")
        self.logsChanged.emit()
