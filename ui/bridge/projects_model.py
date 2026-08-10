"""ProjectsModel — a QAbstractListModel listing REAL projects from the existing
ProjectManager. Roles: name, summary, path, stage. Registered as "projectsModel".

The summary line is **stage-aware**, built from config.json + Project.workflow_state:
  * finished (a checkpoint exists)  -> "120M · WikiText-2 · AdamW · Finished (6 epochs)"
  * configured but untrained        -> "120M · WikiText-2 · AdamW · Ready to train"
  * mid-setup                       -> "WikiText-2 · Setup 3/7"
Model size comes from estimates.estimate_model_size (pure math, no torch).

ALL logic lives here so it is unit-testable headless; QML only binds.
"""

from PyQt6.QtCore import QAbstractListModel, QModelIndex, Qt, pyqtSlot, pyqtSignal

from backend.project_manager import ProjectManager
from backend.project import Project, run_outcome
from ui.bridge import wizard_steps


# Friendly dataset labels (mirrors the backend catalog for the common datasets;
# falls back to the raw key). Kept local so the model needs no DatasetManager
# instance (which would touch the real cache dir).
_DATASET_NAMES = {
    "wikitext-2": "WikiText-2",
    "wikitext-103": "WikiText-103",
    "tiny_shakespeare": "Tiny Shakespeare",
    "alpaca": "Alpaca",
    "dolly": "Databricks Dolly",
    "oasst": "OpenAssistant Conversations",
    "openwebtext": "OpenWebText",
}

_OPTIMIZER_NAMES = {
    "adamw": "AdamW", "adam": "Adam", "sgd": "SGD", "adagrad": "Adagrad",
}


def _pretty_dataset(key: str) -> str:
    if not key:
        return ""
    return _DATASET_NAMES.get(key, key)


def _pretty_optimizer(opt) -> str:
    if not opt:
        return ""
    return _OPTIMIZER_NAMES.get(str(opt).lower(), str(opt))


def _size_label(model_config: dict) -> str:
    """Parameter count as e.g. '120M' / '1.3B' via pure-math estimation."""
    try:
        from backend import estimates
        return estimates.format_param_count(model_config)
    except Exception:
        return ""


def _last_edited(path: str) -> float:
    """When the project was last touched, as a POSIX timestamp (0 if unknown).

    Uses config.json — every wizard step and every run outcome rewrites it, so
    it tracks real edits. Falls back to the newest checkpoint, then the folder.
    """
    from pathlib import Path

    newest = 0.0
    try:
        p = Path(path)
        candidates = [p / "config.json", p]
        candidates += list((p / "checkpoints").glob("*.pth"))
        for c in candidates:
            try:
                newest = max(newest, c.stat().st_mtime)
            except OSError:
                continue
    except Exception:
        return 0.0
    return newest


def _edited_label(mtime: float) -> str:
    """A timestamp as a short human phrase ('4 minutes ago', '12 Jul 2026')."""
    if not mtime:
        return ""
    from datetime import datetime

    now = datetime.now()
    then = datetime.fromtimestamp(mtime)
    secs = (now - then).total_seconds()
    if secs < 60:
        return "just now"
    if secs < 3600:
        n = int(secs // 60)
        return f"{n} minute{'s' if n != 1 else ''} ago"
    if secs < 86400:
        n = int(secs // 3600)
        return f"{n} hour{'s' if n != 1 else ''} ago"
    if secs < 7 * 86400:
        n = int(secs // 86400)
        return f"{n} day{'s' if n != 1 else ''} ago"
    return then.strftime("%d %b %Y")


def _total_steps(mode: str) -> int:
    """Total wizard steps for the branch (7 scratch / 6 finetune), from the
    shared wizard_steps table. Unset/unknown mode reads as scratch, matching
    the wizard's own step list before "finetune" is committed."""
    return len(wizard_steps.step_ids(mode if mode == "finetune" else "scratch"))


def _completed_steps(mode: str, state: dict) -> int:
    """How many wizard steps are done, from workflow flags (read via the
    shared wizard_steps table) + committed mode. "Name"/"Build type" depend
    on facts this model already has (the folder exists; build_mode is set),
    not the state dict, so they're counted directly rather than through the
    table's done() stub for those two ids.
    """
    done = 1  # Name (the project folder exists)
    if mode in ("scratch", "finetune"):
        done += 1  # Build type
    if wizard_steps.is_done("dataset", state):
        done += 1
    if wizard_steps.is_done("preprocess", state):
        done += 1
    if mode == "scratch":
        if wizard_steps.is_done("tokenizer", state):
            done += 1
        if wizard_steps.is_done("architecture", state):
            done += 1
    elif mode == "finetune":
        # The "Pick pretrained model" step writes model_config.
        if wizard_steps.is_done("model", state):
            done += 1
    if wizard_steps.is_done("hyperparameters", state):
        done += 1
    return done


class ProjectsModel(QAbstractListModel):
    NameRole = Qt.ItemDataRole.UserRole + 1
    SummaryRole = Qt.ItemDataRole.UserRole + 2
    PathRole = Qt.ItemDataRole.UserRole + 3
    StageRole = Qt.ItemDataRole.UserRole + 4
    EditedRole = Qt.ItemDataRole.UserRole + 5      # human label, e.g. "2 hours ago"

    errorChanged = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._controller = ProjectManager()
        self._rows: list[dict] = []
        self.refresh()

    # --- QAbstractListModel API -------------------------------------------
    def rowCount(self, parent=QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._rows)

    def data(self, index: QModelIndex, role: int):
        if not index.isValid() or not (0 <= index.row() < len(self._rows)):
            return None
        row = self._rows[index.row()]
        if role == self.NameRole:
            return row["name"]
        if role == self.SummaryRole:
            return row["summary"]
        if role == self.PathRole:
            return row["path"]
        if role == self.StageRole:
            return row["stage"]
        if role == self.EditedRole:
            return row["edited"]
        return None

    def roleNames(self):
        return {
            self.NameRole: b"name",
            self.SummaryRole: b"summary",
            self.PathRole: b"path",
            self.StageRole: b"stage",
            self.EditedRole: b"edited",
        }

    # --- Data loading ------------------------------------------------------
    @pyqtSlot()
    def refresh(self):
        """Reload the project list + rebuild every stage-aware summary."""
        self.beginResetModel()
        self._rows = []
        try:
            projects = self._controller.list_projects() or {}
        except Exception:
            projects = {}
        for name in projects:
            path = projects[name]
            cfg = self._read_config(path)
            state = self._workflow_state(path)
            mtime = _last_edited(path)
            self._rows.append({
                "name": name,
                "path": path,
                "summary": self._build_summary(cfg, state),
                "stage": self._stage(state),
                "edited": _edited_label(mtime),
                "_mtime": mtime,
            })
        # Most recently touched first — the project you were just working on is
        # the one you want at the top. Name is the tiebreak for never-saved rows.
        self._rows.sort(key=lambda r: (-r["_mtime"], r["name"].lower()))
        self.endResetModel()

    # --- Row actions (called from QML) ------------------------------------
    @pyqtSlot(str, result=bool)
    def deleteProject(self, name: str) -> bool:
        """Delete a project (folder + registry) then refresh. Confirmation is
        handled by the QML popup before this is called."""
        try:
            ok = bool(self._controller.delete_project(name, confirm=True))
        except Exception as e:
            self.errorChanged.emit(str(e))
            return False
        self.refresh()
        return ok

    @pyqtSlot(str, str, result=bool)
    def renameProject(self, old_name: str, new_name: str) -> bool:
        """Rename a project via the controller then refresh."""
        try:
            self._controller.rename_project(old_name, new_name)
        except Exception as e:
            self.errorChanged.emit(str(e))
            return False
        self.refresh()
        return True

    @pyqtSlot(str, result="QVariantMap")
    def projectProperties(self, path: str):
        """Read-only spec sheet for the Properties popup. Missing fields read
        'not set yet'. Never raises."""
        NA = "not set yet"
        cfg = self._read_config(path)
        state = self._workflow_state(path)
        from pathlib import Path as _P

        mc = cfg.get("model_config") or {}
        hp = cfg.get("hyperparameters") or {}
        tok = cfg.get("tokenizer") or {}

        # Tokenizer label
        if tok:
            tok_label = tok.get("model_name") or tok.get("type") or tok.get("source") or "custom"
        else:
            tok_label = NA

        # Hyperparameters compact line
        if hp:
            opt = _pretty_optimizer(hp.get("optimizer", "")) or "?"
            lr = hp.get("learning_rate", "?")
            bs = hp.get("batch_size", "?")
            ep = hp.get("num_epochs", "?")
            hp_label = f"{opt} · lr {lr} · batch {bs} · {ep} epochs"
        else:
            hp_label = NA

        # Checkpoint count
        try:
            ckpts = len(Project(path).all_checkpoints())
        except Exception:
            ckpts = 0

        return {
            "name": cfg.get("project_name") or (_P(path).name if path else ""),
            "created": cfg.get("created", NA) or NA,
            "dataset": _pretty_dataset(cfg.get("dataset_name", "")) or NA,
            "tokenizer": tok_label,
            "model": (mc.get("type") or cfg.get("model_type") or NA),
            "params": _size_label(mc) or NA,
            "hyperparams": hp_label,
            "checkpoints": str(ckpts),
            "status": self._stage(state).capitalize(),
        }

    # --- Helpers -----------------------------------------------------------
    def _read_config(self, path: str) -> dict:
        return Project(path).read_config()

    def _workflow_state(self, path: str) -> dict:
        try:
            return Project(path).workflow_state()
        except Exception:
            return {}

    @staticmethod
    def _stage(state: dict) -> str:
        outcome = run_outcome(state)
        if outcome != "none":
            return "finished" if outcome == "completed" else "stopped"
        if state.get("hyperparameters_set"):
            return "ready"
        return "setup"

    def _build_summary(self, cfg: dict, state: dict) -> str:
        mode = cfg.get("build_mode", "")
        dataset = _pretty_dataset(cfg.get("dataset_name", ""))
        mc = cfg.get("model_config") or {}
        hp = cfg.get("hyperparameters") or {}
        size = _size_label(mc)
        opt = _pretty_optimizer(hp.get("optimizer", ""))

        outcome = run_outcome(state)
        if outcome != "none":
            head = [p for p in (size, dataset, opt) if p]
            planned = hp.get("num_epochs")
            done = state.get("epochs_completed") or 0
            if outcome == "completed":
                return " · ".join(head + [f"Finished ({planned or done} epochs)"])
            # Interrupted: report epochs ACTUALLY finished against the plan.
            # Reporting `planned` here is what showed "3/3" for a run stopped
            # during epoch 1.
            tail = f"Stopped ({done}/{planned} epochs)" if planned \
                else f"Stopped ({done} epochs)"
            return " · ".join(head + [tail])

        if state.get("hyperparameters_set"):
            head = [p for p in (size, dataset, opt) if p]
            return " · ".join(head + ["Ready to train"])

        # Mid-setup
        k = _completed_steps(mode, state)
        total = _total_steps(mode)
        head = [dataset] if dataset else []
        return " · ".join(head + [f"Setup {k}/{total}"])
