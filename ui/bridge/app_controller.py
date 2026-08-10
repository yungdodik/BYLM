"""AppController — top-level ViewModel. Exposes the app version string and
nav helper hooks to QML. Registered as context property "appController".
"""

import random
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtProperty, pyqtSlot, pyqtSignal

from backend.project_manager import ProjectManager
from backend.project import Project


class AppController(QObject):
    versionChanged = pyqtSignal()
    # Emitted when a project should be opened on its Dashboard. main.qml holds
    # the StackView, so nav lives in QML: it listens for this and pushes
    # Dashboard.qml with the project path. Decouples Python logic from the view.
    openProjectRequested = pyqtSignal(str)
    # Emitted when a half-configured project should resume in the wizard.
    # main.qml pushes NewProject.qml with resumePath set to this path.
    resumeProjectRequested = pyqtSignal(str)
    currentProjectChanged = pyqtSignal()

    def __init__(self, version: str = "0.0.0", parent=None):
        super().__init__(parent)
        self._version = version
        self._current_project_path = ""
        self._project = ProjectManager()

    @pyqtProperty(str, notify=versionChanged)
    def version(self) -> str:
        """config.VERSION, shown bottom-right on Home."""
        return self._version

    # --- Home greeting -----------------------------------------------------
    def _recent_project_name(self) -> str:
        """Name of the most recently touched project, or "" if none exist.

        Picks the project directory with the newest modification time so the
        greeting can nudge the user back to what they last worked on.
        """
        try:
            projects = self._project.list_projects() or {}
        except Exception:
            return ""
        best_name, best_mtime = "", -1.0
        for name, path in projects.items():
            try:
                mtime = Path(path).stat().st_mtime
            except Exception:
                continue
            if mtime > best_mtime:
                best_name, best_mtime = name, mtime
        return best_name

    @pyqtSlot(result=str)
    def greeting(self) -> str:
        """A fresh, Claude-style opening line for Home. Mixes a time-of-day
        greeting, generic prompts, and (if one exists) a nudge toward the most
        recent project. Called once when Home loads, so it varies per visit."""
        hour = datetime.now().hour
        if hour < 12:
            tod = "Good morning."
        elif hour < 18:
            tod = "Good afternoon."
        elif hour < 22:
            tod = "Good evening."
        else:
            tod = "Working late?"

        pool = [
            tod,
            "What are you building today?",
            "What are you up to today?",
            "Ready to make a language model?",
            "Let's build something.",
            "What will you teach a model today?",
        ]
        recent = self._recent_project_name()
        if recent:
            pool += [
                f"“{recent}” is waiting for you.",
                f"Pick up where you left off with “{recent}”.",
                f"Ready to train “{recent}”?",
            ]
        return random.choice(pool)

    @version.setter
    def version(self, value: str):
        if value != self._version:
            self._version = value
            self.versionChanged.emit()

    # --- Nav helpers -------------------------------------------------------
    # StackView navigation currently lives in QML (StackView.view.push/pop).
    # These slots exist for logic that must run in Python before/after a nav
    # (e.g. deciding whether a project resumes into the wizard or Dashboard).
    @pyqtProperty(str, notify=currentProjectChanged)
    def currentProjectPath(self) -> str:
        """Path of the most recently opened project (for the Dashboard)."""
        return self._current_project_path

    @pyqtSlot(str)
    def openProject(self, path: str):
        """Open a project's Dashboard. Stores the path and asks QML to push
        Dashboard.qml (the wizard's Finish and My Projects both call this)."""
        self._current_project_path = path or ""
        self.currentProjectChanged.emit()
        self.openProjectRequested.emit(self._current_project_path)

    @pyqtSlot(str, result=str)
    def launchProject(self, path: str) -> str:
        """Launch (row click / Launch menu). If the project is fully configured
        (workflow shows hyperparameters_set) open its Dashboard; otherwise resume
        the wizard at the first incomplete step. Returns the chosen target
        ("dashboard" | "wizard") so the decision is unit-testable headless."""
        try:
            state = Project(path).workflow_state() if path else {}
        except Exception:
            state = {}
        if state.get("hyperparameters_set"):
            self.openProject(path)
            return "dashboard"
        self._current_project_path = path or ""
        self.currentProjectChanged.emit()
        self.resumeProjectRequested.emit(self._current_project_path)
        return "wizard"
