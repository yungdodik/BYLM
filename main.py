# BYLM - Build Your Language Model
# Copyright (C) 2026  Hlib Oshchepkov
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
BYLM - Build Your Language Model
Desktop application for training and fine-tuning language models locally.

QML (Qt Quick) UI on top of the existing backend.

Usage:
    py -3.13 main.py            # Start the GUI application
"""

import os
import sys
from pathlib import Path

# QtQuick.Controls MUST use the Basic style (fully restyleable). Set BEFORE any
# Qt Quick engine is created, or the platform default style is locked in.
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import USER_DATA_DIR, VERSION, APP_FONT


def initialize_app():
    """Initialize application and create necessary directories."""
    print(f"BYLM v{VERSION} - Initializing...")

    # Verify all directories exist
    required_dirs = [
        USER_DATA_DIR,
        USER_DATA_DIR / 'projects',
        USER_DATA_DIR / 'datasets_cache'
    ]

    for dir_path in required_dirs:
        dir_path.mkdir(parents=True, exist_ok=True)

    print(f"Data directory: {USER_DATA_DIR}")
    return True


def build_engine(app):
    """Create the QQmlApplicationEngine, instantiate the bridge ViewModels,
    expose them to QML via context properties, and load ui/main.qml.

    Factored out of launch_gui() so a headless checker can load the QML tree
    without entering the event loop. Returns (engine, viewmodels) where the
    ViewModels are kept alive by the caller (QML holds no Python reference).
    """
    from PyQt6.QtQml import QQmlApplicationEngine

    from ui.bridge.app_controller import AppController
    from ui.bridge.projects_model import ProjectsModel
    from ui.bridge.new_project_vm import NewProjectVM
    from ui.bridge.training_vm import TrainingVM
    from ui.bridge.inference_vm import InferenceVM
    from ui.bridge.settings_vm import SettingsVM
    from ui.bridge.theme_vm import ThemeVM
    from ui.bridge.download_bus import DownloadBus
    from ui.bridge.model_search_vm import ModelSearchVM
    from ui.bridge.dataset_search_vm import DatasetSearchVM

    engine = QQmlApplicationEngine()

    # Let QML resolve `import ui` (the Theme singleton via ui/qmldir) by adding
    # the directory that CONTAINS the `ui` module folder to the import path.
    engine.addImportPath(str(PROJECT_ROOT))

    # Instantiate ViewModels (parented to app so they outlive this function).
    viewmodels = {
        # themeController first: Theme.qml (the design-token singleton every page
        # reads) binds its colors to it, so it must exist as a context property
        # before the QML tree loads.
        "themeController": ThemeVM(parent=app),
        "appController": AppController(version=VERSION, parent=app),
        "projectsModel": ProjectsModel(parent=app),
        "newProjectVM": NewProjectVM(parent=app),
        "trainingVM": TrainingVM(parent=app),
        "inferenceVM": InferenceVM(parent=app),
        "settingsVM": SettingsVM(parent=app),
        # Independent HF Hub model-search browser for the Inference page — its
        # own instance (no pinned models), so browsing here never disturbs a
        # half-finished New Project wizard search, and vice versa.
        # for_training=False: running a model only has to load it, so this page
        # offers ones the fine-tune path refuses (Mamba, encoders).
        "modelSearch": ModelSearchVM(parent=app, for_training=False),
        # The dataset-side twin: browse the Hub for something to train ON,
        # alongside the wizard's hand-picked starter catalog.
        "datasetSearch": DatasetSearchVM(parent=app),
        # install() patches tqdm so every huggingface download anywhere in the
        # app feeds the bottom progress strip — no per-call wiring.
        "downloads": DownloadBus(parent=app).install(),
    }
    # The wizard's ModelSearchVM: a DIFFERENT instance from "modelSearch" above,
    # pinned to the built-in starter models and owned by NewProjectVM.
    # ModelStep.qml binds to it directly.
    viewmodels["wizardModelSearch"] = viewmodels["newProjectVM"]._model_search

    ctx = engine.rootContext()
    for name, vm in viewmodels.items():
        ctx.setContextProperty(name, vm)

    engine.load(str(PROJECT_ROOT / "ui" / "main.qml"))
    return engine, viewmodels


def launch_gui():
    """Launch the QML GUI application."""
    try:
        from PyQt6.QtGui import QGuiApplication, QFont

        app = QGuiApplication(sys.argv)
        app.setApplicationName("BYLM")
        app.setApplicationVersion(VERSION)
        app.setOrganizationName("BYLM")
        # App-wide UI font (config.APP_FONT). Qt substitutes a default if the
        # family is missing, so a bad name degrades gracefully rather than crashing.
        app.setFont(QFont(APP_FONT))

        engine, viewmodels = build_engine(app)

        # Closing the window used to leave a download running in the background
        # — the worker thread has no idea the UI is gone. Cancel it and give the
        # thread a moment to unwind, so the process actually exits.
        def stop_downloads():
            if viewmodels["downloads"].cancel():
                for vm in viewmodels.values():
                    for thread in list(getattr(vm, "_threads", ())):
                        thread.wait(3000)

        app.aboutToQuit.connect(stop_downloads)

        if not engine.rootObjects():
            print("Failed to load QML: no root objects (see errors above).")
            sys.exit(1)

        sys.exit(app.exec())

    except ImportError as e:
        print(f"PyQt6 not available: {e}")
        print("Install with: pip install PyQt6")
        sys.exit(1)
    except Exception as e:
        print(f"Failed to launch GUI: {e}")
        sys.exit(1)


def main():
    """Main entry point for BYLM application."""
    if not initialize_app():
        return 1

    print("\n" + "=" * 60)
    print("BYLM - Launching GUI")
    print("=" * 60)
    print("\nStarting PyQt6 interface...")
    print("Close the window to exit.")
    print("=" * 60 + "\n")

    # Launch GUI
    launch_gui()

    return 0


if __name__ == '__main__':
    sys.exit(main())
