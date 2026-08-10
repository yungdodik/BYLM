"""Headless QML checks (offscreen). Proves the QML tree loads clean:

  1. ui/main.qml loads via QQmlApplicationEngine -> >=1 root object, 0 QML
     warnings/errors emitted during load.
  2. Projects.qml / Settings.qml / Inference.qml compile + instantiate with no
     component errors, given the bridge context properties.

Run:  QT_QPA_PLATFORM=offscreen py -3.13 -m pytest tests/test_qml_headless.py -v
"""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt6.QtGui import QGuiApplication  # noqa: E402
from PyQt6.QtCore import (  # noqa: E402
    QCoreApplication, QUrl, qInstallMessageHandler, QtMsgType,
)
from PyQt6.QtQml import QQmlComponent  # noqa: E402
from PyQt6.QtQuick import QQuickItem  # noqa: E402,F401  (enables item* casts)


@pytest.fixture(scope="session")
def app():
    inst = QCoreApplication.instance() or QGuiApplication.instance()
    if inst is None:
        inst = QGuiApplication(sys.argv[:1])
    return inst


def test_main_qml_loads_clean(app):
    import main as bylm_main

    msgs = []
    # Environment noise from the offscreen platform (not QML): Qt6 ships no
    # fonts, so QFontDatabase warns regardless of our QML. Filter it out.
    _NOISE = ("QFontDatabase", "Cannot find font")

    def handler(mode, ctx, message):
        if any(n in message for n in _NOISE):
            return
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg,
                    QtMsgType.QtFatalMsg):
            msgs.append(message)

    old = qInstallMessageHandler(handler)
    try:
        engine, _vms = bylm_main.build_engine(app)
        roots = engine.rootObjects()
    finally:
        qInstallMessageHandler(old)

    assert len(roots) >= 1, "main.qml produced no root object"
    assert msgs == [], f"QML emitted messages during load: {msgs}"


# Environment noise from the offscreen platform (not QML): Qt6 ships no
# fonts, so QFontDatabase warns regardless of our QML.
_NOISE = ("QFontDatabase", "Cannot find font")


def _create_and_capture_warnings(engine, url):
    """Instantiate `url` and return (obj, compile_errors, runtime_warnings).

    comp.errors() only ever reports COMPILE-time problems (bad syntax, a
    missing import) — a binding that references a property which doesn't
    exist evaluates to `undefined` at CREATE time instead and is silent
    unless something is listening for it, exactly like test_main_qml_loads_
    clean does for main.qml. Every wizard step needs the same net, or a
    typo'd binding inside one ships unnoticed (which is the whole reason
    this file exists).
    """
    msgs = []

    def handler(mode, ctx, message):
        if any(n in message for n in _NOISE):
            return
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg,
                    QtMsgType.QtFatalMsg):
            msgs.append(message)

    comp = QQmlComponent(engine, url)
    old = qInstallMessageHandler(handler)
    try:
        obj = comp.create(engine.rootContext())
        QCoreApplication.processEvents()   # let Repeater delegates bind too
    finally:
        qInstallMessageHandler(old)
    errors = [e.toString() for e in comp.errors()]
    return obj, errors, msgs


def _walk(item):
    """Visual-tree descendants. Repeater delegates are NOT in the QObject tree,
    so findChildren() misses them — childItems() is the one that sees them."""
    for child in item.childItems():
        yield child
        yield from _walk(child)


def _buttons(item):
    return [c for c in _walk(item) if "Button" in c.metaObject().className()]


def test_navigation_actually_works(app):
    """Loading clean is not enough: clicking must really push/pop.

    `StackView.view` is an attached property that exists ONLY on a page's ROOT
    item; referenced from a nested Button/Connections/NavHeader it is null.
    That loads without any warning and only fails on click — hence this test.
    """
    import main as bylm_main

    engine, _vms = bylm_main.build_engine(app)
    window = engine.rootObjects()[0]
    QCoreApplication.processEvents()  # let Repeater build its delegates
    stack = next(c for c in window.findChildren(object)
                 if c.metaObject().className().startswith("StackView"))

    assert stack.property("depth") == 1, "expected Home as initial item"
    home_buttons = _buttons(stack.property("currentItem"))
    assert len(home_buttons) == 4, \
        f"Home: gear + 3 cards expected, got {len(home_buttons)}"

    for i, b in enumerate(home_buttons):
        b.clicked.emit()
        QCoreApplication.processEvents()
        assert stack.property("depth") == 2, (
            f"Home button #{i} pushed nothing — StackView.view is null"
        )

        # The page we landed on must be able to get back (NavHeader -> pop).
        page = stack.property("currentItem")
        back = [x for x in _buttons(page) if "Home" in (x.property("text") or "")]
        assert back, f"page from Home button #{i} has no Home button"
        back[0].clicked.emit()
        QCoreApplication.processEvents()
        assert stack.property("depth") == 1, (
            f"page from Home button #{i} could not pop — StackView.view is null"
        )


@pytest.mark.parametrize("page", ["Projects.qml", "Settings.qml", "Inference.qml"])
def test_page_instantiates_clean(app, page):
    import main as bylm_main

    engine, _vms = bylm_main.build_engine(app)
    comp = QQmlComponent(engine, QUrl.fromLocalFile(str(ROOT / "ui" / "pages" / page)))
    obj = comp.create(engine.rootContext())
    errors = [e.toString() for e in comp.errors()]
    assert not errors, f"{page} errors: {errors}"
    assert obj is not None, f"{page} failed to instantiate"


def test_every_dropdown_is_the_widened_one():
    """The Basic style sizes a ComboBox popup to the control, so a fixed-width
    combo elides every longer entry to "…" in the list you pick from — the whole
    point of opening it. `components/AppComboBox.qml` widens the popup, and every
    combo in the app must be one.

    Checked in the source, not at runtime: the offscreen platform ships no fonts,
    so measuring the rendered popup there proves nothing (it happily passes with
    a plain ComboBox).
    """
    widened = (ROOT / "ui" / "components" / "AppComboBox.qml").read_text(encoding="utf-8")
    assert "implicitContentWidthPolicy: ComboBox.WidestText" in widened
    assert "popup.width:" in widened

    offenders = []
    for path in (ROOT / "ui").rglob("*.qml"):
        if path.name == "AppComboBox.qml":
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("ComboBox {"):
                offenders.append(f"{path.relative_to(ROOT)}:{i}")
    assert not offenders, (
        "plain ComboBox (its dropdown will elide long entries) at: "
        + ", ".join(offenders))


# Every wizard step, plus the shared components they pull in. The steps sit
# behind several clicks, so without this a broken one (bad relative import,
# typo in a binding) ships unnoticed.
@pytest.mark.parametrize("rel", [
    "pages/wizard/NameStep.qml",
    "pages/wizard/BranchStep.qml",
    "pages/wizard/DatasetStep.qml",
    "pages/wizard/PreprocessStep.qml",
    "pages/wizard/TokenizerStep.qml",
    "pages/wizard/ArchitectureStep.qml",
    "pages/wizard/ModelStep.qml",
    "pages/wizard/HyperparametersStep.qml",
    "components/PreviewPane.qml",
    "components/InfoButton.qml",
    # Not a wizard step, but the same trap: the Dashboard's buttons swap by
    # training state, so a typo in one of them only shows up after a run.
    "pages/Dashboard.qml",
])
def test_wizard_component_instantiates_clean(app, rel):
    import main as bylm_main

    engine, _vms = bylm_main.build_engine(app)
    # QUrl.fromLocalFile, NOT str(): a Windows path keeps its backslashes and
    # relative imports like "../../components" then fail to resolve.
    obj, errors, warnings = _create_and_capture_warnings(
        engine, QUrl.fromLocalFile(str(ROOT / "ui" / rel)))
    assert not errors, f"{rel} errors: {errors}"
    assert obj is not None, f"{rel} failed to instantiate"
    assert not warnings, f"{rel} emitted warnings on create: {warnings}"


def test_dataset_step_has_three_sources(app):
    """DatasetStep.qml's third `sourceToggle` entry (spec §5.1) — catches a
    dropped/renamed "My own dataset" button that a clean QML load wouldn't."""
    import main as bylm_main

    engine, _vms = bylm_main.build_engine(app)
    obj, errors, warnings = _create_and_capture_warnings(
        engine, QUrl.fromLocalFile(str(ROOT / "ui" / "pages" / "wizard" / "DatasetStep.qml")))
    assert not errors, f"DatasetStep.qml errors: {errors}"
    assert not warnings, f"DatasetStep.qml emitted warnings on create: {warnings}"

    source_toggle = obj.findChild(QQuickItem, "sourceToggle")
    assert source_toggle is not None, "sourceToggle Row not found"
    # "Button_" prefix, not a loose "Button" substring: InfoButton (a plain
    # Item) also lives in this Row and its class name contains "Button" too.
    buttons = [c for c in _walk(source_toggle)
               if c.metaObject().className().startswith("Button_")]
    labels = [b.property("text") for b in buttons]
    assert "My own dataset" in labels, f"no 'My own dataset' source button, got {labels}"
    assert len(buttons) == 3, f"expected 3 source buttons, got {labels}"


def test_preprocess_step_lists_options_in_pipeline_order(app):
    """PreprocessStep.qml's Advanced list must render in
    newProjectVM.preprocessOptions() order — that order IS pipeline order
    (spec §6.1); rendering it any other way re-creates the ordering bug the
    fix exists to kill."""
    import main as bylm_main

    engine, vms = bylm_main.build_engine(app)
    obj, errors, warnings = _create_and_capture_warnings(
        engine, QUrl.fromLocalFile(str(ROOT / "ui" / "pages" / "wizard" / "PreprocessStep.qml")))
    assert not errors, f"PreprocessStep.qml errors: {errors}"
    assert not warnings, f"PreprocessStep.qml emitted warnings on create: {warnings}"

    expected = [o["name"] for o in vms["newProjectVM"].preprocessOptions()]
    assert expected, "preprocessOptions() returned nothing"

    assert obj.findChild(QQuickItem, "optRepeater") is not None, "optRepeater not found"
    # Force the Advanced list open (collapsed by default) so its delegates
    # actually exist to walk. Repeater delegates aren't children of the
    # Repeater itself (see _walk's docstring) — walk the whole page instead.
    obj.setProperty("advancedOpen", True)
    QCoreApplication.processEvents()
    checkboxes = [c for c in _walk(obj) if "CheckBox" in c.metaObject().className()]
    assert len(checkboxes) == len(expected), (
        f"expected {len(expected)} option rows, found {len(checkboxes)}")
    # AppCheckBox.text is the row's own label — order must match declaration.
    rendered = [c.property("text") for c in checkboxes]
    expected_labels = [o["label"] for o in vms["newProjectVM"].preprocessOptions()]
    assert rendered == expected_labels, f"rendered {rendered} != pipeline order {expected_labels}"


def test_wizard_loader_resolves_every_step(app):
    """NewProject.qml's Loader takes its file from newProjectVM.stepQmlFile().
    The steps above are instantiated directly, so a wrong or missing filename
    there would render a blank wizard with every test still green.
    """
    import main as bylm_main
    from ui.bridge import wizard_steps

    engine, vms = bylm_main.build_engine(app)
    comp = QQmlComponent(
        engine, QUrl.fromLocalFile(str(ROOT / "ui" / "pages" / "NewProject.qml")))
    obj = comp.create(engine.rootContext())
    errors = [e.toString() for e in comp.errors()]
    assert not errors, f"NewProject.qml errors: {errors}"
    assert obj is not None, "NewProject.qml failed to instantiate"

    vm = vms["newProjectVM"]
    for mode in ("scratch", "finetune"):
        for sid in wizard_steps.step_ids(mode):
            rel = vm.stepQmlFile(sid)
            assert rel, f"step {sid!r} has no QML file"
            assert (ROOT / "ui" / "pages" / rel).exists(), \
                f"step {sid!r} points at a missing file: {rel}"


def test_every_vm_member_qml_binds_to_actually_exists():
    """Every `newProjectVM.<name>` in the QML resolves on NewProjectVM.

    The load tests above cannot catch this. A binding to a property the VM
    does not have is not a compile error and not a runtime warning either —
    Qt evaluates an unknown member on a context object to `undefined` and
    says nothing, so a typo renders an empty label and every other test in
    this file still passes. Verified: injecting `datasetSummaryTYPO` into
    DatasetStep.qml left all of them green.

    Comments are stripped first — ArchitectureStep.qml's header mentions
    `newProjectVM.arch*` in prose, which is not a binding.
    """
    import re
    from ui.bridge.new_project_vm import NewProjectVM

    missing = {}
    for qml in (ROOT / "ui").rglob("*.qml"):
        source = qml.read_text(encoding="utf-8")
        source = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
        source = re.sub(r"//[^\n]*", "", source)
        for name in set(re.findall(r"newProjectVM\.([A-Za-z_]\w*)", source)):
            if not hasattr(NewProjectVM, name):
                missing.setdefault(name, []).append(qml.name)

    assert not missing, f"QML binds to VM members that don't exist: {missing}"
