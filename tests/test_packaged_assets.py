"""Every asset the QML references must be on disk AND listed in BYLM.spec.

A missing Image source is silent in QML: the packaged app just shows blank
space where an icon should be, which is exactly how v0.9.7 shipped (icons/ was
never bundled). These two asserts fail loudly instead.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _referenced_icons():
    """{'plus.png', ...} — every icons/<file> named in a .qml file."""
    names = set()
    for qml in ROOT.joinpath("ui").rglob("*.qml"):
        for line in qml.read_text(encoding="utf-8").splitlines():
            if line.lstrip().startswith("//"):   # doc comments name example icons
                continue
            names.update(re.findall(r"icons/([\w.-]+\.\w+)", line))
    return names


def test_every_referenced_icon_exists():
    missing = {n for n in _referenced_icons() if not (ROOT / "icons" / n).is_file()}
    assert not missing, f"QML references icons that don't exist: {sorted(missing)}"


def test_spec_bundles_the_icons_folder():
    spec = ROOT.joinpath("BYLM.spec").read_text(encoding="utf-8")
    assert "icon_datas" in spec.split("datas=(")[1], "BYLM.spec datas= must include icon_datas"
