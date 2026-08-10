"""
The shipped code must never import a module BYLM.spec excludes.

An exclude is invisible until someone runs the .exe: the pytest suite runs in
the dev environment where cv2/sklearn/nltk are all installed and importable, so
a new `import sklearn` in backend/ passes every test and then crashes for the
user with ModuleNotFoundError. This is the one check that catches it without a
4 GB rebuild.

If a shipped module genuinely needs one of these, the fix is to drop it from
the excludes list (and accept the megabytes), never to weaken this test.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# What actually goes into the bundle. tests/ and tools/ are dev-only (pytest is
# itself an exclude, and tools/compat_scan.py is not shipped).
SHIPPED = ('backend', 'ui')
SHIPPED_FILES = ('main.py', 'config.py')


def _spec_excludes():
    """The excludes list, read from BYLM.spec itself so the two can't drift."""
    tree = ast.parse((ROOT / 'BYLM.spec').read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == 'excludes' and isinstance(kw.value, ast.List):
                    return {e.value for e in kw.value.elts
                            if isinstance(e, ast.Constant)}
    raise AssertionError("No excludes=[...] found in BYLM.spec")


def _shipped_files():
    for d in SHIPPED:
        yield from (ROOT / d).rglob('*.py')
    for f in SHIPPED_FILES:
        yield ROOT / f


def _top_level_imports(path):
    """Every root package name this file imports, at any nesting depth —
    a deferred `import cv2` inside a function fails just as hard at runtime."""
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name.split('.')[0]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module.split('.')[0]


def test_shipped_code_imports_nothing_the_build_excludes():
    excluded = _spec_excludes()
    offenders = []
    for path in _shipped_files():
        for mod in _top_level_imports(path):
            if mod in excluded:
                offenders.append(f"{path.relative_to(ROOT)} imports {mod!r}")
    assert not offenders, (
        "BYLM.spec excludes these from the build, so they will be missing in "
        "the .exe:\n  " + "\n  ".join(sorted(offenders)))


def test_the_excludes_list_is_actually_populated():
    """Guards the parser above: an excludes= that silently read as empty would
    make the real test pass for the wrong reason."""
    excluded = _spec_excludes()
    assert {'cv2', 'sklearn', 'nltk', 'spacy', 'tkinter'} <= excluded


if __name__ == '__main__':
    test_shipped_code_imports_nothing_the_build_excludes()
    test_the_excludes_list_is_actually_populated()
    print("ok")
