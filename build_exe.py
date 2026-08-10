"""
build_exe.py - Package BYLM as a standalone Windows executable.

Usage:
    python build_exe.py          # build (incremental)
    python build_exe.py --clean  # wipe build/ and dist/ first, then build
    python build_exe.py --debug  # build with console window (shows tracebacks)

Output:
    dist/BYLM/BYLM.exe  — the executable
    dist/BYLM/          — the full distribution folder (zip this to share)

Requirements:
    pip install pyinstaller
    PyTorch, PyQt6, transformers, datasets, tokenizers must be installed in
    the same Python environment you run this script from.
"""

import sys
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
SPEC = ROOT / 'BYLM.spec'
DIST = ROOT / 'dist' / 'BYLM'
BUILD = ROOT / 'build'


def _check_pyinstaller():
    try:
        import PyInstaller  # noqa: F401
        return True
    except ImportError:
        return False


def _check_pyqt6():
    try:
        import PyQt6  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    clean = '--clean' in sys.argv
    debug = '--debug' in sys.argv
    # --surface-error: build with a console window so runtime tracebacks are visible.
    # Use only for diagnosing packaging failures (e.g. missing tokenizers/transformers).
    surface_error = '--surface-error' in sys.argv

    print("=" * 60)
    print("BYLM Build Script")
    print("=" * 60)

    # Preflight checks
    if not _check_pyinstaller():
        print("\nERROR: PyInstaller not found.")
        print("Install it with:  pip install pyinstaller")
        sys.exit(1)

    if not _check_pyqt6():
        print("\nERROR: PyQt6 not found.")
        print("Install it with:  pip install PyQt6")
        sys.exit(1)

    if not SPEC.exists():
        print(f"\nERROR: Spec file not found: {SPEC}")
        sys.exit(1)

    # Optional clean
    if clean:
        for d in (BUILD, ROOT / 'dist'):
            if d.exists():
                print(f"Removing {d} ...")
                shutil.rmtree(d)
        print()

    # Build
    cmd = [
        sys.executable, '-m', 'PyInstaller',
        '--noconfirm',
        str(SPEC),
    ]

    if debug:
        # Patch the spec at runtime: swap console=False -> True for this run
        # Easier: just pass --debug flag; PyInstaller respects it.
        cmd += ['--debug', 'all']

    if surface_error:
        # Build with a visible console so import tracebacks are readable.
        # Diagnostic only — do not ship this build.
        cmd += ['--console']

    print(f"Running: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, cwd=str(ROOT))

    if result.returncode != 0:
        print("\n" + "=" * 60)
        print("BUILD FAILED — check the output above for details.")
        print("=" * 60)
        sys.exit(result.returncode)

    exe = DIST / 'BYLM.exe'
    size_mb = sum(f.stat().st_size for f in DIST.rglob('*') if f.is_file()) / 1_048_576

    print("\n" + "=" * 60)
    print("BUILD SUCCEEDED")
    print("=" * 60)
    print(f"Executable : {exe}")
    print(f"Folder     : {DIST}")
    print(f"Total size : {size_mb:.0f} MB")
    print()
    print("To distribute: zip the entire dist/BYLM/ folder.")
    print("The folder is self-contained — no Python installation required.")


if __name__ == '__main__':
    main()
