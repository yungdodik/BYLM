# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for BYLM - Build Your Language Model
Run:  pyinstaller BYLM.spec          (first build)
      pyinstaller --noconfirm BYLM.spec  (subsequent builds)

Output: dist/BYLM/BYLM.exe  (one-folder layout)

Notes:
  - PyTorch, transformers, and datasets must be installed in the Python
    environment used to run PyInstaller (system Python or the venv).
  - The build is large (~3.0 GB) because PyTorch ships with CUDA binaries:
    torch alone is 2.6 GB of it. If you only need CPU support, install the
    CPU-only torch wheel first. The unreachable CUDA 12 payload that used to
    add another 0.67 GB is filtered out below, after Analysis.
  - BUILD IN A CLEAN ENV. PyInstaller bundles whatever it finds installed, so
    building in a research environment silently ships that environment's
    packages (this is how ~384 MB of audio/video libraries got in -- see the
    excludes list below). A venv holding only requirements.txt is the durable
    fix; the excludes are the belt that survives a dirty env.
  - safetensors and onnx are optional; they are included when present.
"""

import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata


def _try_collect(package):
    """collect_all wrapper; prints a warning instead of silently returning empty."""
    try:
        return collect_all(package)
    except Exception as e:
        print(f"[BYLM build] WARN: collect_all({package!r}) failed: {e}")
        return [], [], []


# Distribution metadata needed by transformers/huggingface_hub at runtime.
# Without the *.dist-info folders, importlib.metadata.version() raises
# PackageNotFoundError which surfaces as a downstream ImportError.
def _try_copy_metadata(package):
    try:
        return copy_metadata(package)
    except Exception as e:
        print(f"[BYLM build] WARN: copy_metadata({package!r}) failed: {e}")
        return []


meta_datas = (
    _try_copy_metadata('transformers') +
    _try_copy_metadata('tokenizers') +
    _try_copy_metadata('datasets') +
    _try_copy_metadata('huggingface_hub') +
    _try_copy_metadata('safetensors') +
    _try_copy_metadata('filelock') +
    _try_copy_metadata('packaging')
)


# ---------------------------------------------------------------------------
# Heavy optional dependencies
# ---------------------------------------------------------------------------
torch_datas,        torch_binaries,        torch_hiddenimports        = _try_collect('torch')
transformers_datas, transformers_binaries, transformers_hiddenimports  = _try_collect('transformers')
tokenizers_datas,   tokenizers_binaries,   tokenizers_hiddenimports    = _try_collect('tokenizers')
datasets_datas,     datasets_binaries,     datasets_hiddenimports      = _try_collect('datasets')
safetensors_datas,  safetensors_binaries,  safetensors_hiddenimports   = _try_collect('safetensors')
onnx_datas,         onnx_binaries,         onnx_hiddenimports          = _try_collect('onnx')

# ---------------------------------------------------------------------------
# App-specific hidden imports
# The UI is QML; its ViewModels are instantiated in main.build_engine and the
# backend modules are lazy-imported inside method bodies, so PyInstaller's
# static analyser misses them.  List them explicitly.
# ---------------------------------------------------------------------------
app_hiddenimports = [
    # UI — QML bridge ViewModels
    'ui.bridge',
    'ui.bridge.app_controller',
    'ui.bridge.projects_model',
    'ui.bridge.new_project_vm',
    'ui.bridge.training_vm',
    'ui.bridge.settings_vm',
    # Backend
    'backend.project_manager',
    'backend.dataset_manager',
    'backend.dataset_preprocessor',
    'backend.hyperparameter_manager',
    'backend.model_trainer',
    'backend.model_exporter',
    'backend.tokenizer_manager',
    'backend.architecture_builder',
    'openpyxl',
    # Packaging / metadata helpers that HuggingFace libraries rely on
    'pkg_resources',
    'packaging',
    'packaging.version',
    'packaging.specifiers',
    'packaging.requirements',
    # tqdm (used by HuggingFace download progress)
    'tqdm',
    'tqdm.auto',
    # filelock / huggingface_hub internals sometimes missed
    'filelock',
    'huggingface_hub',
    'huggingface_hub.utils',
    # hf_api is reached only from inside a function (the model search), so the
    # static analyser never sees it — without this the frozen build can search
    # for nothing and fail only for built-app users.
    'huggingface_hub.hf_api',
    # numpy (torch dependency)
    'numpy',
    # transformers lazy-loads model submodules via __getattr__; PyInstaller's static
    # analyser misses them.  collect_submodules forces them into the bundle.
    *collect_submodules('transformers.models'),
    *collect_submodules('transformers.tokenization_utils_base'),
    *collect_submodules('transformers.utils'),
    *collect_submodules('tokenizers'),
]

# The UI is loaded at runtime from .qml source files, which PyInstaller has no
# way to discover — without this the packaged exe starts with no window at all.
qml_datas = [
    (str(p), str(p.parent))          # (source file, destination folder in bundle)
    for p in Path('ui').rglob('*')
    if p.is_file() and (p.suffix == '.qml' or p.name == 'qmldir')
]

# The .qml files reference icons as "../../icons/<name>.png" relative to
# ui/pages/, so they must land beside ui/ in the bundle or every icon silently
# renders as nothing (a missing Image source is not an error in QML).
icon_datas = [(str(p), 'icons') for p in Path('icons').glob('*.png')]

# defs.py is assembled at runtime from backend/templates/*.py (plain-text
# template pieces, not importable modules) — without this the packaged exe
# generates a truncated defs.py and training fails only for built-app users.
template_datas = [
    (str(p), str(p.parent))
    for p in Path('backend/templates').glob('*.py')
]

block_cipher = None

a = Analysis(
    ['main.py'],
    pathex=['.'],
    binaries=(
        torch_binaries +
        transformers_binaries +
        tokenizers_binaries +
        datasets_binaries +
        safetensors_binaries +
        onnx_binaries
    ),
    datas=(
        torch_datas +
        transformers_datas +
        tokenizers_datas +
        datasets_datas +
        safetensors_datas +
        onnx_datas +
        meta_datas +
        qml_datas +
        icon_datas +
        template_datas
    ),
    hiddenimports=(
        app_hiddenimports +
        torch_hiddenimports +
        transformers_hiddenimports +
        tokenizers_hiddenimports +
        datasets_hiddenimports +
        safetensors_hiddenimports +
        onnx_hiddenimports
    ),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Never needed in a packaged GUI app
        'tkinter',
        '_tkinter',
        'matplotlib',
        'scipy',
        'IPython',
        'notebook',
        'nbformat',
        'nbconvert',
        # Test infrastructure
        'pytest',
        '_pytest',
        # transformers' optional audio/video/OCR dependencies, ~384 MB of a
        # text-only app. NOTHING in BYLM imports these; they arrive because
        # collect_submodules('transformers.models') above pulls in every model
        # transformers ships, and PyInstaller's analyser reads SOURCE, not
        # runtime branches -- so the import inside an is_librosa_available()
        # guard is followed even though the guard never passes here. They are
        # only bundled at all because a research env happens to have them
        # installed; a clean venv built from requirements.txt would not.
        # Excluding them is safe FOR THAT REASON: the guards simply report
        # unavailable. Measured in dist/BYLM/_internal/ before removal:
        'cv2',          # 95 MB  <- transformers.video_utils
        'llvmlite',     # 85 MB  <- librosa -> numba -> llvmlite
        'numba',
        'librosa',      #        <- transformers.audio_utils, parakeet, pop2piano
        'spacy',        # 77 MB  <- models.openai.tokenization_openai
        'thinc',        #  9 MB  <- spacy
        'blis',         # 22 MB  <- thinc
        'nltk',         # 75 MB (nltk_data) <- models.nougat.tokenization_nougat_fast
        # sklearn is a guarded probe in peft.tuners.adamss (a tuner BYLM does
        # not use -- it uses LoRA) plus transformers.data.metrics. Excluded, an
        # AdaMSS user would get peft's own "scikit-learn is required" message.
        'sklearn',      # 20 MB
        'torchvision',  # 22 MB, unused -- comes along with torch
        # NOT excluded: pandas. datasets genuinely needs it (66 real importers).
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# --- Drop CUDA payload this bundle can never load ---------------------------
#
# bitsandbytes ships one kernel DLL per CUDA/ROCm generation it supports and
# chooses between them at RUNTIME from torch.version.cuda. A frozen bundle pins
# torch to exactly one build, so exactly one of those kernels is reachable --
# but PyInstaller's analyser sees all of them, and the cuda118..cuda128
# variants declare imports on cublas64_12 / cublasLt64_12 / cudart64_12. That
# is how 548 MB of CUDA 12 libraries land next to torch's own CUDA 13 copies,
# which are the ones actually loaded. Measured before removal: 666 MB of the
# 3704 MB folder, none of it reachable.
#
# CEILING: KEEP_BNB_TAGS is coupled to the torch wheel pinned in
# requirements.txt. Build against a different CUDA build of torch (say +cu126)
# and bitsandbytes will look for libbitsandbytes_cuda126.dll, not find it, and
# fall back to the CPU kernel -- silently losing 4-bit/8-bit rather than
# failing loudly. Change the two together, and re-test a QLoRA fine-tune after.
KEEP_BNB_TAGS = {'cpu', 'cuda130'}   # matches torch==2.9.1+cu130
DEAD_CUDA_DLLS = {'cublas64_12.dll', 'cublaslt64_12.dll', 'cudart64_12.dll'}


def _keep_binary(entry):
    """True if this analysed binary can actually be reached at runtime."""
    name = Path(entry[0]).name.lower()
    if name in DEAD_CUDA_DLLS:
        return False
    match = re.fullmatch(r'libbitsandbytes_(.+)\.dll', name)
    if match:
        return match.group(1) in KEEP_BNB_TAGS
    return True


_binaries_before = len(a.binaries)
a.binaries = [b for b in a.binaries if _keep_binary(b)]
print(f"[BYLM.spec] dropped {_binaries_before - len(a.binaries)} unreachable "
      f"CUDA binaries (keeping bitsandbytes: {sorted(KEEP_BNB_TAGS)})")

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='BYLM',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,          # GUI app — suppress the black console window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,              # Replace with 'assets/bylm.ico' once an icon exists
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='BYLM',
)
