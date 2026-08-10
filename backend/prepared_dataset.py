"""A project's prepared dataset — the one front door.

"A dataset ready to train on" is a single idea: rows whose writing sits in a
column called 'text', cleaned by the preprocessing menu, saved under
`<project>/datasets/preprocessed_data`, and stamped with what built them. That
idea was assembled by six places and owned by none. It lives here now.

Two questions, answered here and nowhere else:

    where are this project's rows?   `directory` / `load` / `texts`
    are they still valid?            `is_ready`

and the two verbs that make them:

    what does this SOURCE hold?      `rows` / `preview`
    build it into the project        `prepare`

The other dataset modules are ingredients BEHIND this door, not four things a
caller picks between: `local_dataset` reads the user's own files,
`DatasetManager` owns the Hub catalog and cache, `dataset_preprocessor` owns
the cleaning menu and the column rule, `Project` owns the folder. A caller
names a `Source` and asks; it never routes.

No Qt, and no import of `dataset_manager` at module level: that module holds
thin wrappers pointing back at this one, so the Hub half is fetched inside
`rows()` on the one path that needs it.
"""

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from datasets import load_from_disk

from backend import dataset_preprocessor
from backend.dataset_preprocessor import (RESPONSE_MARKER, ensure_text_column,
                                          guess_columns, has_text)
from backend.project import Project, preprocess_fingerprint


@dataclass(frozen=True)
class Source:
    """WHICH dataset a project trains on — the four config.json fields that
    decide what the saved rows are (the same four `preprocess_fingerprint`
    watches, minus the preprocessing options).

    `is_local` is its own field rather than "is `path` set", because that is
    the anti-drift rule: a Hub pick that follows a local one must zero the
    stale path out instead of being read as local because a path is lying
    around.
    """
    name: str = ''                    # catalog key, or a browsed Hub id
    path: str = ''                    # the user's own file/folder
    columns: Optional[dict] = None    # column choice, or None to guess
    is_local: bool = False

    @classmethod
    def from_config(cls, cfg: dict) -> 'Source':
        """The source a saved project names. Every field defaults, so a
        config written before local datasets existed reads as a Hub source."""
        local = (cfg.get('dataset_source') or 'hub') == 'local'
        return cls(name=cfg.get('dataset_name') or '',
                   path=(cfg.get('dataset_path') or '') if local else '',
                   columns=cfg.get('dataset_columns'),
                   is_local=local)


def _project(project) -> Project:
    """Accept a Project, a path string or a Path — callers hold all three."""
    return project if isinstance(project, Project) else Project(project)


# ---------------------------------------------------------------------------
# Where the rows are, and whether they still count
# ---------------------------------------------------------------------------
def directory(project) -> Path:
    """THE folder holding this project's prepared rows.

    `Project.prepared_dataset_dir` when it exists — the fixed name every
    writer uses. Otherwise whatever single folder sits in `datasets/`: the
    name was not fixed before v0.22.8, and `tools/compat_scan.py` still writes
    its own. That fallback is the ONLY reason anything ever globbed here, and
    now it is in one function instead of four.
    """
    project = _project(project)
    canonical = project.prepared_dataset_dir
    if canonical.exists():
        return canonical
    if project.datasets_dir.is_dir():
        legacy = next((d for d in sorted(project.datasets_dir.iterdir())
                       if d.is_dir()), None)
        if legacy is not None:
            return legacy
    return canonical


def is_ready(project) -> bool:
    """Are this project's rows there AND still built from the dataset its
    config names now? The rule itself is `Project.dataset_is_prepared`, which
    workflow gating reads too — one answer, not two."""
    return _project(project).dataset_is_prepared()


def load(project):
    """This project's prepared rows as a single `Dataset` (the training split
    of a DatasetDict). Raises FileNotFoundError in plain language."""
    path = directory(project)
    if not path.exists():
        raise FileNotFoundError(
            "This project doesn't have a prepared dataset yet. "
            "Go back to the dataset step and preprocess one first."
        )
    return first_split(load_from_disk(str(path)))


def texts(project) -> Iterator[str]:
    """Every non-blank row of writing, one string at a time — what training a
    tokenizer reads."""
    dataset = load(project)
    if 'text' not in dataset.column_names:
        raise ValueError(
            "This project's dataset has no writing in it to train on. "
            "Go back to the dataset step and preprocess it again."
        )
    for row in dataset:
        if has_text(row['text']):
            yield row['text']


def save(dataset, project) -> Path:
    """Write `dataset` into the project under the one fixed name.

    The folder is removed first, not merged into: `save_to_disk` writes over
    an existing directory, so a smaller second save would leave the first
    save's extra shards lying next to the new ones.
    """
    path = _project(project).prepared_dataset_dir
    shutil.rmtree(path, ignore_errors=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(path))
    return path


def first_split(dataset):
    """A DatasetDict's training split, or the dataset itself. The split
    choice must match backend/templates/defs_tail.py, or a measurement here
    describes rows training never sees."""
    if hasattr(dataset, 'keys'):
        return dataset['train' if 'train' in dataset else next(iter(dataset.keys()))]
    return dataset


# ---------------------------------------------------------------------------
# What a source holds
# ---------------------------------------------------------------------------
def local_choice(result, choice: dict = None):
    """The column choice for a local file/folder when the user hasn't picked
    one — `choice` untouched when they have.

    Every structured reader synthesizes a 'text' column (it is what the
    row-budget splitter packs), and `guess_columns` gives a column literally
    named 'text' priority over everything else. So without this, an
    instruction-shaped CSV or JSON of your own could never reach instruct
    mode: it would train as a raw joined blob, `instruct_format` would stay
    false, the prompt would never be masked out of the loss, and Inference
    would wrap your question in a template the model had never seen. The
    guess therefore runs on the ORIGINAL columns, with the synthesized one
    out of the way.

    Only an instruct guess is returned. A plain guess would just re-join the
    same columns the reader already joined — no different, except it would
    undo the row-budget split.

    "Is this structured" is asked of the built dataset's columns, NOT of
    result.columns: that field is filled while the row generator runs, and
    `Dataset.from_generator` caches, so on the second pick of an unchanged
    file it comes back None. Reading the dataset makes the same file produce
    the same training text every time, warm cache or cold.
    """
    if choice is not None:
        return choice
    dataset = result.dataset
    if 'text' not in dataset.column_names or len(dataset.column_names) < 2:
        return None
    guess = guess_columns(dataset.remove_columns('text'))
    # ponytail: an instruct row may exceed ROW_BUDGET_CHARS — the pieces an
    # oversize row was split into each carried the whole source columns, so
    # rebuilding from them re-joins it. Cutting a question off from its answer
    # is worse than a long row, which the context window truncates anyway.
    return guess if guess.get('mode') == 'instruct' else None


def local_rows(path, choice: dict = None):
    """The user's own file or folder, straight into the same
    `ensure_text_column` every Hub dataset passes through — no network, no
    cache, no catalog lookup (spec §2: the pipeline is not forked)."""
    from backend.local_dataset import load_local_dataset

    result = load_local_dataset(path)
    return ensure_text_column(result.dataset, local_choice(result, choice))


def rows(source: Source, manager=None):
    """The dataset a `Source` names, its writing already in a 'text' column.

    THE routing point. Local files and the Hub cache are told apart here, once,
    by the source's own `is_local` flag — not by which optional argument a
    caller happened to leave set, and not again in every method that loads a
    dataset. A local source provably never reaches the catalog lookup: this
    returns first (spec §3.2).

    `manager` is the Hub ingredient (a `DatasetManager`); it is only built when
    a Hub source actually needs it.
    """
    if source.is_local:
        return local_rows(source.path, source.columns)
    if manager is None:
        from backend.dataset_manager import DatasetManager
        manager = DatasetManager()
    return manager.resolve(source.name, choice=source.columns)


def preview(source: Source, num_samples: int = 5, manager=None) -> list:
    """Sample rows of the FINAL training text (spec §4.8) — joined,
    instruct-templated, row-split, exactly what training will read.

    One implementation for all three cases. A folder previews one row per
    FILE, round-robin (never the first N rows of whichever file sorts first),
    which is the same round-robin a single dataset gets with one source in the
    list. A preview never raises: it comes back as a single error row.
    """
    try:
        if source.is_local and Path(source.path).is_dir():
            return _round_robin(_per_file(source, num_samples), num_samples)
        return samples(rows(source, manager), num_samples)
    except Exception as e:
        return [{'error': f'Failed to preview dataset: {str(e)}'}]


def samples(dataset, num_samples: int = 5) -> list:
    """Preview rows of one already-resolved dataset."""
    out = []
    try:
        dataset = first_split(dataset)
        out = _round_robin([(None, dataset)], num_samples)

        # Not enough non-blank rows found (a mostly-blank dataset) — fall back
        # to evenly-spaced sampling rather than giving up.
        total = len(dataset)
        if len(out) < num_samples and total:
            n = min(num_samples - len(out), total)
            for i in range(n):
                idx = min(i * (total // n), total - 1)
                out.append({'text': str(dataset[idx].get('text', ''))})
    except Exception as e:
        out.append({'error': f'Failed to preview dataset: {str(e)}'})
    return out


def _per_file(source: Source, num_samples: int) -> list:
    """(label, dataset) per file for a folder preview, each label the file's
    path relative to the folder. Only opens as many files as samples are
    wanted — a 1,204-file folder is not fully loaded to preview 10 rows."""
    from backend.local_dataset import list_files

    root = Path(source.path)
    files = list_files(root)
    pairs = []
    for f in files[:num_samples] or files[:1]:
        try:
            ds = local_rows(f, source.columns)
        except Exception:
            ds = None
        pairs.append((str(f.relative_to(root)), ds))
    return pairs


# Rows scanned looking for non-blank writing before giving up on one source.
_PREVIEW_SCAN_LIMIT = 10_000


def _round_robin(pairs, num_samples: int) -> list:
    """Non-blank rows taken across `(label, dataset)` sources a row at a time,
    so every source is represented before any source gives a second row."""
    lengths = [len(ds) for _, ds in pairs if ds is not None]
    out = []
    for row_idx in range(min(_PREVIEW_SCAN_LIMIT, max(lengths, default=0))):
        for label, ds in pairs:
            if ds is None or row_idx >= len(ds):
                continue
            text = ds[row_idx].get('text', '')
            if has_text(text):
                out.append({'text': text, 'label': label} if label
                           else {'text': text})
                if len(out) >= num_samples:
                    return out
    return out


# ---------------------------------------------------------------------------
# Building it
# ---------------------------------------------------------------------------
def prepare(project, source: Source, methods: list, regex: str = '',
            progress=None, manager=None) -> tuple:
    """Build this project's prepared dataset and record what built it.

    Reads the source, applies the preprocessing menu (declaration order IS
    pipeline order; `drop_empty_rows` is forced last), saves under the one
    fixed name, and writes the provenance stamp `workflow_state` re-gates on.

    Returns (ok, message) — the message is shown to the user as-is.
    """
    project = _project(project)
    try:
        if progress:
            progress("Reading your files..." if source.is_local
                     else f"Loading {source.name}...")

        dataset = rows(source, manager)

        if progress:
            progress(f"Applying {len(methods)} preprocessing methods...")

        processed = dataset_preprocessor.preprocess_dataset(
            dataset, methods, str(project.path), progress, regex=regex)

        if progress:
            progress("Saving preprocessed dataset...")

        save(processed, project)

        # One write for everything this run decided: whether the saved text is
        # instruction-formatted (detected on the SAVED text, not the raw
        # columns, so it degrades the same way _collate's own marker test
        # would — e.g. if 'lowercase' ran, both see no marker and both fall
        # back to today's behaviour), plus the exact methods and pattern
        # applied (spec §6.8) — reopening a project couldn't otherwise say
        # what was done to the rows in datasets/.
        updates = {
            'instruct_format': RESPONSE_MARKER in _first_nonblank_text(processed),
            'preprocess_methods': list(methods),
            'preprocess_regex': regex,
        }
        # What these rows were built from, so is_ready() can tell
        # "preprocessed" from "preprocessed, then the dataset changed
        # underneath". Fingerprinted against the config AS IT WILL BE after
        # this write — the methods applied are in `updates`, not yet on disk.
        updates['preprocessed_from'] = preprocess_fingerprint(
            {**project.read_config(), **updates})
        project.update_config(updates)

        return True, "Dataset preprocessed and saved successfully"

    except Exception as e:
        return False, f"Preprocessing failed: {str(e)}"


def _first_nonblank_text(dataset, sample: int = 100) -> str:
    """First non-blank 'text' row, scanning at most `sample` rows — enough to
    detect the instruct-format marker without reading a potentially huge
    dataset end to end."""
    dataset = first_split(dataset)
    n = min(sample, len(dataset))
    for t in dataset.select(range(n))['text']:
        if has_text(t):
            return t
    return ''
