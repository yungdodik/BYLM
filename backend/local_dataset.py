"""
Turns a user's own file or folder into a HuggingFace `datasets.Dataset` with a
'text' column — the local-file counterpart to the Hub download path in
dataset_manager.py. Nothing here talks to the network or the UI.

Rows are built with `Dataset.from_generator` over a per-file generator,
always — never a Python list of every row, which is what would materialise a
2 GB folder in memory before crashing. See load_local_dataset.
"""
import csv
import io
import json
import os
import re
import shutil
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

import charset_normalizer
from datasets import Dataset

from config import DATASETS_CACHE_DIR

SUPPORTED_EXTENSIONS = {'.txt', '.md', '.csv', '.tsv', '.xlsx', '.json', '.jsonl'}

# Names silently skipped inside a folder — never counted, never reported.
# Anything starting with '.' is handled separately (covers .git, .obsidian,
# .DS_Store); these two don't start with a dot so they need naming.
_SKIP_EXACT = {'desktop.ini', 'thumbs.db'}

# The one splitting magic number, per spec §2.2 — a named constant so it's
# the first thing anyone tuning row size reaches for.
ROW_BUDGET_CHARS = 1024

_HEADING_RE = re.compile(r'^#{1,6}\s')
_SENTENCE_END_RE = re.compile(r'[.!?](?=\s|$)')

NO_SUPPORTED_FILES_MSG = (
    "This folder has no files BYLM can read. It looks for text, spreadsheet "
    "and data files (.txt, .md, .csv, .tsv, .xlsx, .json, .jsonl)."
)

# Same condition, one file instead of a folder. Telling someone who picked a
# .pdf that "this folder has no files" sends them looking at the wrong thing.
NO_SUPPORTED_FILE_MSG = (
    "BYLM can't read this kind of file. It reads text, spreadsheet and data "
    "files (.txt, .md, .csv, .tsv, .xlsx, .json, .jsonl)."
)

NO_TEXT_FOUND_MSG = (
    "These files opened fine but there is no writing in them to train on. "
    "Check they aren't empty."
)


class _SkipFile(Exception):
    """Internal — one file's read failed. The message is the plain-language
    reason shown to the user; it never crosses a bare except downstream."""


@dataclass
class LocalLoadResult:
    dataset: Dataset
    n_files: int
    n_rows: int
    total_bytes: int
    failures: list          # list[tuple[str, str]] — (relative name, reason)
    encoding_notes: Counter  # guessed-encoding name -> file count
    columns: Optional[list]  # structured column names, or None for plain text
    mixed_headers: bool      # folder of structured files with differing headers
    n_duplicates: int        # rows whose text repeats one already seen (§6.6)


def _skip_name(name: str) -> bool:
    return name.startswith('.') or name.lower() in _SKIP_EXACT


def list_files(path) -> list:
    """Recursive, sorted walk of a folder's supported files. Not followed:
    directory symlinks (os.walk's default — also the cycle guard). Returns
    [] for a path that isn't a directory; folder loading is the only caller
    that needs the walk, a single file is handled directly by the caller."""
    path = Path(path)
    if not path.is_dir():
        return []
    found = []
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if not _skip_name(d)]
        for name in files:
            if _skip_name(name):
                continue
            p = Path(root) / name
            if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append(p)
    found.sort(key=lambda p: str(p.relative_to(path)).lower())
    return found


def _decode(raw: bytes, primary: str) -> tuple:
    """utf-8 (or utf-8-sig for CSV/TSV) first — never wrong when it
    succeeds. On failure, charset_normalizer's best guess; `.best() is None`
    means it's not text at all (an image renamed .txt, a truncated file), so
    the file is skipped and named rather than silently corrupted with
    errors='replace'. Returns (text, encoding_name_or_None)."""
    try:
        return raw.decode(primary), None
    except UnicodeDecodeError:
        best = charset_normalizer.from_bytes(raw).best()
        if best is None:
            raise _SkipFile(
                "This file doesn't look like text BYLM can read.")
        return str(best), best.encoding


# Keys a chat message hides its writing behind, near-universally. Checked in
# this order so {'role': 'user', 'content': 'Hi'} trains on "Hi", not "user Hi".
_CONTENT_KEYS = ('content', 'text', 'value', 'message', 'body')


def _flatten_value(value) -> str:
    """One cell's writing as plain text — never a Python repr.

    A JSON/JSONL column holds whatever the file put there: a list of chat
    turns, a list of dicts, a nested metadata object. `str()` on those saves
    "[{'role': 'user', 'content': 'Hi'}]" as the training text, and the model
    learns to write Python instead of prose. Lists flatten item by item, a
    dict gives up its content-ish key (or, failing that, its values), and
    anything else stringifies as before.
    """
    if value is None:
        return ''
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in _CONTENT_KEYS:
            if isinstance(value.get(key), str) and value[key].strip():
                return value[key].strip()
        parts = [_flatten_value(v) for v in value.values()]
    elif isinstance(value, (list, tuple)):
        parts = [_flatten_value(v) for v in value]
    else:
        return str(value).strip()
    return '\n\n'.join(p for p in parts if p)


def _row_text(values) -> str:
    """The 'text' every structured reader builds: each cell flattened, blanks
    dropped, joined. One function so csv, xlsx, json and jsonl can't drift."""
    return '\n\n'.join(t for t in (_flatten_value(v) for v in values) if t)


def _split_paragraphs(text: str) -> list:
    parts = [p for p in re.split(r'\n\s*\n', text) if p.strip()]
    return parts or [text]


def _split_lines(text: str) -> list:
    lines = [l for l in text.split('\n') if l.strip()]
    return lines or [text]


def _last_sentence_end(window: str):
    matches = list(_SENTENCE_END_RE.finditer(window))
    return matches[-1].end() if matches else None


def _last_whitespace(window: str):
    idx = max(window.rfind(' '), window.rfind('\n'), window.rfind('\t'))
    return idx + 1 if idx > 0 else None


def _split_oversize(unit: str, budget: int) -> list:
    """Hard-split a too-big unit at the last sentence end before the budget,
    falling back to the last whitespace, falling back to a raw character cut
    when neither exists (one giant token). Never truncates, never drops —
    the concatenation of the returned pieces always equals `unit`."""
    rows = []
    remaining = unit
    while len(remaining) > budget:
        window = remaining[:budget]
        cut = _last_sentence_end(window) or _last_whitespace(window) or budget
        rows.append(remaining[:cut])
        remaining = remaining[cut:]
    if remaining:
        rows.append(remaining)
    return rows


def _pack(units: list, budget: int) -> list:
    """Greedy pack to `budget`, never splitting a unit to fill a row. A
    heading line (^#{1,6}\\s) closes whatever was accumulating before it. An
    oversize unit flushes the current row and is hard-split on its own."""
    rows = []
    current = []
    current_len = 0

    def flush():
        nonlocal current, current_len
        if current:
            rows.append('\n\n'.join(current))
            current = []
            current_len = 0

    for unit in units:
        if not unit.strip():
            continue  # whitespace-only units dropped
        if _HEADING_RE.match(unit):
            flush()
        if len(unit) > budget:
            flush()
            rows.extend(_split_oversize(unit, budget))
            continue
        added_len = current_len + (2 if current else 0) + len(unit)
        if current and added_len > budget:
            flush()
            current = [unit]
            current_len = len(unit)
        else:
            current.append(unit)
            current_len = added_len if current else len(unit)
    flush()
    return rows


def _pack_text(text: str) -> list:
    units = _split_paragraphs(text)
    if len(units) <= 1:
        units = _split_lines(text)
    return _pack(units, ROW_BUDGET_CHARS)


def _emit_structured_row(record: dict) -> Iterator[dict]:
    """Structured rows are never re-split (§2.3) except for the global 'no
    row exceeds the budget' invariant, which still applies to them."""
    text = record.get('text', '')
    if len(text) <= ROW_BUDGET_CHARS:
        yield record
        return
    for piece in _split_oversize(text, ROW_BUDGET_CHARS):
        yield {**record, 'text': piece}


def _sniff_delimiter(sample: str, extension: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=',;\t|').delimiter
    except csv.Error:
        return '\t' if extension == '.tsv' else ','


def _delimited_header(f: Path) -> list:
    """Just the column names, without reading the whole file.

    _read_delimited reads every byte to decode and stream it, which is fine
    once — but the column-plan pass below only needs the header, and calling
    the full reader there read every CSV in the folder twice. 64 KB covers the
    header line and the 8 KB the delimiter sniff wants; cutting at the last
    newline keeps a multi-byte character from being split at the boundary.
    """
    with open(f, 'rb') as fh:
        chunk = fh.read(65536)
    chunk = chunk[:chunk.rfind(b'\n') + 1] or chunk
    text, _ = _decode(chunk, 'utf-8-sig')
    delim = _sniff_delimiter(text[:8192], f.suffix.lower())
    return list(csv.DictReader(io.StringIO(text), delimiter=delim).fieldnames or [])


def _read_delimited(f: Path) -> tuple:
    raw = f.read_bytes()
    text, enc_name = _decode(raw, 'utf-8-sig')
    delim = _sniff_delimiter(text[:8192], f.suffix.lower())
    reader = csv.DictReader(io.StringIO(text), delimiter=delim)
    columns = list(reader.fieldnames or [])

    def rows():
        for row in reader:
            # row.values() can include csv's restkey list (a ragged row with
            # more fields than the header) — _flatten_value handles it.
            record = {**row, 'text': _row_text(row.values())}
            yield from _emit_structured_row(record)

    return rows(), columns, enc_name


def _xlsx_header(f: Path) -> list:
    """Just the header row, workbook closed immediately after — used both by
    _read_xlsx and by the upfront column-plan pass, which must never leave a
    workbook handle open (Windows can't delete a folder mid-test otherwise)."""
    from openpyxl import load_workbook
    wb = load_workbook(f, read_only=True, data_only=True)
    try:
        first = next(wb.active.iter_rows(values_only=True), ())
    finally:
        wb.close()
    return [str(c) if c is not None else '' for c in first]


def _read_xlsx(f: Path) -> tuple:
    header = _xlsx_header(f)

    def rows():
        from openpyxl import load_workbook
        wb = load_workbook(f, read_only=True, data_only=True)
        try:
            row_iter = wb.active.iter_rows(values_only=True)
            next(row_iter, None)   # skip the header row already captured above
            for raw_row in row_iter:
                record = {header[i] if i < len(header) else f'col{i}': (
                    '' if v is None else str(v))
                    for i, v in enumerate(raw_row)}
                record['text'] = _row_text(record.values())
                yield from _emit_structured_row(record)
        finally:
            wb.close()

    return rows(), header, None


def _read_json(f: Path) -> tuple:
    raw = f.read_bytes()
    # utf-8-sig, not utf-8: an editor-written file often starts with a byte
    # order mark, and decoded as plain utf-8 that BOM survives as a U+FEFF
    # character at the head of the first row. It is category Cf, so neither
    # strip_control_chars (Cc only) nor NFC removes it downstream.
    text, enc_name = _decode(raw, 'utf-8-sig')
    data = json.loads(text)
    records = data if isinstance(data, list) else [data]
    columns = list(records[0].keys()) if records and isinstance(records[0], dict) else []

    def rows():
        for rec in records:
            if not isinstance(rec, dict):
                continue
            record = {**rec, 'text': _row_text(rec.values())}
            yield from _emit_structured_row(record)

    return rows(), columns, enc_name


def _read_jsonl(f: Path) -> tuple:
    raw = f.read_bytes()
    text, enc_name = _decode(raw, 'utf-8-sig')
    records = []
    for line in text.splitlines():
        if line.strip():
            records.append(json.loads(line))
    columns = list(records[0].keys()) if records and isinstance(records[0], dict) else []

    def rows():
        for rec in records:
            if not isinstance(rec, dict):
                continue
            record = {**rec, 'text': _row_text(rec.values())}
            yield from _emit_structured_row(record)

    return rows(), columns, enc_name


def _read_text(f: Path) -> tuple:
    raw = f.read_bytes()
    text, enc_name = _decode(raw, 'utf-8-sig')
    rows = ({'text': r} for r in _pack_text(text))
    return rows, None, enc_name


_READERS = {
    '.txt': _read_text, '.md': _read_text,
    '.csv': _read_delimited, '.tsv': _read_delimited,
    '.xlsx': _read_xlsx,
    '.json': _read_json, '.jsonl': _read_jsonl,
}

_PLAIN_TEXT_EXTENSIONS = {'.txt', '.md'}


def _plan_columns(files: list):
    """Decide, before any row is generated, WHICH original structured columns
    rows keep (§4.4: only when every file is structured and they all share one
    column set) — or None, meaning rows go out as {'text'} only.

    Every row `Dataset.from_generator` sees must share one schema — a folder
    mixing .txt (schema {'text'}) with .csv (schema {'text', 'id', ...})
    makes Arrow reject the split once the generator finishes. This can't be
    decided from inside the generator on the first row (later files may
    disagree), so the file list is read for headers upfront; extensions are
    already known from the listing.

    The column LIST is returned, not just a yes/no, because a header only
    describes a delimited file honestly. A .jsonl is free to give every line
    different keys, and its "header" here is just line one's — so gen()
    projects each row onto this list, which is the only thing that makes the
    one-schema promise true for JSON as well.
    """
    if any(f.suffix.lower() in _PLAIN_TEXT_EXTENSIONS for f in files):
        return None
    headers = []
    for f in files:
        ext = f.suffix.lower()
        try:
            if ext == '.xlsx':
                headers.append(_xlsx_header(f))
            elif ext in ('.csv', '.tsv'):
                headers.append(_delimited_header(f))
            else:
                _, cols, _ = _READERS[ext](f)
                headers.append(cols)
        except Exception:
            return None   # can't tell -> the safe default is text-only rows
    if headers and all(h == headers[0] for h in headers):
        return headers[0] or None
    return None


# Where a local parse's Arrow build lands: our own directory, so it can be
# swept without touching the HuggingFace cache living next door.
_BUILD_CACHE = Path(DATASETS_CACHE_DIR) / '_local_build'


def _build_dataset(gen) -> Dataset:
    """`Dataset.from_generator`, but never served from an earlier parse.

    Left alone it fingerprints the generator's closure and reuses a matching
    on-disk build, which for local files is wrong three times over. The
    closure sees the file LIST and the total byte count but not the bytes, so
    editing a file without changing its length is silently ignored — you get
    the old rows, and "Re-read" cannot clear it. Everything the row generator
    fills (failures, encoding notes, duplicate count) comes back empty on a
    cache hit, because it never ran — which is what silences the duplicate
    warning on a folder you have opened before. And §3.3 says a local parse is
    fresh anyway; there is no cache to speak of by design.

    A unique fingerprint forces the build. The sweep is what stops those
    builds piling up, and is best-effort on purpose: a build still
    memory-mapped by a dataset the UI is holding won't delete on Windows, and
    the next sweep collects it.
    """
    shutil.rmtree(_BUILD_CACHE, ignore_errors=True)
    return Dataset.from_generator(gen, keep_in_memory=False,
                                  cache_dir=str(_BUILD_CACHE),
                                  fingerprint=uuid.uuid4().hex)


def load_local_dataset(path, progress: Optional[Callable] = None) -> LocalLoadResult:
    """Load a file or a folder into a Dataset with a 'text' column.

    `progress(bytes_done, bytes_total)` is called once per file as it
    finishes reading, for a determinate byte progress bar — never per row.
    """
    path = Path(path)
    if path.is_dir():
        files = list_files(path)
    else:
        files = [path] if path.suffix.lower() in SUPPORTED_EXTENSIONS else []

    if not files:
        raise ValueError(NO_SUPPORTED_FILES_MSG if path.is_dir()
                         else NO_SUPPORTED_FILE_MSG)

    total_bytes = sum(f.stat().st_size for f in files)
    failures = []
    encoding_notes = Counter()
    state = {'columns': None, 'mixed_headers': False}
    keep_columns = _plan_columns(files)
    # Whether gen() ran all the way through. Separates "every file was read
    # and none of them held any writing" from "the build died before the
    # rows ever got a chance" — the two need different messages and only
    # this flag tells them apart (both end up with no rows and no failures).
    state['generated'] = False
    state['duplicates'] = 0
    seen = set()

    def name_for(f: Path) -> str:
        return str(f.relative_to(path)) if path.is_dir() else f.name

    def gen():
        bytes_done = 0
        state['generated'] = True
        for f in files:
            try:
                reader = _READERS[f.suffix.lower()]
                rows, file_columns, enc_name = reader(f)
                if enc_name:
                    encoding_notes[enc_name] += 1
                if file_columns is not None:
                    if state['columns'] is None:
                        state['columns'] = file_columns
                    elif state['columns'] != file_columns:
                        state['mixed_headers'] = True
                # Project onto the planned schema either way: a row with keys
                # the plan doesn't list (a .jsonl line of a different shape, a
                # csv restkey) would otherwise reach Arrow and fail the whole
                # build — reported, before this, as "no writing in them".
                # Missing keys come out None (Arrow null), never '', so a
                # numeric column doesn't turn into a mixed-type one.
                if keep_columns:
                    rows = ({**{c: r.get(c) for c in keep_columns},
                             'text': r['text']} for r in rows)
                else:
                    rows = ({'text': r['text']} for r in rows)
                for row in rows:
                    # Counted here because this is the ONE full pass over the
                    # data (spec §6.6: the dedup note must come from the
                    # selection parse, never a fresh pass per checkbox click —
                    # on a 380 MB folder that is what makes a step feel broken).
                    # ponytail: a set of row hashes, so peak memory scales with
                    # row count (~50 MB per million rows). Fine for anything a
                    # person points at; a Bloom filter if that ever bites.
                    h = hash(row['text'])
                    if h in seen:
                        state['duplicates'] += 1
                    else:
                        seen.add(h)
                    yield row
            except _SkipFile as e:
                failures.append((name_for(f), str(e)))
            except Exception as e:
                failures.append((name_for(f), f"This file couldn't be read: {e}"))
            finally:
                bytes_done += f.stat().st_size
                if progress:
                    progress(bytes_done, total_bytes)

    try:
        dataset = _build_dataset(gen)
    except Exception:
        # A build failure is not the same condition as "nothing supported was
        # found". Only two shapes of empty are the user's problem, and both
        # require that gen() actually ran: every file failed its own read, or
        # every file was readable but blank. Anything else — notably a build
        # error raised before the first row, since Dataset.from_generator
        # dill-pickles the generator's closure to fingerprint it and dies on
        # anything unpicklable captured in there — is our bug, and must
        # surface as itself. Reporting "no files BYLM can read" for a folder
        # of perfectly good files sends the user hunting for a problem that
        # was never theirs.
        if state['generated']:
            if failures and len(failures) == len(files):
                raise ValueError(failures[0][1])
            if not failures:
                raise ValueError(NO_TEXT_FOUND_MSG)
        raise

    n_files = len(files) - len(failures)
    return LocalLoadResult(
        dataset=dataset,
        n_files=n_files,
        n_rows=len(dataset),
        total_bytes=total_bytes,
        failures=failures,
        encoding_notes=encoding_notes,
        # The columns the ROWS actually carry, not the header of whichever
        # file happened to have one. A folder mixing .txt with .csv keeps no
        # columns at all (the rows are {'text'} only), and reporting the
        # csv's header here is what put 'title'/'body' in the column picker
        # for a dataset that has neither — picking one then died on
        # rename_column deep inside ensure_text_column, and Next stayed stuck.
        columns=keep_columns,
        mixed_headers=state['mixed_headers'],
        n_duplicates=state['duplicates'],
    )
