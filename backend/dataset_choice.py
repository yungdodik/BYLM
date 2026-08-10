"""What the Dataset step TELLS the user about the dataset they picked.

Everything the wizard's first step decides once a dataset is in hand — the
column guess and the checkbox rows offered against it, whether Next is
allowed, the summary line, the notice stack and the duplicate note — as plain
functions over plain data. No Qt, no event loop, no temp project: give it a
`LocalLoadResult` (or a Hub dataset's column names and sample values) and it
returns strings, dicts and lists.

`NewProjectVM` is the only caller and is a thin forwarder onto these: the
rules are here so they can be tested as what they are, "does this folder
produce a refusal, and which message".

Spec: `.scratch/custom-datasets/spec.md` §1 (refusals/warnings), §4 (column
mapping), §5.3 (summary line + notice order), §6.6 (the filter note).
"""
from pathlib import Path

from backend.dataset_preprocessor import choose_columns, guess_columns

# The >100MB folder-total warning (spec §1) — a guard, not an accountant, so
# it's rough on purpose (see local_dataset.load_local_dataset's total_bytes).
HUNDRED_MB = 100 * 1024 * 1024

# block_reason's "the parse on screen isn't this selection's yet" answer.
# A magic string rather than a message because it is not one: the VM turns it
# into "Still reading the files — wait for it to finish." only when the user
# actually presses Next.
NOT_READY = "not ready"


def human_bytes(n) -> str:
    """Human size. KB matters because the summary line (§5.3) reports real
    folder sizes, and a 70 KB folder of notes rendered as "0 MB", which reads
    as broken in the one line that is supposed to reassure the user they
    picked the right folder."""
    if n >= 1024 ** 3:
        return f"{n / (1024 ** 3):.1f} GB"
    if n >= 1024 ** 2:
        return f"{n / (1024 ** 2):.0f} MB"
    return f"{n / 1024:.0f} KB"


# ---------------------------------------------------------------------------
# The column guess
# ---------------------------------------------------------------------------
def guess_from_names(text_columns, samples) -> dict:
    """The column guess for a Hub dataset the app hasn't downloaded yet.

    Only column names and ONE sample value per column (datasets-server's
    /first-rows, spec §4.5) exist before Next, so sizing falls back to that
    one sample's length rather than a 100-row average. The RULE is the same
    one guess_columns runs against the full dataset at download time — both
    are choose_columns, so the picker can't prefill one thing before Next and
    another after.
    """
    return choose_columns(list(text_columns),
                          lambda c: len(samples.get(c, "") or ""))


def guess_from_parse(result) -> dict:
    """The live column guess for a local parse, or {} when there is nothing to
    guess (no parse, plain text with no columns, or a mixed-header folder —
    spec §4.4 shows no picker there at all).

    Guessed on the dataset with its synthetic 'text' column removed:
    local_dataset.py's structured readers always add one (a naive newline-join
    of every column, so ensure_text_column(choice=None) has something to fall
    back to) — but the whole point of the picker is letting the user choose
    AMONG the real columns, so the guess must see those, not short-circuit
    onto the join local_dataset.py already did.
    """
    if result is None or result.columns is None or result.mixed_headers:
        return {}
    ds = result.dataset
    if "text" in ds.column_names:
        ds = ds.remove_columns("text")
    try:
        return guess_columns(ds)
    except Exception:
        return {}


def local_columns(result):
    """(columns, samples) for the picker, off a local parse — `samples` being
    each column's first row value, clipped. ({}, []) shaped exactly like the
    Hub side so column_options doesn't need to know which source it got."""
    if result is None or result.columns is None or result.mixed_headers:
        return [], {}
    columns = list(result.columns)
    samples = {}
    if len(result.dataset):
        first = result.dataset[0]
        samples = {c: str(first.get(c, "") or "")[:200] for c in columns}
    return columns, samples


def column_options(columns, samples, choice) -> list:
    """Spec §4.2's checkbox-list source: one row per real column —
    {name, sample, ticked}. `choice` is the current override or, absent one,
    the guess; an instruct choice ticks its three named columns."""
    if not columns:
        return []
    choice = choice or {}
    ticked = set(choice.get("columns") or [])
    if choice.get("mode") == "instruct":
        ticked |= {c for c in (choice.get("prompt"), choice.get("context"),
                               choice.get("answer")) if c}
    return [{"name": c, "sample": samples.get(c, ""), "ticked": c in ticked}
            for c in columns]


def build_choice(mode, columns=(), prompt="", context="", answer="") -> dict:
    """The choice dict from the picker's raw UI state.

    Here rather than in DatasetStep.qml's JavaScript because "no third format"
    (§4.1) is a rule about the value config.json stores, and a view rebuilding
    it by hand is exactly how a third format appears.
    """
    if mode == "instruct":
        return {"mode": "instruct", "prompt": prompt or "",
                "context": context or None, "answer": answer or ""}
    return {"mode": "plain", "columns": list(columns)}


# ---------------------------------------------------------------------------
# Refusal, summary, notices
# ---------------------------------------------------------------------------
def block_reason(result, choice, ready=True):
    """None if the current local selection is good to advance from; otherwise
    NOT_READY or the exact blocking notice text (spec §1's two Yes-blocks
    rows). `ready` is "the parse we hold belongs to THIS selection and didn't
    fail" — a caller-side identity check, not a rule."""
    if not ready or result is None:
        return NOT_READY
    if result.columns is not None and not result.mixed_headers:
        choice = choice or {}
        if choice.get("mode") == "plain" and not choice.get("columns"):
            return "Pick at least one column to train on."
    return None


def summary_line(result) -> str:
    """The §5.3 summary line — 'examples', never 'rows'."""
    if result is None:
        return ""
    files = f"{result.n_files:,} file{'s' if result.n_files != 1 else ''}"
    examples = f"{result.n_rows:,} example{'s' if result.n_rows != 1 else ''}"
    return f"{files} · {human_bytes(result.total_bytes)} · {examples}"


def notices(result, error="", path="", choice=None, methods=()) -> list:
    """The §5.3 notice stack, ordered what stops you -> what costs you -> what
    merely happened. `path` is the parsed source, checked for still being
    there; `choice`/`methods` are what the lowercase-on-instruct guard (§6.7)
    needs."""
    if error:
        return [{"kind": "refusal", "text": error}]
    if result is None:
        return []
    out = []
    if result.total_bytes > HUNDRED_MB:
        out.append({"kind": "warning", "text": (
            f"This folder holds {human_bytes(result.total_bytes)} of text. "
            "Preparing it will take a while, and training on it will take a "
            "lot longer — that's normal, but it's worth knowing before you "
            "start.")})
    if result.encoding_notes:
        n = sum(result.encoding_notes.values())
        enc = next(iter(result.encoding_notes))
        out.append({"kind": "info", "text": (
            f"{n} file{'s were' if n != 1 else ' was'} not UTF-8 — read as "
            f"{enc}. If the preview looks like nonsense, re-save "
            f"{'them' if n != 1 else 'it'} as UTF-8.")})
    if result.mixed_headers:
        out.append({"kind": "info", "text":
            "These files have different columns, so BYLM picked the text "
            "in each one for you."})
    if "lowercase" in (methods or []) and (choice or {}).get("mode") == "instruct":
        out.append({"kind": "warning", "text":
            "Lowercasing turns off the question/answer formatting for "
            "this dataset."})
    if path and not Path(path).exists():
        out.append({"kind": "muted", "text": (
            f"The original file is no longer at {path}; your project keeps "
            "its own copy.")})
    if result.failures:
        n = len(result.failures)
        out.append({
            "kind": "collapsible",
            "text": f"▸ {n} file{'s' if n != 1 else ''} couldn't be read",
            "items": [{"name": name, "reason": reason}
                      for name, reason in result.failures],
        })
    return out


def filter_note(methods, result) -> str:
    """The §6.6 sentence for filters, which have no before/after to show.

    preview_preprocessing is string->string and dedup's effect is a row that
    ISN'T there, so it can only be reported in words. The count comes from the
    selection-time parse (§3.4) — never a fresh pass per click, which on a
    380 MB folder is what makes a step feel broken. A Hub dataset has no such
    parse (result is None), so it gets the sentence without a number rather
    than a number we'd have to go and earn.
    """
    if 'remove_duplicates' not in (methods or []):
        return ""
    if result is None:
        return " Duplicate rows will be removed."
    if not result.n_duplicates:
        return " No two rows in this dataset are exactly the same."
    return (f" Duplicate rows will be removed. {result.n_duplicates:,} of "
            f"{result.n_rows:,} rows in this dataset are duplicates.")
