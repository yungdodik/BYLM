"""backend/dataset_choice.py — the Dataset step's rules, with no Qt anywhere.

The point of this file: every rule the step enforces ("does this folder
produce a refusal, and which message", "which columns come up ticked", "what
does the notice stack say and in what order") is a pure function of plain
data, so it is tested as plain data — no `app` fixture, no temp project, no
off-thread parse, no event loop. If any test here needs one, the seam moved
to the wrong place.
"""
from collections import Counter

import pytest

from backend import dataset_choice as dc
from backend.local_dataset import LocalLoadResult


def make_result(**kw):
    """A LocalLoadResult with plausible defaults. `dataset` stays None: only
    guess_from_parse/local_columns look at it, and those tests fill it in."""
    fields = dict(dataset=None, n_files=1, n_rows=10, total_bytes=4096,
                  failures=[], encoding_notes=Counter(), columns=None,
                  mixed_headers=False, n_duplicates=0)
    fields.update(kw)
    return LocalLoadResult(**fields)


# ---------------------------------------------------------------------------
# The column guess
# ---------------------------------------------------------------------------
def test_guess_from_names_familiar_name_wins():
    assert dc.guess_from_names(
        ["id", "text"], {"id": "42", "text": "a real sentence of writing"}
    ) == {"mode": "plain", "columns": ["text"]}


def test_guess_from_names_instruct_needs_both_halves():
    samples = {"instruction": "Summarise this", "input": "some context",
               "output": "the summary"}
    assert dc.guess_from_names(list(samples), samples) == {
        "mode": "instruct", "prompt": "instruction", "context": "input",
        "answer": "output"}
    # A prompt with no answer column is NOT instruct — it falls through to the
    # join, exactly as the post-download guess does (openai_humaneval).
    del samples["output"]
    assert dc.guess_from_names(list(samples), samples)["mode"] == "plain"


def test_guess_from_names_drops_id_like_columns():
    # >= 20 chars is writing, under it is an id or a label.
    choice = dc.guess_from_names(
        ["task_id", "solution"],
        {"task_id": "HumanEval/0", "solution": "x" * 40})
    assert choice == {"mode": "plain", "columns": ["solution"]}


def test_guess_from_names_all_short_keeps_the_longest():
    choice = dc.guess_from_names(["a", "b"], {"a": "hi", "b": "hello"})
    assert choice == {"mode": "plain", "columns": ["b"]}


def test_guess_from_names_and_guess_columns_are_one_rule():
    """The pre-download guess and the post-download guess must agree, or the
    picker prefills one thing before Next and another after."""
    from datasets import Dataset

    from backend.dataset_preprocessor import guess_columns

    rows = {"instruction": ["Summarise this passage please"] * 4,
            "input": ["a paragraph of context here"] * 4,
            "output": ["the summarised answer text"] * 4}
    samples = {c: v[0] for c, v in rows.items()}
    assert dc.guess_from_names(list(rows), samples) == guess_columns(
        Dataset.from_dict(rows))


def test_guess_from_parse_ignores_the_synthetic_text_column():
    """local_dataset's structured readers add a naive joined 'text' column.
    The picker exists to choose among the REAL columns, so the guess must not
    short-circuit onto that join."""
    from datasets import Dataset

    ds = Dataset.from_dict({
        "question": ["what is the capital of France?"] * 3,
        "answer": ["Paris, and it has been for a while"] * 3,
        "text": ["question\n\nanswer joined together"] * 3,
    })
    result = make_result(dataset=ds, columns=["question", "answer"])
    assert dc.guess_from_parse(result) == {
        "mode": "instruct", "prompt": "question", "context": None,
        "answer": "answer"}


@pytest.mark.parametrize("result", [
    None,
    make_result(columns=None),                       # plain text: no columns
    make_result(columns=["a"], mixed_headers=True),  # §4.4: no picker at all
])
def test_guess_from_parse_nothing_to_guess(result):
    assert dc.guess_from_parse(result) == {}
    assert dc.local_columns(result) == ([], {})


# ---------------------------------------------------------------------------
# Column options + the choice dict
# ---------------------------------------------------------------------------
def test_column_options_ticks_the_choice():
    rows = dc.column_options(
        ["a", "b", "c"], {"a": "sample a", "b": "sample b"},
        {"mode": "plain", "columns": ["a", "c"]})
    assert rows == [
        {"name": "a", "sample": "sample a", "ticked": True},
        {"name": "b", "sample": "sample b", "ticked": False},
        {"name": "c", "sample": "", "ticked": True},
    ]


def test_column_options_ticks_all_three_instruct_columns():
    rows = dc.column_options(
        ["q", "ctx", "a", "meta"], {},
        {"mode": "instruct", "prompt": "q", "context": "ctx", "answer": "a"})
    assert [r["name"] for r in rows if r["ticked"]] == ["q", "ctx", "a"]


def test_column_options_no_columns_is_no_rows():
    assert dc.column_options([], {"a": "x"}, {"mode": "plain", "columns": ["a"]}) == []


def test_build_choice_is_the_one_format():
    assert dc.build_choice("plain", ["a", "b"]) == {
        "mode": "plain", "columns": ["a", "b"]}
    assert dc.build_choice("instruct", [], "q", "ctx", "a") == {
        "mode": "instruct", "prompt": "q", "context": "ctx", "answer": "a"}
    # An unset context is None, never "" — that is what ensure_text_column
    # reads as "this dataset has no context column".
    assert dc.build_choice("instruct", [], "q", "", "a")["context"] is None


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------
def test_block_reason_not_ready():
    assert dc.block_reason(make_result(), {}, ready=False) == dc.NOT_READY
    assert dc.block_reason(None, {}, ready=True) == dc.NOT_READY


def test_block_reason_needs_a_ticked_column():
    result = make_result(columns=["a", "b"])
    assert dc.block_reason(result, {"mode": "plain", "columns": []}) == (
        "Pick at least one column to train on.")
    assert dc.block_reason(result, {"mode": "plain", "columns": ["a"]}) is None
    # Instruct mode has no checkbox list to empty.
    assert dc.block_reason(result, {"mode": "instruct", "prompt": "a",
                                    "answer": "b"}) is None


def test_block_reason_no_picker_never_blocks():
    """Plain text and mixed-header folders show no picker (§4.4), so an empty
    choice there is normal, not a refusal."""
    assert dc.block_reason(make_result(columns=None), {}) is None
    assert dc.block_reason(
        make_result(columns=["a"], mixed_headers=True), {}) is None


# ---------------------------------------------------------------------------
# The summary line (§5.3)
# ---------------------------------------------------------------------------
def test_summary_line_says_examples_and_pluralises():
    assert dc.summary_line(make_result(
        n_files=1204, n_rows=12450, total_bytes=380 * 1024 * 1024)
    ) == "1,204 files · 380 MB · 12,450 examples"
    assert dc.summary_line(make_result(n_files=1, n_rows=1, total_bytes=70 * 1024)
                           ) == "1 file · 70 KB · 1 example"
    assert dc.summary_line(None) == ""


def test_human_bytes_never_says_zero_mb_for_a_real_folder():
    assert dc.human_bytes(70 * 1024) == "70 KB"
    assert dc.human_bytes(2 * 1024 ** 3) == "2.0 GB"


# ---------------------------------------------------------------------------
# The notice stack (§5.3 ordering: refusal -> warning -> info -> muted)
# ---------------------------------------------------------------------------
def test_notices_error_is_the_only_notice():
    assert dc.notices(make_result(failures=[("a.txt", "nope")]),
                      error="This folder has no files BYLM can read.") == [
        {"kind": "refusal", "text": "This folder has no files BYLM can read."}]


def test_notices_clean_dataset_says_nothing():
    assert dc.notices(make_result(), path=__file__) == []


def test_notices_hundred_mb_threshold():
    assert dc.notices(make_result(total_bytes=dc.HUNDRED_MB), path=__file__) == []
    over = dc.notices(make_result(total_bytes=dc.HUNDRED_MB + 1), path=__file__)
    assert over[0]["kind"] == "warning" and "holds 100 MB of text" in over[0]["text"]


def test_notices_order_and_content():
    result = make_result(
        total_bytes=2 * 1024 ** 3,
        encoding_notes=Counter({"cp1250": 12}),
        columns=["a"], mixed_headers=True,
        failures=[("a.txt", "broken"), ("b/c.txt", "also broken"),
                  ("d.txt", "broken too")])
    out = dc.notices(result, path="Z:/gone/away.txt",
                     choice={"mode": "instruct", "prompt": "q", "answer": "a"},
                     methods=["lowercase"])
    assert [n["kind"] for n in out] == [
        "warning",      # 100 MB
        "info",         # encoding guess
        "info",         # mixed headers
        "warning",      # lowercase-on-instruct
        "muted",        # dead path
        "collapsible",  # the failure list
    ]
    assert "2.0 GB" in out[0]["text"]
    assert "12 files were not UTF-8 — read as cp1250" in out[1]["text"]
    assert "different columns" in out[2]["text"]
    assert "Lowercasing turns off" in out[3]["text"]
    assert "Z:/gone/away.txt" in out[4]["text"]
    assert out[5]["text"] == "▸ 3 files couldn't be read"
    assert out[5]["items"][1] == {"name": "b/c.txt", "reason": "also broken"}


def test_notices_singular_file_wordings():
    out = dc.notices(make_result(encoding_notes=Counter({"cp1251": 1}),
                                 failures=[("a.txt", "broken")]), path=__file__)
    assert out[0]["text"].startswith("1 file was not UTF-8")
    assert "re-save it as UTF-8" in out[0]["text"]
    assert out[1]["text"] == "▸ 1 file couldn't be read"


def test_notices_lowercase_guard_only_fires_on_instruct():
    result = make_result()
    assert dc.notices(result, path=__file__, methods=["lowercase"],
                      choice={"mode": "plain", "columns": ["a"]}) == []
    assert dc.notices(result, path=__file__, methods=[],
                      choice={"mode": "instruct", "prompt": "q",
                              "answer": "a"}) == []


def test_notices_no_parse_is_no_notices():
    assert dc.notices(None) == []


# ---------------------------------------------------------------------------
# The filter note (§6.6)
# ---------------------------------------------------------------------------
def test_filter_note_only_for_dedup():
    assert dc.filter_note(["lowercase"], make_result(n_duplicates=5)) == ""
    assert dc.filter_note([], None) == ""


def test_filter_note_counts_come_from_the_selection_parse():
    assert dc.filter_note(["remove_duplicates"],
                          make_result(n_rows=12450, n_duplicates=412)) == (
        " Duplicate rows will be removed. 412 of 12,450 rows in this dataset "
        "are duplicates.")
    assert dc.filter_note(["remove_duplicates"], make_result(n_duplicates=0)) == (
        " No two rows in this dataset are exactly the same.")
    # A Hub dataset has no parse: the sentence, without a number we'd have to
    # go and earn.
    assert dc.filter_note(["remove_duplicates"], None) == (
        " Duplicate rows will be removed.")
