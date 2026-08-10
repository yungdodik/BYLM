"""
Tests for backend/local_dataset.py — spec §9 items 1-7
(.scratch/custom-datasets/spec.md).
"""
import pytest

from backend.local_dataset import (
    ROW_BUDGET_CHARS,
    NO_SUPPORTED_FILES_MSG,
    list_files,
    load_local_dataset,
    _pack_text,
)


def _jsonl(path, rows):
    import json
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


# 1. Packing -----------------------------------------------------------------

def test_packing_stays_under_budget_no_split_no_empty_rows():
    paragraphs = [f"Paragraph {i}. " + ("word " * 20) for i in range(30)]
    text = "\n\n".join(paragraphs)
    rows = _pack_text(text)

    assert all(len(r) <= ROW_BUDGET_CHARS for r in rows)
    assert all(r.strip() for r in rows)          # no empty row
    for p in paragraphs:
        # every paragraph appears whole, in exactly one row
        assert sum(1 for r in rows if p.strip() in r) == 1


# 2. Heading cuts --------------------------------------------------------

def test_heading_forces_a_new_row_even_under_budget():
    text = "Intro paragraph, quite short.\n\n## A heading\n\nBody after heading."
    rows = _pack_text(text)

    assert len(rows) >= 2
    heading_row_idx = next(i for i, r in enumerate(rows) if "## A heading" in r)
    assert "Intro paragraph" not in rows[heading_row_idx]


# 3. Oversize unit --------------------------------------------------------

def test_oversize_paragraph_hard_splits_without_losing_text():
    sentence = "This is one sentence in a very long paragraph. "
    paragraph = sentence * 120     # ~5,000+ chars, no blank lines, no newline
    assert len(paragraph) > ROW_BUDGET_CHARS

    rows = _pack_text(paragraph)

    assert all(len(r) <= ROW_BUDGET_CHARS for r in rows)
    assert "".join(rows) == paragraph        # never truncate, never drop


# 4. Folder walk --------------------------------------------------------

def test_folder_walk_sorted_and_junk_skipped(tmp_path):
    (tmp_path / "b_dir").mkdir()
    (tmp_path / "a_dir").mkdir()
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("junk", encoding="utf-8")
    (tmp_path / "desktop.ini").write_text("junk", encoding="utf-8")
    (tmp_path / "picture.png").write_bytes(b"\x89PNG\r\n")
    (tmp_path / "a_dir" / "Z.txt").write_text("z file", encoding="utf-8")
    (tmp_path / "b_dir" / "a.txt").write_text("a file", encoding="utf-8")
    (tmp_path / "root.txt").write_text("root file", encoding="utf-8")

    files = list_files(tmp_path)
    rel = [str(f.relative_to(tmp_path)) for f in files]

    assert rel == sorted(rel, key=str.lower)
    assert not any("git" in r or "desktop.ini" in r or "png" in r for r in rel)
    assert len(rel) == 3

    result = load_local_dataset(tmp_path)
    assert result.n_rows == 3   # every file starts a new row


# 5. Encoding --------------------------------------------------------

def test_cp1251_file_reads_and_random_bytes_skipped(tmp_path):
    good = tmp_path / "russian.txt"
    russian_text = "Привет мир, это тестовый файл с русским текстом. " * 20
    good.write_bytes(russian_text.encode("cp1251"))
    bad = tmp_path / "binary.txt"
    bad.write_bytes(bytes(range(256)) * 4)   # not valid text in any codec

    result = load_local_dataset(tmp_path)

    assert result.n_files == 1
    assert result.n_rows >= 1
    assert any("Привет" in ex["text"] for ex in result.dataset)
    assert len(result.failures) == 1
    assert result.failures[0][0] == "binary.txt"
    assert result.encoding_notes  # the cp1251 guess was recorded


# 6. CSV --------------------------------------------------------

def test_semicolon_bom_csv_yields_right_columns(tmp_path):
    csv_path = tmp_path / "export.csv"
    content = "id;name;note\n1;Alice;hello there\n2;Bob;another row here\n"
    csv_path.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))

    result = load_local_dataset(csv_path)

    assert result.columns == ["id", "name", "note"]
    assert len(result.columns) > 1
    first = result.dataset[0]
    assert "﻿id" not in first
    assert first["id"] == "1"
    assert first["name"] == "Alice"


# 7. Failure isolation --------------------------------------------------------

def test_one_bad_file_among_three_is_isolated(tmp_path):
    (tmp_path / "good1.txt").write_text("first good file", encoding="utf-8")
    (tmp_path / "good2.txt").write_text("second good file", encoding="utf-8")
    (tmp_path / "bad.txt").write_bytes(bytes(range(256)) * 4)

    result = load_local_dataset(tmp_path)

    assert result.n_files == 2
    assert len(result.failures) == 1
    assert result.failures[0][0] == "bad.txt"


def test_no_supported_files_refusal(tmp_path):
    (tmp_path / "notes.png").write_bytes(b"\x89PNG\r\n")

    with pytest.raises(ValueError, match="This folder has no files BYLM can read"):
        load_local_dataset(tmp_path)


def test_mixed_extension_folder_loads_with_uniform_text_schema(tmp_path):
    (tmp_path / "notes.txt").write_text(
        "Hello world.\n\nSecond paragraph here.", encoding="utf-8")
    (tmp_path / "data.csv").write_text(
        "id,body\n1,some writing here\n2,more writing", encoding="utf-8")
    (tmp_path / "rec.jsonl").write_text(
        '{"a":"json text one"}\n{"a":"json text two"}\n', encoding="utf-8")

    result = load_local_dataset(tmp_path)

    assert result.n_files == 3
    assert result.failures == []
    # notes.txt packs to 1 row, data.csv to 2 rows, rec.jsonl to 2 rows
    assert result.n_rows == 5
    assert all(ex["text"].strip() for ex in result.dataset)
    assert set(result.dataset.column_names) == {"text"}


def test_all_files_failed_refusal(tmp_path):
    (tmp_path / "bad1.txt").write_bytes(bytes(range(256)) * 4)
    (tmp_path / "bad2.txt").write_bytes(bytes(range(256)) * 4)

    with pytest.raises(ValueError) as exc_info:
        load_local_dataset(tmp_path)

    assert str(exc_info.value) != NO_SUPPORTED_FILES_MSG
    assert "doesn't look like text" in str(exc_info.value)


def test_jsonl_rows_with_different_keys_still_load(tmp_path):
    """A .jsonl line is free to carry different keys than its neighbour. Its
    "header" is only line one's, so rows are projected onto the planned
    column set — without that, Arrow rejects the build and the user is told
    their perfectly good file has "no writing in them"."""
    f = tmp_path / "mixed.jsonl"
    _jsonl(f, [{"text": "first shape row"},
               {"title": "T", "body": "second shape row"},
               {"a": "third", "b": "shape", "c": "row"}] * 4)

    result = load_local_dataset(f)

    assert result.n_rows == 12
    texts = [ex["text"] for ex in result.dataset]
    assert "second shape row" in texts[1]
    assert "third" in texts[2] and "row" in texts[2]


def test_lists_and_dicts_never_reach_text_as_python_repr(tmp_path):
    """Chat logs and list columns must save their writing, not their repr —
    'text' holding "[{'role': 'user', ...}]" teaches the model to write
    Python."""
    f = tmp_path / "chat.jsonl"
    _jsonl(f, [{"messages": [{"role": "user", "content": "Where is the key?"},
                             {"role": "assistant", "content": "Under the mat."}],
                "turns": ["one turn", "another turn"],
                "score": 7}] * 3)

    text = load_local_dataset(f).dataset[0]["text"]

    assert "Where is the key?" in text and "Under the mat." in text
    assert "one turn" in text and "another turn" in text
    assert "'role'" not in text and "[" not in text and "{" not in text
    assert "7" in text                      # a number still stringifies
    assert "assistant" not in text          # the role label is not writing


def test_single_unsupported_file_is_not_called_a_folder(tmp_path):
    f = tmp_path / "notes.pdf"
    f.write_text("not a supported format", encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        load_local_dataset(f)

    assert "folder" not in str(exc_info.value)
    assert str(exc_info.value) != NO_SUPPORTED_FILES_MSG


def test_utf8_bom_does_not_leak_into_the_first_row(tmp_path):
    """U+FEFF is category Cf, so no downstream cleaner removes it — the only
    place to drop it is the decode."""
    txt = tmp_path / "bom.txt"
    txt.write_bytes(b"\xef\xbb\xbf" + b"First paragraph of the file.")
    data = tmp_path / "bom.jsonl"
    data.write_bytes(b"\xef\xbb\xbf" + b'{"text": "First json row."}\n')

    assert not load_local_dataset(txt).dataset[0]["text"].startswith("﻿")
    assert not load_local_dataset(data).dataset[0]["text"].startswith("﻿")


def test_mixed_extension_folder_reports_no_columns_to_pick(tmp_path):
    """Rows from a .txt + .csv folder are {'text'} only, so there is nothing
    to pick. Reporting the csv's header here put columns in the picker that
    the dataset hasn't got, and choosing one blew up on Next."""
    (tmp_path / "notes.txt").write_text("Some writing here.", encoding="utf-8")
    (tmp_path / "data.csv").write_text("title,body\nT,Some more writing.\n",
                                       encoding="utf-8")

    result = load_local_dataset(tmp_path)

    assert result.columns is None
    assert set(result.dataset.column_names) == {"text"}


def test_a_reparse_is_never_served_from_the_previous_build(tmp_path):
    """An edit that doesn't change the file's length must still be seen, and
    the fields the row generator fills must survive a second parse — a cache
    hit silently emptied failures, encodings and the duplicate count."""
    f = tmp_path / "a.csv"
    before = "title,body\nT1,Aaaa writing that is long enough.\n"
    f.write_text(before, encoding="utf-8")
    assert "Aaaa" in load_local_dataset(f).dataset[0]["text"]

    after = "title,body\nT1,Bbbb writing that is long enough.\n"
    assert len(after) == len(before)
    f.write_text(after, encoding="utf-8")
    result = load_local_dataset(f)

    assert "Bbbb" in result.dataset[0]["text"]
    assert result.columns == ["title", "body"]      # not emptied by a cache hit


def test_duplicate_rows_counted_during_the_one_parse(tmp_path):
    """n_duplicates feeds the §6.6 preprocess note, which must never cost a
    second pass over the data — so it is counted during the single selection
    parse. Two identical files produce one duplicate row, not two."""
    body = "Repeated document body."
    (tmp_path / "a.txt").write_text(body, encoding="utf-8")
    (tmp_path / "copy.txt").write_text(body, encoding="utf-8")
    (tmp_path / "c.txt").write_text("Something different.", encoding="utf-8")

    result = load_local_dataset(tmp_path)

    assert result.n_rows == 3
    assert result.n_duplicates == 1

    # Distinct rows must not be counted as duplicates just because one file
    # split into many — the count is about text, not row provenance.
    other = tmp_path / "sub"
    other.mkdir()
    (other / "big.txt").write_text(
        "\n\n".join(f"Paragraph {i} " + "with enough text to matter. " * 15
                    for i in range(6)), encoding="utf-8")
    assert load_local_dataset(other).n_duplicates == 0
