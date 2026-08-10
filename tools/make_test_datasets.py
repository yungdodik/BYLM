"""Generate synthetic edge-case datasets for the custom-dataset feature, then
run each one through the real chain (load_local_dataset -> ensure_text_column
-> preprocess_dataset) and report what happened.

    py -3.13 tools/make_test_datasets.py          # generate + check
    py -3.13 tools/make_test_datasets.py --gen    # generate only
    py -3.13 tools/make_test_datasets.py --check  # check only

Everything lands in test_datasets/ (git-ignored):
    files/    point the app at ONE of these
    folders/  point the app at one of these WHOLE folders

Every name reads  NN_what-it-is__expect_what-should-happen.ext, so the file
name alone says what you're testing and what a pass looks like.
"""
import json
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / 'test_datasets'
FILES = OUT / 'files'
FOLDERS = OUT / 'folders'


def w(path: Path, text: str, encoding: str = 'utf-8'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode(encoding))


def wb(path: Path, raw: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def jsonl(rows) -> str:
    return '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n'


# ----------------------------------------------------------------- generate

def generate():
    if OUT.exists():
        shutil.rmtree(OUT)
    FILES.mkdir(parents=True)
    FOLDERS.mkdir(parents=True)

    # -- 0x  plain text / markdown ------------------------------------------
    w(FILES / '01_plain_prose__expect_loads_and_packs_into_rows.txt',
      '\n\n'.join(f"Paragraph {i}. The moon tastes of copper wire and old "
                  f"receipts, which is why the bakery closes at noon." for i in range(1, 12)))

    w(FILES / '02_empty_file__expect_friendly_no_writing_error.txt', '')

    w(FILES / '03_whitespace_only__expect_friendly_no_writing_error.txt',
      '   \n\n\t\t\n   \n' * 20)

    w(FILES / '04_one_giant_line_no_spaces__expect_hard_char_split_no_data_loss.txt',
      'x' * 5000)

    w(FILES / '05_single_long_paragraph__expect_split_at_sentence_ends.txt',
      ' '.join(f"Sentence number {i} says nothing useful at all." for i in range(1, 120)))

    w(FILES / '06_crlf_line_endings_no_trailing_newline__expect_same_rows_as_lf.txt',
      '\r\n\r\n'.join(f"Windows paragraph {i} ends with a carriage return." for i in range(1, 15)).rstrip())

    w(FILES / '07_markdown_headings__expect_heading_starts_a_new_row.md',
      '\n\n'.join([f"{'#' * ((i % 6) + 1)} Heading {i}\n\nBody text for section {i}. "
                   f"It rambles a little but stays short." for i in range(1, 15)]))

    w(FILES / '08_markdown_code_fences_and_tables__expect_no_crash_rows_may_be_ugly.md',
      "# Doc\n\n```python\ndef f(x):\n    return x  # <not html>\n```\n\n"
      "| a | b |\n|---|---|\n| 1 | 2 |\n\n" * 6)

    w(FILES / '09_emoji_rtl_zerowidth_combining__expect_survives_unicode_normalize.txt',
      '\n\n'.join([
          "Emoji row 👨‍👩‍👧‍👦 family, flag 🇺🇦, skin tone 👍🏽.",
          "Arabic RTL: مرحبا بالعالم هذا نص تجريبي طويل بعض الشيء.",
          "Zero​width​spaces​everywhere​in​this​row.",
          "Combining accents: é vs é should become identical after NFC.",
          "Fullwidth digits １２３４ must NOT fold to 1234 (NFC, not NFKC).",
      ] * 4))

    w(FILES / '10_control_chars_and_nulls__expect_invisible_chars_stripped.txt',
      '\n\n'.join(f"Row {i} has a bell \x07 a vertical tab \x0b and a null \x00 in it."
                  for i in range(1, 12)))

    # -- 1x  encodings / not-really-text ------------------------------------
    w(FILES / '11_utf8_with_bom__expect_bom_not_leaking_into_first_row.txt',
      '﻿First paragraph after a byte order mark.\n\n' +
      '\n\n'.join(f"Body paragraph {i}." for i in range(1, 10)))

    w(FILES / '12_utf16le_bom__expect_encoding_guessed_and_reported.txt',
      '\n\n'.join(f"UTF-16 paragraph {i}, encoded little endian with a BOM."
                  for i in range(1, 12)), encoding='utf-16')

    w(FILES / '13_latin1_accents__expect_encoding_guessed_not_garbled.txt',
      '\n\n'.join(f"Paragraphe {i} : la crème brûlée coûte très cher à Noël."
                  for i in range(1, 15)), encoding='latin-1')

    w(FILES / '14_cp1251_cyrillic__expect_encoding_guessed_not_garbled.txt',
      '\n\n'.join(f"Абзац номер {i}. Здесь написано что-то бессмысленное, но по-русски."
                  for i in range(1, 15)), encoding='cp1251')

    # A real PNG header + noise, renamed .txt: decodes as nothing.
    wb(FILES / '15_png_renamed_as_txt__expect_skipped_with_not_text_message.txt',
       b'\x89PNG\r\n\x1a\n' + struct.pack('>I', 13) + b'IHDR' + bytes(range(256)) * 8)

    wb(FILES / '16_truncated_utf8_midcharacter__expect_skipped_or_guessed_never_crash.txt',
       'Valid start of file. '.encode('utf-8') * 20 + '中文'.encode('utf-8')[:-1])

    # -- 2x  csv / tsv ------------------------------------------------------
    w(FILES / '20_csv_comma_two_text_columns__expect_columns_joined_per_row.csv',
      'title,body\n' + '\n'.join(
          f'"Title {i}","Body {i}: a sentence that is long enough to look like writing."'
          for i in range(1, 20)))

    w(FILES / '21_csv_semicolon_delimiter__expect_delimiter_sniffed.csv',
      'title;body\n' + '\n'.join(
          f'Title {i};Body {i} written with semicolons as the separator character.'
          for i in range(1, 20)))

    w(FILES / '22_tsv_tabs__expect_delimiter_sniffed.tsv',
      'title\tbody\n' + '\n'.join(
          f'Title {i}\tBody {i} written with tab separators between the fields.'
          for i in range(1, 20)))

    w(FILES / '23_csv_quoted_newlines_and_commas__expect_quotes_respected.csv',
      'note,author\n' + '\n'.join(
          f'"Line one of note {i},\nline two of note {i}, with, commas","Author {i}"'
          for i in range(1, 15)))

    w(FILES / '24_csv_duplicate_header_names__expect_no_crash_dup_column_collapses.csv',
      'text,text,other\n' + '\n'.join(
          f'First value {i} here,Second value {i} here,Third value {i} here'
          for i in range(1, 15)))

    w(FILES / '25_csv_ragged_rows_extra_and_missing_fields__expect_no_crash.csv',
      'a,b,c\n' + '\n'.join([
          'one value here,two value here,three value here',
          'short row only two fields,second field',
          'long row,with,three,and,two,extra,fields',
          'trailing commas,,',
      ] * 5))

    w(FILES / '26_csv_header_only_no_rows__expect_friendly_no_writing_error.csv',
      'title,body\n')

    w(FILES / '27_csv_no_header_data_row_becomes_header__expect_first_row_lost.csv',
      '\n'.join(f'Data row {i} first field,Data row {i} second field' for i in range(1, 15)))

    w(FILES / '28_csv_numeric_and_id_columns_only__expect_no_writing_error.csv',
      'id,score,label\n' + '\n'.join(f'HumanEval/{i},{i * 0.5},python' for i in range(1, 30)))

    w(FILES / '29_csv_one_cell_over_row_budget__expect_hard_split_into_pieces.csv',
      'body\n' + '"%s"\n' % ('A very long cell. ' * 300))

    w(FILES / '30_csv_blank_cells_and_whitespace__expect_blank_rows_dropped.csv',
      'a,b\n' + '\n'.join(['  ,  ', ',', 'Real content in row here for training.,and more text'] * 8))

    # -- 3x  json / jsonl ---------------------------------------------------
    w(FILES / '31_json_array_of_objects_instruct_shape__expect_instruct_template.json',
      json.dumps([{'instruction': f'Explain concept {i} to a beginner.',
                   'input': f'Context snippet {i}.' if i % 3 else '',
                   'output': f'Concept {i} is simply the way the pipe hums at night.'}
                  for i in range(1, 25)], indent=2))

    w(FILES / '32_json_single_object_not_a_list__expect_one_row.json',
      json.dumps({'title': 'Only object', 'body': 'A single JSON object, not wrapped in a list, '
                                                  'which should still produce one usable row.'}))

    w(FILES / '33_json_array_of_bare_strings__expect_no_rows_friendly_error.json',
      json.dumps([f'Bare string number {i}, not an object.' for i in range(1, 20)]))

    w(FILES / '34_json_empty_array__expect_friendly_no_writing_error.json', '[]')

    w(FILES / '35_json_nested_objects_and_arrays__expect_stringified_not_crash.json',
      json.dumps([{'id': i,
                   'meta': {'tags': ['a', 'b'], 'nested': {'deep': i}},
                   'body': f'Row {i} has a nested metadata object beside its writing.'}
                  for i in range(1, 20)], indent=2))

    w(FILES / '36_json_malformed_syntax__expect_named_read_failure_not_crash.json',
      '[{"a": 1,}, {"b": }]')

    w(FILES / '37_jsonl_uniform_keys__expect_clean_load.jsonl',
      jsonl([{'prompt': f'Question {i}?', 'response': f'Answer {i}, delivered flatly.'}
             for i in range(1, 25)]))

    w(FILES / '38_jsonl_keys_differ_per_line__expect_no_arrow_schema_crash.jsonl',
      jsonl([{'text': f'Row {i} plain.'} if i % 3 == 0 else
             {'title': f'T{i}', 'body': f'Row {i} has different keys than its neighbours.'}
             if i % 3 == 1 else
             {'a': f'Row {i}', 'b': f'more {i}', 'c': f'and more {i}'}
             for i in range(1, 25)]))

    w(FILES / '39_jsonl_one_bad_line_in_the_middle__expect_whole_file_fails_gracefully.jsonl',
      jsonl([{'text': f'Good row {i} with enough writing to count.'} for i in range(1, 10)])
      + '{"text": "unterminated\n'
      + jsonl([{'text': f'Good row {i} after the bad one.'} for i in range(10, 20)]))

    w(FILES / '40_jsonl_blank_lines_and_trailing_newlines__expect_ignored.jsonl',
      '\n\n' + jsonl([{'text': f'Row {i} surrounded by blank lines.'} for i in range(1, 15)])
      .replace('\n', '\n\n') + '\n\n\n')

    w(FILES / '41_jsonl_chat_messages_list_of_dicts__expect_clear_unsupported_message.jsonl',
      jsonl([{'messages': [{'role': 'user', 'content': f'Hi {i}'},
                           {'role': 'assistant', 'content': f'Hello {i}'}]}
             for i in range(1, 20)]))

    w(FILES / '42_jsonl_text_column_holds_numbers__expect_named_text_but_unusable_error.jsonl',
      jsonl([{'text': i * 1000} for i in range(1, 20)]))

    w(FILES / '43_jsonl_nulls_and_empty_strings__expect_blank_rows_dropped.jsonl',
      jsonl([{'text': None, 'note': ''} if i % 2 else
             {'text': f'Row {i} actually has writing in it, unlike its neighbour.', 'note': 'x'}
             for i in range(1, 25)]))

    w(FILES / '44_jsonl_instruct_every_answer_blank__expect_named_blank_answer_error.jsonl',
      jsonl([{'instruction': f'Do thing {i} carefully and then report back.', 'output': '   '}
             for i in range(1, 20)]))

    w(FILES / '45_jsonl_list_of_strings_column__expect_turns_joined_into_text.jsonl',
      jsonl([{'turns': [f'Turn one of row {i}.', f'Turn two of row {i}.']} for i in range(1, 20)]))

    w(FILES / '46_jsonl_already_contains_response_marker__expect_instruct_flag_true.jsonl',
      jsonl([{'text': f'### Instruction: Task {i} ### Response: Answer {i}.'} for i in range(1, 20)]))

    w(FILES / '47_jsonl_html_and_urls__expect_stripped_when_those_options_on.jsonl',
      jsonl([{'text': f'<p>Row {i} &amp; friends</p> visit https://example.com/{i} '
                      f'<script>alert({i})</script> for more.'} for i in range(1, 20)]))

    w(FILES / '48_jsonl_exact_duplicate_rows__expect_dedup_counts_and_removes.jsonl',
      jsonl([{'text': 'The very same sentence repeated over and over again.'} for _ in range(30)]))

    w(FILES / '49_jsonl_near_duplicates_case_and_spacing__expect_dedup_only_after_cleaning.jsonl',
      jsonl([{'text': ['A Sentence   With Odd Spacing.', 'a sentence with odd spacing.',
                       'A SENTENCE WITH ODD SPACING.  '][i % 3]} for i in range(30)]))

    # -- 4x  xlsx -----------------------------------------------------------
    try:
        from openpyxl import Workbook
    except ImportError:
        print('openpyxl missing - skipping xlsx cases')
    else:
        wbk = Workbook()
        ws = wbk.active
        ws.append(['title', 'body'])
        for i in range(1, 20):
            ws.append([f'Title {i}', f'Body {i} is long enough to look like real writing here.'])
        wbk.save(FILES / '50_xlsx_simple_two_columns__expect_clean_load.xlsx')

        wbk = Workbook()
        ws = wbk.active
        ws.title = 'first'
        ws.append(['body'])
        ws.append(['Only the ACTIVE sheet is read - this row should appear.'])
        second = wbk.create_sheet('second')
        second.append(['body'])
        second.append(['This row lives on sheet two and should NOT appear.'])
        wbk.save(FILES / '51_xlsx_two_sheets__expect_only_active_sheet_read.xlsx')

        wbk = Workbook()
        ws = wbk.active
        ws.append(['id', None, 'body'])      # a blank header cell
        for i in range(1, 12):
            ws.append([i, None, f'Row {i} sits beside an unnamed column.'])
        ws.append([99, None, None])          # fully blank text row
        ws['E20'] = '=SUM(A2:A5)'            # formula, never calculated
        wbk.save(FILES / '52_xlsx_blank_header_nulls_and_formula__expect_no_crash.xlsx')

        wbk = Workbook()
        wbk.active.append(['title', 'body'])   # header only, no data rows
        wbk.save(FILES / '53_xlsx_header_only__expect_friendly_no_writing_error.xlsx')

    # -- 5x  odd names / unsupported ----------------------------------------
    w(FILES / '54_uppercase_extension__expect_still_recognised.TXT',
      '\n\n'.join(f'Row {i} in a file whose extension is shouting.' for i in range(1, 12)))

    w(FILES / '55_имя_файла_на_кириллице_with spaces__expect_loads.txt',
      '\n\n'.join(f'Row {i} in a file with a non-ASCII name and spaces.' for i in range(1, 12)))

    w(FILES / '56_unsupported_extension__expect_refused_as_unreadable.pdf',
      'Not actually a PDF, and the extension is not on the supported list anyway.')

    # -- folders ------------------------------------------------------------
    f = FOLDERS / 'F01_mixed_txt_and_csv__expect_text_only_rows_no_schema_crash'
    w(f / 'a.txt', '\n\n'.join(f'Text file paragraph {i}.' for i in range(1, 10)))
    w(f / 'b.csv', 'title,body\n' + '\n'.join(f'T{i},Body {i} with enough words to count.'
                                              for i in range(1, 10)))

    f = FOLDERS / 'F02_csvs_identical_headers__expect_columns_kept'
    for n in 'abc':
        w(f / f'{n}.csv', 'title,body\n' + '\n'.join(
            f'Title {n}{i},Body {n}{i} long enough to read as writing.' for i in range(1, 10)))

    f = FOLDERS / 'F03_csvs_different_headers__expect_mixed_headers_warning'
    w(f / 'a.csv', 'title,body\n' + '\n'.join(f'T{i},Body {i} of the first shape.' for i in range(1, 10)))
    w(f / 'b.csv', 'question,answer\n' + '\n'.join(f'Q{i},Answer {i} of the second shape.' for i in range(1, 10)))

    f = FOLDERS / 'F04_nested_subfolders_and_junk__expect_junk_silently_skipped'
    w(f / 'top.txt', '\n\n'.join(f'Top level paragraph {i}.' for i in range(1, 8)))
    w(f / 'sub' / 'deep' / 'deeper' / 'buried.md', '# Buried\n\nBuried body text goes here.\n')
    w(f / '.hidden' / 'secret.txt', 'Should never be read.')
    w(f / '.gitignore', '*.pyc')
    w(f / 'desktop.ini', '[.ShellClassInfo]')
    w(f / 'Thumbs.db', 'binary-ish')
    w(f / 'notes.pdf', 'unsupported extension')
    w(f / 'image.png', 'unsupported extension')

    f = FOLDERS / 'F05_no_supported_files__expect_friendly_nothing_readable_error'
    w(f / 'a.pdf', 'x')
    w(f / 'b.docx', 'x')
    w(f / 'sub' / 'c.png', 'x')

    f = FOLDERS / 'F06_completely_empty_folder__expect_friendly_nothing_readable_error'
    (f / 'sub').mkdir(parents=True, exist_ok=True)

    f = FOLDERS / 'F07_all_files_unreadable_binary__expect_first_failure_reported'
    for n in 'abc':
        wb(f / f'{n}.txt', b'\x89PNG\r\n\x1a\n' + bytes(range(256)) * 4)

    f = FOLDERS / 'F08_one_bad_file_among_good__expect_partial_load_with_failure_note'
    for n in 'ab':
        w(f / f'{n}.txt', '\n\n'.join(f'Good paragraph {n}{i}.' for i in range(1, 10)))
    wb(f / 'broken.txt', b'\x89PNG\r\n\x1a\n' + bytes(range(256)) * 4)
    w(f / 'empty.txt', '')

    f = FOLDERS / 'F09_duplicates_across_files__expect_duplicate_count_reported'
    for n in 'abcd':   # four byte-identical files -> three duplicate rows
        w(f / f'{n}.txt', 'The identical paragraph that appears in every single file.')
    w(f / 'unique.txt', 'A paragraph that appears exactly once in the whole folder.')

    f = FOLDERS / 'F10_every_file_empty__expect_friendly_no_writing_error'
    for n in 'abc':
        w(f / f'{n}.txt', '   \n\n')

    f = FOLDERS / 'F11_many_small_files__expect_preview_round_robins_across_files'
    for i in range(1, 41):
        w(f / f'note_{i:03d}.txt', f'File {i} contains exactly one short thought about drainage.')

    f = FOLDERS / 'F12_mixed_encodings__expect_each_guessed_separately'
    w(f / 'utf8.txt', '\n\n'.join(f'UTF-8 paragraph {i} with é and ü.' for i in range(1, 8)))
    w(f / 'latin1.txt', '\n\n'.join(f'Latin-1 paragraphe {i} avec crème.' for i in range(1, 8)),
      encoding='latin-1')
    w(f / 'utf16.txt', '\n\n'.join(f'UTF-16 paragraph {i}.' for i in range(1, 8)), encoding='utf-16')

    f = FOLDERS / 'F13_jsonl_files_with_differing_keys__expect_no_schema_crash'
    w(f / 'a.jsonl', jsonl([{'text': f'A row {i} of the first shape.'} for i in range(1, 10)]))
    w(f / 'b.jsonl', jsonl([{'question': f'Q{i}', 'answer': f'A{i} answered at some length.'}
                            for i in range(1, 10)]))

    f = FOLDERS / 'F14_same_name_different_folders__expect_relative_labels_distinguish_them'
    for sub in ('one', 'two', 'three'):
        w(f / sub / 'data.txt', f'Content belonging to the {sub} subfolder only.')

    print(f'Wrote {sum(1 for _ in OUT.rglob("*") if _.is_file())} files under {OUT}')


# -------------------------------------------------------------------- check

def check():
    from backend.local_dataset import load_local_dataset
    from backend.dataset_manager import local_choice
    from backend.dataset_preprocessor import (preprocess_dataset, ensure_text_column,
                                              PREPROCESS_OPTIONS, RESPONSE_MARKER)

    defaults = [o['name'] for o in PREPROCESS_OPTIONS if o['default']]
    targets = sorted(FILES.iterdir()) + sorted(FOLDERS.iterdir())
    lines = []

    for t in targets:
        name = f'{t.parent.name}/{t.name}'
        try:
            res = load_local_dataset(t)
            stage = 'load'
            # local_choice is what DatasetManager applies — without it the
            # instruction template is never reached.
            ds = ensure_text_column(res.dataset, local_choice(res, None))
            stage = 'columns'
            out = preprocess_dataset(ds, defaults, str(OUT))
            note = (f'rows {res.n_rows}->{len(out)} files {res.n_files} '
                    f'dups {res.n_duplicates}')
            if len(out) and RESPONSE_MARKER in (out[0].get('text') or ''):
                note += ' | instruct'
            if res.failures:
                note += f' | failures: {res.failures[:2]}'
            if res.encoding_notes:
                note += f' | enc {dict(res.encoding_notes)}'
            if res.mixed_headers:
                note += ' | mixed headers'
            if res.columns:
                note += f' | cols {res.columns}'
            lines.append(('OK  ', name, note))
        except ValueError as e:
            lines.append(('MSG ', name, f'[{stage if "stage" in dir() else "load"}] {e}'))
        except Exception as e:
            lines.append(('CRASH', name, f'{type(e).__name__}: {e}'))

    width = max(len(n) for _, n, _ in lines)
    for status, name, note in lines:
        print(f'{status:5} {name:<{width}}  {note}'[:400])
    print(f'\n{sum(1 for s, *_ in lines if s.startswith("CRASH"))} crashes, '
          f'{sum(1 for s, *_ in lines if s.startswith("MSG"))} handled errors, '
          f'{sum(1 for s, *_ in lines if s.startswith("OK"))} loaded')


if __name__ == '__main__':
    args = sys.argv[1:]
    if not args or '--gen' in args:
        generate()
    if not args or '--check' in args:
        check()
