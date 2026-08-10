"""
Instruction-dataset formatting: format_instruct() and the ensure_text_column
branch that builds it.

Three real defects this guards against:
1. The old join used the dataset's own column order, so yahma/alpaca-cleaned
   (columns declared output/input/instruction) put the ANSWER before the
   QUESTION.
2. There was no marker between prompt and answer, so nothing meant "now
   answer" at inference and nothing taught the model to stop.
3. (covered in test_instruct_masking.py, not here) the generated _collate
   scored the prompt tokens too.
"""
from pathlib import Path

import pytest
from datasets import Dataset

from backend.dataset_preprocessor import (
    RESPONSE_MARKER, ensure_text_column, format_instruct,
)

TAIL = Path(__file__).parent.parent / 'backend' / 'templates' / 'defs_tail.py'


class TestFormatInstruct:
    def test_prompt_is_a_prefix_of_the_full_example(self):
        prompt_only = format_instruct("What is a language model?")
        full = format_instruct("What is a language model?", '', "A program that predicts text.")
        assert full.startswith(prompt_only)
        assert prompt_only.endswith(RESPONSE_MARKER + ' ')

    def test_context_included_when_present(self):
        text = format_instruct("Summarize this.", "Some passage.", "A summary.")
        assert "### Input: Some passage." in text

    def test_context_omitted_when_blank(self):
        text = format_instruct("What is a language model?", '', "An answer.")
        assert '### Input:' not in text

    def test_never_contains_a_newline(self):
        # normalize_whitespace runs AFTER the join and collapses \s+ to a
        # single space -- a newline-based template would be destroyed before
        # it is even saved, splitting training from inference.
        text = format_instruct("Q", "ctx", "A")
        assert '\n' not in text


class TestEnsureTextColumnInstructBranch:
    def test_alpaca_cleaned_shape_answer_first_in_the_dict(self):
        # yahma/alpaca-cleaned declares its columns output/input/instruction --
        # answer literally first. The old join followed that order and put
        # the answer before the question. Column lookup is by NAME, so this
        # must not happen regardless of dict order.
        ds = Dataset.from_dict({
            'output': ["It is a program that continues text."],
            'input': [""],
            'instruction': ["What is a language model?"],
        })
        text = ensure_text_column(ds)['text'][0]
        q_pos = text.index("What is a language model?")
        marker_pos = text.index(RESPONSE_MARKER)
        a_pos = text.index("It is a program that continues text.")
        assert q_pos < marker_pos < a_pos

    def test_dolly_shape_context_included_category_excluded(self):
        ds = Dataset.from_dict({
            'instruction': ["Explain what a language model is."],
            'context': ["A language model predicts the next word."],
            'response': ["It learns to continue writing."],
            'category': ["closed_qa"],
        })
        text = ensure_text_column(ds)['text'][0]
        assert "A language model predicts the next word." in text
        assert "It learns to continue writing." in text
        assert "closed_qa" not in text

    def test_blank_context_omits_input_marker(self):
        ds = Dataset.from_dict({
            'instruction': ["What is a language model?"],
            'context': [""],
            'response': ["An answer."],
        })
        text = ensure_text_column(ds)['text'][0]
        assert '### Input:' not in text

    def test_blank_answer_row_is_dropped(self):
        ds = Dataset.from_dict({
            'instruction': ["Has an answer.", "Has no answer."],
            'response': ["An answer.", ""],
        })
        out = ensure_text_column(ds)
        assert len(out) == 1
        assert "Has an answer." in out['text'][0]

    def test_humaneval_shaped_dataset_has_no_marker(self):
        # 'prompt' is a _PROMPT_COLS name, but there is no answer-ish column,
        # so this must fall through to the ordinary join, unchanged.
        ds = Dataset.from_dict({
            'task_id': ["HumanEval/0"],
            'prompt': ["def mean(numbers):\n    '''Return the average.'''\n"],
            'canonical_solution': ["    return sum(numbers) / len(numbers)\n"],
            'entry_point': ["mean"],
        })
        text = ensure_text_column(ds)['text'][0]
        assert RESPONSE_MARKER not in text

    def test_plain_content_dataset_has_no_marker(self):
        ds = Dataset.from_dict({'content': ["just some plain writing here."]})
        text = ensure_text_column(ds)['text'][0]
        assert RESPONSE_MARKER not in text


def test_response_marker_appears_literally_in_defs_tail():
    # Drift guard: defs.py must stay standalone (no backend/ import), so
    # defs_tail.py carries its own copy of the marker. If the two ever
    # diverge, _collate's substring test silently stops matching what
    # ensure_text_column actually wrote.
    src = TAIL.read_text(encoding='utf-8')
    assert RESPONSE_MARKER in src


def test_messy_typing_builds_the_same_prefix_training_saw():
    # The saved text passes through normalize_whitespace (on by default); a
    # question typed on the Inference page does not. Without the collapse
    # inside format_instruct, a prompt typed with a line break or a double
    # space builds a prefix the model never saw, and the model answers as if
    # it had been handed a shape it doesn't recognize.
    from backend.dataset_preprocessor import preprocess_dataset, ensure_text_column
    from datasets import Dataset

    ds = Dataset.from_dict({
        'instruction': ["What is a language model?"],
        'context':     ["A  model   predicts\n\nthe next word."],
        'response':    ["It is a program that learns to continue writing."],
    })
    saved = preprocess_dataset(
        ensure_text_column(ds), ['normalize_whitespace'], None)['text'][0]

    assert saved.startswith(format_instruct(
        "What is a language model?", "A model predicts the next word."))
    assert format_instruct("What is  a language\nmodel?") == \
        format_instruct("What is a language model?")
