"""
Silent-data-loss regression: the text column is not always called 'text'.

remove_duplicates and filter_by_length used to read example.get('text', ''),
so on a dataset whose column is 'content' every row hashed the empty string
(all but one row dropped as a "duplicate") and every row measured length 0
(all rows dropped by any min_length). No exception, no warning, empty dataset.

These tests assert on the surviving ROWS, not on "it didn't raise".
"""

import pytest
from datasets import Dataset, DatasetDict, Features, Value

from backend import dataset_preprocessor as pp
from backend.dataset_preprocessor import ensure_text_column


ROWS = ["the first sentence", "a second, different one", "and a third one here"]


@pytest.mark.parametrize("column", ["content", "instruction", "sentence"])
def test_filters_preserve_rows_when_column_is_not_named_text(column):
    ds = Dataset.from_dict({column: ROWS})

    deduped = pp.remove_duplicates(ds)
    assert len(deduped) == len(ROWS)
    assert deduped['text'] == ROWS


def test_duplicates_are_still_removed():
    ds = Dataset.from_dict({'content': ["same", "same", "other"]})
    out = pp.remove_duplicates(ds)
    assert out['text'] == ["same", "other"]


def test_existing_text_column_wins_over_other_fields():
    # alpaca-shaped: instruction/input/output plus a ready-made 'text'.
    ds = Dataset.from_dict({
        'instruction': ["do the thing"],
        'input': [""],
        'output': ["done"],
        'text': ["Instruction: do the thing\nResponse: done"],
    })
    out = ensure_text_column(ds)
    assert out['text'] == ["Instruction: do the thing\nResponse: done"]


def test_empty_text_column_falls_through_to_the_populated_one():
    ds = Dataset.from_dict({'text': ["", ""], 'content': ROWS[:2]})
    out = ensure_text_column(ds)
    assert out['text'] == ROWS[:2]


def test_dataset_dict_every_split_is_normalized():
    dd = DatasetDict({
        'train': Dataset.from_dict({'content': ROWS}),
        'validation': Dataset.from_dict({'content': ROWS[:1]}),
    })
    out = ensure_text_column(dd)
    assert out['train']['text'] == ROWS
    assert out['validation']['text'] == ROWS[:1]


def test_unfamiliar_columns_are_joined_and_ids_dropped():
    # openai_humaneval-shaped: no candidate name matches, the first string
    # column is an id, and no single column is the whole example. Picking by
    # position trained (and previewed) on ids; picking the longest would have
    # kept the tests and thrown away the prompt.
    ds = Dataset.from_dict({
        'task_id': ["HumanEval/0"],
        'prompt': ["def mean(numbers):\n    '''Return the average.'''\n"],
        'canonical_solution': ["    return sum(numbers) / len(numbers)\n"],
        'entry_point': ["mean"],
    })
    text = ensure_text_column(ds)['text'][0]
    assert "def mean(numbers):" in text          # the prompt survives
    assert "return sum(numbers)" in text         # so does the solution
    assert "HumanEval/0" not in text             # the id does not


def test_no_text_column_fails_loudly():
    ds = Dataset.from_dict({'label': [1, 2, 3], 'score': [0.1, 0.2, 0.3]})
    with pytest.raises(ValueError) as err:
        ensure_text_column(ds)
    msg = str(err.value)
    assert 'label' in msg and 'score' in msg      # tells the user what it found
    assert 'no column with text' in msg.lower()   # in plain language


def test_all_blank_text_fails_loudly_instead_of_returning_nothing():
    ds = Dataset.from_dict({'text': ["", "   ", ""]})
    with pytest.raises(ValueError):
        ensure_text_column(ds)


def test_large_string_dtype_is_recognized_as_text():
    # Big Parquet repos type their text column 'large_string' rather than
    # plain 'string'. The dataset browser already accepted that (its
    # dataset_search._is_text check is loose), but this function used to
    # require an exact 'string' match — so a dataset the browser called
    # usable died here with "no column with text" naming a column called
    # 'text'. That's the bug this test guards against.
    ds = Dataset.from_dict({'text': ROWS},
                            features=Features({'text': Value('large_string')}))
    out = ensure_text_column(ds)
    assert out['text'] == ROWS


def test_list_of_strings_column_is_joined_into_text():
    # Chat-turn-shaped columns (a plain list[str] per row) hold real writing,
    # just not as one string — join them instead of rejecting them.
    ds = Dataset.from_dict({'text': [['first line', 'second line'], ['only line']]})
    out = ensure_text_column(ds)
    assert out['text'] == ['first line\nsecond line', 'only line']


def test_named_text_column_that_is_unusable_gets_an_honest_reason():
    # A column literally called 'text' holding chat-log dicts (not plain
    # strings) is not something this function can join. The old message
    # ("no column with text in it... columns are: text") contradicted
    # itself; it must now say what's actually wrong with the 'text' column.
    ds = Dataset.from_dict({'text': [[{'from': 'human', 'value': 'hi'}]]})
    with pytest.raises(ValueError) as err:
        ensure_text_column(ds)
    msg = str(err.value)
    assert 'no column with text' not in msg.lower()
    assert 'text' in msg


def test_instruction_dataset_keeps_the_answers():
    # dolly/alpaca-cleaned shape: the example is instruction + context +
    # response, with no ready-made 'text'. 'instruction' used to be a
    # candidate name and won outright, so the model trained on the questions
    # and never saw a single answer — no error, no empty dataset, just a model
    # that asks instead of answering.
    ds = Dataset.from_dict({
        'instruction': ["Explain what a language model is."],
        'context': ["A language model predicts the next word in a sentence."],
        'response': ["It is a program that learns to continue writing."],
        'category': ["closed_qa"],
    })
    out = ensure_text_column(ds)
    assert "It is a program that learns to continue writing." in out['text'][0]
    assert "Explain what a language model is." in out['text'][0]
    assert "closed_qa" not in out['text'][0]      # a label, not writing
