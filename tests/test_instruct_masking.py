"""
Instruct-format masking in the GENERATED _collate — the real check.

test_instruct_format.py only pins the string the dataset step writes; this
exercises the actual generated defs.py, executed for real, to prove the
prompt half is masked out of the loss, the answer is not, EOS follows the
answer, an ordinary (marker-free) row is untouched, and the NaN-guard clamp
keeps a batch finite even when a prompt alone overruns the context window.

Uses a real WordLevel tokenizer with whitespace splitting (unlike
tests/test_architecture_builder.py's _write_tokenizer, which has no
pre_tokenizer and so encodes any real sentence as a single [UNK] -- fine for
a forward-pass smoke test, useless here where token *counts* matter).
"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.dataset_preprocessor import format_instruct
from tests.conftest import make_defs_project

CTX_LEN = 32
VOCAB_SIZE = 300


@pytest.fixture
def defs(tmp_path):
    """A real generated defs.py, executed WITH its data half (build_data=True)
    -- `_collate` only exists in the module when the BUILD_DATA guard lets that
    half run. The saved dataset's content is irrelevant: every test below drives
    _collate directly with its own hand-built rows."""
    return make_defs_project(tmp_path, ctx_len=CTX_LEN, vocab_size=VOCAB_SIZE,
                             module_name='bylm_test_instruct_masking')


class TestInstructMasking:
    def test_prompt_masked_answer_scored_eos_follows(self, defs):
        instruction = "what is w4"
        answer = "w5 w6 w7"
        prompt = format_instruct(instruction)                  # "...### Response: "
        full = format_instruct(instruction, '', answer)         # prompt + answer
        assert full.startswith(prompt)

        # 7 prompt tokens ('### Instruction: what is w4 ### Response:'),
        # 3 answer tokens, 1 EOS appended by _collate -> ids indices 0..10.
        prompt_len = len(prompt.split())
        answer_len = len(answer.split())

        batch = defs._collate([{'text': full}])
        labels = batch['labels'][0]
        ids = batch['input_ids'][0]

        # labels[j] predicts ids[j+1]. Masking [:prompt_len-1] means label
        # index (prompt_len - 1) is the first UNMASKED one, predicting
        # ids[prompt_len] -- the first answer token.
        cut = prompt_len - 1
        assert (labels[:cut] == -100).all(), "prompt-span labels must all be masked"
        assert labels[cut].item() != -100, "the first answer token must be scored"

        # The EOS token sits right after the answer: index
        # prompt_len + answer_len (0-based) in input_ids.
        eos_pos = prompt_len + answer_len
        assert ids[eos_pos].item() == defs.tokenizer.eos_token_id

    def test_padding_is_never_scored_and_every_real_token_is(self, defs):
        """THE load-bearing rule, on the real returned tensor.

        Every example is padded out to the full context window, so most
        positions in a batch are [PAD]. Left scored, ~95% of the training signal
        is "predict padding": the model learns exactly that, loss looks great,
        and generation decodes to an empty string (the v0.7.1 bug).
        """
        text = "w4 w5 w6 w7 w8"                      # 5 real tokens, no marker
        batch = defs._collate([{'text': text}])
        labels = batch['labels'][0]

        assert labels.shape == (CTX_LEN,)
        # labels[j] predicts token j+1, so 5 real tokens give 4 scored labels.
        n_real = len(text.split())
        assert (labels[:n_real - 1] != -100).all(), "real tokens must be scored"
        assert (labels[n_real - 1:] == -100).all(), "padding must NOT be scored"
        assert labels[n_real - 1:].numel() > 0, "the row must actually be padded"

    def test_an_all_prompt_row_still_scores_something(self, defs):
        """A row whose answer is empty is ALL prompt, and it fits in the window
        — so the overrun clamp is not what saves it. Every label would still go
        to -100 without the guard, and a reduction='mean' loss over an
        all-masked row is NaN, which nothing checks."""
        text = format_instruct("what is w4")     # prompt only, no answer
        labels = defs._collate([{'text': text}])['labels'][0]

        assert (labels != -100).any(), "an all-prompt row must keep one scored position"

    def test_an_instruct_row_scores_neither_the_prompt_nor_the_padding(self, defs):
        """Both masks at once: the answer is the only thing scored."""
        prompt = format_instruct("what is w4")
        text = format_instruct("what is w4", '', "w5 w6")
        labels = defs._collate([{'text': text}])['labels'][0]

        # labels[j] predicts token j+1: scored labels run from prompt_len-1 to
        # the EOS that _collate appended after the answer.
        first, last = len(prompt.split()) - 1, len(text.split())
        assert (labels[:first] == -100).all(), "the prompt must not be scored"
        assert (labels[first:last] != -100).all(), "the answer must be scored"
        assert (labels[last:] == -100).all(), "padding must not be scored"

    def test_marker_free_row_masked_exactly_as_before(self, defs):
        text = "just a plain sentence with no marker in it at all today"
        batch = defs._collate([{'text': text}])

        enc = defs.tokenizer([text], truncation=True, max_length=CTX_LEN + 1,
                             padding='max_length', return_tensors='pt')
        expected_ids = enc['input_ids'][:, :-1]
        expected_labels = enc['input_ids'][:, 1:].clone()
        expected_labels[enc['attention_mask'][:, 1:] == 0] = -100

        assert torch.equal(batch['input_ids'][0], expected_ids[0])
        assert torch.equal(batch['labels'][0], expected_labels[0])

    def test_prompt_longer_than_context_window_is_not_fully_masked_and_loss_is_finite(
            self, defs):
        # 40 words in the instruction alone -> prompt tokenizes to well over
        # CTX_LEN (32). Without the NaN-guard clamp, every label in this row
        # would go to -100 and a reduction='mean' loss over an all-masked row
        # is NaN.
        long_instruction = ' '.join(f'w{i}' for i in range(50, 90))
        text = format_instruct(long_instruction, '', 'ans')

        batch = defs._collate([{'text': text}])
        labels = batch['labels'][0]

        assert (labels != -100).any(), "the clamp must leave at least one scored position"

        logits = torch.randn(1, labels.shape[0], VOCAB_SIZE)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1), ignore_index=-100)
        assert math.isfinite(loss.item()), "an all-masked row makes reduction='mean' loss NaN"

    def test_mixed_batch_instruct_and_plain_rows(self, defs):
        # The instruct-row bookkeeping (prompts list, EOS-append) must not
        # disturb a plain row sitting in the same batch.
        instruct_text = format_instruct("what is w4", '', "w5 w6")
        plain_text = "no marker in this sentence"
        batch = defs._collate([{'text': instruct_text}, {'text': plain_text}])

        assert (batch['labels'][0] == -100).any()   # instruct row: prompt masked
        assert (batch['labels'][0] != -100).any()   # ...but not all of it
        # plain row: masked only where attention_mask says padding
        enc = defs.tokenizer([plain_text], truncation=True, max_length=CTX_LEN + 1,
                             padding='max_length', return_tensors='pt')
        expected_labels = enc['input_ids'][:, 1:].clone()
        expected_labels[enc['attention_mask'][:, 1:] == 0] = -100
        assert torch.equal(batch['labels'][1], expected_labels[0])
