"""Two silent-wrongness bugs, fixed.

1. `_collate` used to fabricate a batch of ZEROS when a batch of examples had
   no text in it. That trains the model on token id 0 and produces a believable
   loss curve for a model that learned nothing — the same class of failure as a
   fine-tune that never reaches the checkpoint. Blank rows are now dropped when
   the dataset loads, and the fabrication site raises instead.

2. `get_checkpoints` sorted filenames alphabetically, so ten epochs listed as
   0, 1, 10, 11, 2, 3... with best.pth in the middle. Nothing was lost (pruning
   uses `Project.numbered_checkpoints`, which already sorted numerically), but
   the user picked from a scrambled list.
"""
import pytest

from backend import model_exporter
from tests.conftest import make_defs_project


# --- 1. blank rows -----------------------------------------------------------
#
# Driven through a REAL generated defs.py, executed with its dataloaders on:
# grepping the template for '.filter(' proved nothing about the rows training
# actually reads.

def test_blank_rows_are_dropped_before_training_sees_them(tmp_path):
    rows = ['real writing here', '', '   ', '\n\t ', 'more real writing']
    defs = make_defs_project(tmp_path, rows, module_name='bylm_blank_rows')

    kept = defs.data_train.dataset['text']
    assert kept == ['real writing here', 'more real writing'], kept


def test_collate_never_fabricates_a_batch(tmp_path):
    """The specific regression: zeros instead of an error.

    A batch with no usable text used to come back as a batch of ZEROS, which
    trains the model on token id 0 and draws a believable loss curve for a model
    that learned nothing.
    """
    defs = make_defs_project(tmp_path, module_name='bylm_blank_collate')

    with pytest.raises(RuntimeError, match='no text in it'):
        defs._collate([{'text': ''}, {'text': None}, {}])


def test_all_blank_dataset_fails_loudly(tmp_path):
    with pytest.raises(ValueError) as excinfo:
        make_defs_project(tmp_path, ['', '   ', '\n'],
                          module_name='bylm_blank_all')

    message = str(excinfo.value)
    assert 'Every row of this dataset is empty' in message
    # The user is not a programmer: no class names or tracebacks in the message.
    assert not any(c in message for c in '_()[]'), f'reads like code: {message}'


# --- 2. checkpoint order -----------------------------------------------------

EXPECTED = ['0.pth', '1.pth', '2.pth', '10.pth', '11.pth', 'best.pth']


def _project_with_checkpoints(tmp_path):
    """A project whose checkpoints span single AND double digits — the whole
    bug only shows up once there are ten or more."""
    torch = pytest.importorskip('torch')
    ckpt_dir = tmp_path / 'checkpoints'
    ckpt_dir.mkdir(parents=True)
    for name in EXPECTED:
        epoch = int(name[:-4]) if name[:-4].isdigit() else 99
        torch.save({'epoch': epoch, 'global_step': epoch * 10, 'loss': 1.0},
                   ckpt_dir / name)
    return str(tmp_path)


def test_checkpoints_are_listed_in_epoch_order(tmp_path):
    """Drives get_checkpoints itself.

    An earlier version of this test called the sort-key helper directly and so
    still passed with the old alphabetical call site in place — worthless. Go
    through the public function the UI actually calls.
    """
    got = [c['filename'] for c in
           model_exporter.get_checkpoints(_project_with_checkpoints(tmp_path))]
    assert got == EXPECTED, f'checkpoints are listed out of order: {got}'


def test_alphabetical_order_would_have_been_wrong(tmp_path):
    """Guard the guard: prove the old behaviour actually differed."""
    _project_with_checkpoints(tmp_path)
    alphabetical = sorted(EXPECTED)
    assert alphabetical != EXPECTED, (
        'if these matched, the ordering test above could not detect anything')




# --- 3. checkpoint labels ----------------------------------------------------

def test_labels_count_passes_not_array_indices(tmp_path):
    """'0.pth · epoch 0' reads like nothing happened, to someone who is not a
    programmer. Checkpoints are saved 0-based, so the file written after the
    first pass is called 0."""
    got = {c['filename']: c['label'] for c in
           model_exporter.get_checkpoints(_project_with_checkpoints(tmp_path))}
    assert got['0.pth'] == 'After 1 pass over your data', got['0.pth']
    assert got['1.pth'] == 'After 2 passes over your data', got['1.pth']
    assert got['10.pth'] == 'After 11 passes over your data', got['10.pth']
    assert got['best.pth'] == 'Best so far'
    for label in got.values():
        assert 'epoch' not in label.lower(), f'programmer-speak leaked: {label}'


def test_unreadable_checkpoint_still_gets_a_label(tmp_path):
    """A corrupt file must not break the picker."""
    ckpt_dir = tmp_path / 'checkpoints'
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / '0.pth').write_bytes(b'not a checkpoint')
    rows = model_exporter.get_checkpoints(str(tmp_path))
    assert rows and rows[0]['label'] == '0.pth'


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
