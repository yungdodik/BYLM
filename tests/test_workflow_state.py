"""
Project.workflow_state() robustness (deferred-bug audit, Fix 2).

A missing or corrupt config.json must not raise — previously `cfg` was unbound
outside the try, causing a NameError that crashed _refresh_workflow_buttons.
"""

import json

from backend.project import (Project, preprocess_fingerprint,
                             has_usable_weights, run_outcome)

EXPECTED_KEYS = {
    'dataset_downloaded',
    'dataset_preprocessed',
    'tokenizer_trained',
    'architecture_defined',
    'hyperparameters_set',
    'has_checkpoint',
    'training_status',
    'epochs_completed',
}


def test_workflow_state_missing_config(tmp_path):
    state = Project(tmp_path).workflow_state()
    assert set(state) == EXPECTED_KEYS
    # Nothing is complete: the booleans are False, and the two run-outcome
    # fields stay empty rather than implying a finished run.
    assert all(v is False for k, v in state.items()
               if k not in ('training_status', 'epochs_completed'))
    assert state['training_status'] == ''
    assert state['epochs_completed'] == 0


def test_has_usable_weights_needs_all_three(tmp_path):
    """Weights alone are not a loadable model: without the architecture the
    load fails, without the tokenizer it 'succeeds' into gibberish. Both the
    Inference model list and the wizard's own-model picker mean this."""
    full = {'has_checkpoint': True, 'architecture_defined': True,
            'tokenizer_trained': True}
    assert has_usable_weights(full) is True
    for missing in full:
        assert has_usable_weights({**full, missing: False}) is False, missing
    assert has_usable_weights({}) is False


def test_run_outcome_never_invents_a_finished_run():
    """A checkpoint only proves training RAN. Anything with weights but no
    recorded outcome -- every project from before the status was written --
    must read as 'stopped', never 'completed'."""
    assert run_outcome({}) == 'none'
    assert run_outcome({'has_checkpoint': False,
                        'training_status': 'completed'}) == 'none'
    assert run_outcome({'has_checkpoint': True,
                        'training_status': 'completed'}) == 'completed'
    assert run_outcome({'has_checkpoint': True,
                        'training_status': 'paused'}) == 'paused'
    assert run_outcome({'has_checkpoint': True, 'training_status': ''}) == 'stopped'
    assert run_outcome({'has_checkpoint': True,
                        'training_status': 'nonsense'}) == 'stopped'


def test_epochs_completed_from_highest_checkpoint(tmp_path):
    """Epochs done = highest checkpoint index + 1, NOT the file count —
    max_checkpoints pruning and checkpoint_interval both break counting."""
    ck = tmp_path / 'checkpoints'
    ck.mkdir()
    for name in ('3.pth', '4.pth', 'best.pth'):   # 0..2 pruned away
        (ck / name).write_bytes(b'x')
    state = Project(tmp_path).workflow_state()
    assert state['has_checkpoint'] is True
    assert state['epochs_completed'] == 5


def test_training_status_read_from_config(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps({'training_status': 'stopped'}))
    state = Project(tmp_path).workflow_state()
    assert state['training_status'] == 'stopped'


def _preprocessed_project(tmp_path, **cfg):
    """A project whose datasets/ was built from the config it carries."""
    (tmp_path / 'datasets' / 'preprocessed_data').mkdir(parents=True)
    (tmp_path / 'datasets' / 'preprocessed_data' / 'x.arrow').write_bytes(b'x')
    cfg = {'dataset_source': 'hub', 'dataset_name': 'wikitext',
           'preprocess_methods': ['tidy_whitespace'], **cfg}
    cfg['preprocessed_from'] = preprocess_fingerprint(cfg)
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    return Project(tmp_path)


def test_preprocessed_stays_green_for_the_dataset_it_was_built_from(tmp_path):
    assert _preprocessed_project(tmp_path).workflow_state()['dataset_preprocessed']


def test_swapping_the_dataset_invalidates_preprocessing(tmp_path):
    """The bug this stamp exists for: the old rows are still on disk, and
    without the fingerprint every gate downstream stayed green and the
    tokenizer trained on the PREVIOUS dataset."""
    project = _preprocessed_project(tmp_path)
    cfg = project.read_config()
    cfg['dataset_name'] = 'tiny_shakespeare'      # user picked another one
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    assert project.workflow_state()['dataset_preprocessed'] is False


def test_changing_columns_or_methods_invalidates_too(tmp_path):
    for key, value in (('dataset_columns', {'mode': 'plain', 'columns': ['body']}),
                       ('preprocess_methods', ['lowercase']),
                       ('preprocess_regex', r'^\d+$'),
                       ('dataset_source', 'local')):
        project = _preprocessed_project(tmp_path / key)
        cfg = project.read_config()
        cfg[key] = value
        (project.path / 'config.json').write_text(json.dumps(cfg))
        assert project.workflow_state()['dataset_preprocessed'] is False, key


def test_a_project_with_no_stamp_is_trusted(tmp_path):
    """Projects preprocessed before the stamp existed must not be forced
    through preprocessing again just because config.json predates it."""
    project = _preprocessed_project(tmp_path)
    cfg = project.read_config()
    del cfg['preprocessed_from']
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    assert project.workflow_state()['dataset_preprocessed'] is True


def test_fingerprint_ignores_unrelated_config_edits(tmp_path):
    """Only what changes the saved rows may re-gate the wizard."""
    project = _preprocessed_project(tmp_path)
    cfg = project.read_config()
    cfg.update({'hyperparameters': {'batch_size': 4}, 'training_status': 'stopped',
                'model_config': {'n_layers': 6}})
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    assert project.workflow_state()['dataset_preprocessed'] is True


def test_fingerprint_defaults_match_a_pre_local_datasets_config():
    """A config written before dataset_source existed must fingerprint the
    same as one that spells out the defaults, or it re-gates for nothing."""
    old = preprocess_fingerprint({'dataset_name': 'wikitext'})
    new = preprocess_fingerprint({'dataset_name': 'wikitext', 'dataset_source': 'hub',
                                  'dataset_path': '', 'dataset_columns': None,
                                  'preprocess_methods': [], 'preprocess_regex': ''})
    assert old == new


def test_workflow_state_corrupt_config(tmp_path):
    (tmp_path / 'config.json').write_text('{ this is not valid json')
    state = Project(tmp_path).workflow_state()
    # Must not raise; corrupt config means nothing is considered complete.
    assert state['architecture_defined'] is False
    assert state['dataset_downloaded'] is False
