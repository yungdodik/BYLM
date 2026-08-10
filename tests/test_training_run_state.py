"""Unit tests for TrainingRunState — the stop/pause/outcome state machine
extracted from _TrainingThread.

Plain Python: no Qt, no QThread, no event loop. See ui/bridge/training_vm.py.
"""

from ui.bridge.training_vm import TrainingRunState


def test_default_outcome_is_completed():
    st = TrainingRunState()
    assert st.should_halt({'epoch_end': True, 'epoch': 0}) is False
    assert st.outcome_of_run() == ('completed', 'Training completed successfully')


def test_stop_halts_immediately_and_sets_the_event():
    st = TrainingRunState()
    st.request_stop()
    assert st.should_halt({'epoch': 0, 'step': 3}) is True   # mid-epoch, not just at boundary
    assert st.stop_event.is_set() is True
    assert st.outcome_of_run() == ('stopped', 'Training stopped by user')


def test_pause_waits_for_the_epoch_boundary():
    st = TrainingRunState()
    st.request_pause()
    # Mid-epoch batch update: must NOT halt.
    assert st.should_halt({'epoch': 0, 'total_epochs': 3, 'step': 1}) is False
    assert st.stop_event.is_set() is False
    # The epoch summary is what ends the run.
    assert st.should_halt({'epoch_end': True, 'epoch': 0, 'total_epochs': 3}) is True
    assert st.stop_event.is_set() is True
    assert st.outcome_of_run() == ('paused', 'Training paused after the current epoch')


def test_stop_wins_over_a_pending_pause():
    st = TrainingRunState()
    st.request_pause()
    st.request_stop()
    assert st.should_halt({'epoch_end': True, 'epoch': 0}) is True
    assert st.outcome_of_run() == ('stopped', 'Training stopped by user')


def test_stop_after_n_epochs_schedules_relative_to_the_epoch_in_flight():
    st = TrainingRunState()
    # Epoch 0 is in flight (tracked via should_halt seeing 'epoch').
    assert st.should_halt({'epoch': 0, 'step': 0}) is False
    st.request_stop_after(1)   # "after this epoch" -> stop once epoch 0 ends
    assert st.should_halt({'epoch_end': True, 'epoch': 0}) is True
    assert st.outcome_of_run() == ('stopped', 'Training stopped by user')


def test_stop_after_zero_stops_immediately():
    st = TrainingRunState()
    st.request_stop_after(0)
    assert st.stop_requested is True
    assert st.stop_event.is_set() is True


def test_scheduled_stop_does_not_fire_before_its_epoch():
    st = TrainingRunState()
    assert st.should_halt({'epoch': 0}) is False
    st.request_stop_after(2)   # stop after one MORE epoch (epoch 1's end)
    assert st.should_halt({'epoch_end': True, 'epoch': 0}) is False
    assert st.should_halt({'epoch_end': True, 'epoch': 1}) is True
    assert st.outcome_of_run() == ('stopped', 'Training stopped by user')
