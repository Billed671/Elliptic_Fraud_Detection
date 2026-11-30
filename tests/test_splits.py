import numpy as np

from src.splits import make_expanding_window_folds, make_final_temporal_split, make_temporal_split


def test_temporal_split_excludes_unknown_and_respects_time_boundaries():
    time = np.array([1, 29, 30, 34, 35, 39, 40, 44, 45, 49, 49])
    y = np.array([0, 1, 0, 2, 1, 0, 1, 0, 1, 0, 2])
    split = make_temporal_split(y, time)

    assert set(time[split.early_train]) == {1, 29}
    assert set(time[split.validation]) == {30}
    assert set(time[split.final_train]) == {1, 29, 30, 35, 39, 40, 44, 45, 49} - {35, 39, 40, 44, 45, 49}
    assert set(time[split.test]) == {35, 39, 40, 44, 45, 49}
    assert not np.any(y[split.early_train] == 2)
    assert not np.any(y[split.validation] == 2)
    assert not np.any(y[split.test] == 2)
    assert np.array_equal(np.flatnonzero(split.horizon_masks["horizon_1_5"]), np.array([4, 5]))


def test_final_train_covers_steps_one_through_34():
    time = np.arange(1, 50)
    y = np.zeros(49, dtype=int)
    split = make_temporal_split(y, time)
    assert time[split.final_train].max() == 34
    assert time[split.test].min() == 35


def test_expanding_window_folds_never_train_on_the_future():
    time = np.arange(1, 50)
    y = np.zeros(49, dtype=int)
    folds = make_expanding_window_folds(y, time)
    expected = [(20, 21, 25), (25, 26, 30), (30, 31, 34)]
    assert len(folds) == 3
    for fold, (train_end, val_start, val_end) in zip(folds, expected, strict=True):
        assert time[fold.split.early_train].max() == train_end
        assert set(time[fold.split.validation]) == set(range(val_start, val_end + 1))
        assert np.array_equal(fold.split.early_train, fold.split.final_train)
        assert time[fold.split.test].min() == 35


def test_final_split_uses_last_fold_as_calibration_window():
    time = np.arange(1, 50)
    y = np.zeros(49, dtype=int)
    split = make_final_temporal_split(y, time)
    assert time[split.early_train].max() == 30
    assert set(time[split.validation]) == set(range(31, 35))
    assert time[split.final_train].max() == 34
    assert time[split.test].min() == 35
