"""Explicit temporal splits. Unknown labels are never used for supervision or scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Expanding-window time-series CV on the labeled 1-34 region.
EXPANDING_WINDOW_SPECS: tuple[tuple[str, int, int, int], ...] = (
    ("fold_1", 20, 21, 25),
    ("fold_2", 25, 26, 30),
    ("fold_3", 30, 31, 34),
)


@dataclass(frozen=True)
class TemporalSplit:
    early_train: np.ndarray
    validation: np.ndarray
    final_train: np.ndarray
    test: np.ndarray
    horizon_masks: dict[str, np.ndarray]


@dataclass(frozen=True)
class ExpandingWindowFold:
    name: str
    train_end: int
    val_start: int
    val_end: int
    split: TemporalSplit


def make_temporal_split(
    y: np.ndarray,
    time_step: np.ndarray,
    *,
    validation_start: int = 30,
    train_end: int = 34,
    test_start: int = 35,
    test_end: int = 49,
) -> TemporalSplit:
    """Create the proposal's 1-34 -> 35-49 split with a 30-34 validation window.

    Hyperparameter/threshold selection uses steps 1-29 vs. 30-34. Final models
    are refit on all known labels from steps 1-34 before test evaluation.
    """
    if y.shape != time_step.shape:
        raise ValueError("y and time_step must have the same shape.")
    known = y != 2
    early_train = np.flatnonzero(known & (time_step < validation_start))
    validation = np.flatnonzero(
        known & (time_step >= validation_start) & (time_step <= train_end)
    )
    final_train = np.flatnonzero(known & (time_step <= train_end))
    test = np.flatnonzero(
        known & (time_step >= test_start) & (time_step <= test_end)
    )
    masks = {
        "horizon_1_5": (time_step >= 35) & (time_step <= 39) & known,
        "horizon_6_10": (time_step >= 40) & (time_step <= 44) & known,
        "horizon_11_15": (time_step >= 45) & (time_step <= 49) & known,
        "all_test": (time_step >= test_start) & (time_step <= test_end) & known,
    }
    if min(len(early_train), len(validation), len(final_train), len(test)) == 0:
        raise ValueError("A temporal split is empty; inspect time-step and label values.")
    return TemporalSplit(early_train, validation, final_train, test, masks)


def make_expanding_window_folds(
    y: np.ndarray,
    time_step: np.ndarray,
    *,
    test_start: int = 35,
    test_end: int = 49,
) -> list[ExpandingWindowFold]:
    """Expanding-window folds that never use future steps for training.

    Fold 1: train 1-20, validate 21-25.
    Fold 2: train 1-25, validate 26-30.
    Fold 3: train 1-30, validate 31-34.
    """
    folds: list[ExpandingWindowFold] = []
    for name, train_end, val_start, val_end in EXPANDING_WINDOW_SPECS:
        split = make_temporal_split(
            y,
            time_step,
            validation_start=val_start,
            train_end=val_end,
            test_start=test_start,
            test_end=test_end,
        )
        # CV folds must not refit on the validation window.
        split = TemporalSplit(
            early_train=split.early_train,
            validation=split.validation,
            final_train=split.early_train,
            test=split.test,
            horizon_masks=split.horizon_masks,
        )
        if time_step[split.early_train].max() > train_end:
            raise ValueError(f"{name} training window leaks past step {train_end}.")
        folds.append(
            ExpandingWindowFold(
                name=name,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                split=split,
            )
        )
    return folds


def make_final_temporal_split(y: np.ndarray, time_step: np.ndarray) -> TemporalSplit:
    """Train 1-30, calibrate on 31-34, refit 1-34, test 35-49."""
    return make_temporal_split(y, time_step, validation_start=31, train_end=34)
