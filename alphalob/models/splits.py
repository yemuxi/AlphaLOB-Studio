"""Purged walk-forward and fixed-date cross-validation splits with embargo & test-period lock.

Exact causality / zero-overlap invariant:
    Let `all_dates` be the strictly sorted unique trading-date index.
    A sample anchored at trading-date index `i` carries a forward label spanning `[i, i + horizon]`.
    For any split boundary starting at trading-date index `boundary_idx`:
        retain ONLY earlier-split indices `i` satisfying:
            `i + horizon + embargo < boundary_idx`
    Equivalently:
        `boundary_idx - max(earlier_idx) >= horizon + embargo + 1`
    This guarantees:
        1. Zero label overlap: `max(earlier_idx) + horizon < boundary_idx`
           (the label window `[i, i + horizon]` NEVER intersects the next split).
        2. Full embargo separation: at least `embargo` full trading days lie strictly
           between the end of the last label window (`i + horizon`) and `boundary_idx`.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass
class WalkForwardFold:
    """Single purged & embargoed walk-forward or fixed-date split."""

    fold_id: int
    train_dates: list[dt.date]
    val_dates: list[dt.date]
    test_dates: list[dt.date]
    n_purged_train_val: int
    n_purged_val_test: int


def _normalize_date(value: dt.date | dt.datetime | str) -> dt.date:
    """Convert date-like input to a `datetime.date`."""
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        return dt.date.fromisoformat(value)
    raise TypeError(f"Unsupported date type: {type(value)!r}")


def _sorted_unique_dates(dates: Sequence[dt.date | dt.datetime | str]) -> list[dt.date]:
    """Return strictly sorted unique trading dates."""
    return sorted({_normalize_date(d) for d in dates})


def verify_fold_zero_overlap(
    fold: WalkForwardFold,
    all_dates: Sequence[dt.date | dt.datetime | str],
    horizon: int,
    embargo: int,
) -> None:
    """Assert strict chronological ordering, disjointness, zero label overlap, and embargo separation.

    Raises
    ------
    AssertionError
        If any ordering, disjointness, label-overlap, or embargo invariant is violated.
    """
    if horizon < 0 or embargo < 0:
        raise ValueError(f"horizon ({horizon}) and embargo ({embargo}) must be non-negative.")

    unique_dates = _sorted_unique_dates(all_dates)
    date_to_idx = {d: idx for idx, d in enumerate(unique_dates)}

    def _check_sorted_subset(split_name: str, split_dates: list[dt.date]) -> list[int]:
        idxs: list[int] = []
        for d in split_dates:
            if d not in date_to_idx:
                raise AssertionError(f"{split_name} date {d} not present in all_dates.")
            idxs.append(date_to_idx[d])
        for a, b in zip(idxs, idxs[1:]):
            if a >= b:
                raise AssertionError(
                    f"{split_name}_dates must be strictly sorted and unique "
                    f"(found indices {a} >= {b})."
                )
        return idxs

    tr_idx = _check_sorted_subset("train", fold.train_dates)
    va_idx = _check_sorted_subset("val", fold.val_dates)
    te_idx = _check_sorted_subset("test", fold.test_dates)

    tr_set, va_set, te_set = set(tr_idx), set(va_idx), set(te_idx)
    if tr_set & va_set:
        raise AssertionError("train_dates and val_dates overlap.")
    if va_set & te_set:
        raise AssertionError("val_dates and test_dates overlap.")
    if tr_set & te_set:
        raise AssertionError("train_dates and test_dates overlap.")

    if tr_idx and va_idx:
        max_tr = tr_idx[-1]
        min_va = va_idx[0]
        if not (max_tr + horizon < min_va):
            raise AssertionError(
                f"Label overlap between train and val: max_train_idx={max_tr}, "
                f"horizon={horizon}, min_val_idx={min_va}."
            )
        if not (max_tr + horizon + embargo < min_va):
            raise AssertionError(
                f"Embargo violated between train and val: max_train_idx={max_tr}, "
                f"horizon={horizon}, embargo={embargo}, min_val_idx={min_va} "
                f"(required max_train_idx + horizon + embargo < min_val_idx)."
            )

    if va_idx and te_idx:
        max_va = va_idx[-1]
        min_te = te_idx[0]
        if not (max_va + horizon < min_te):
            raise AssertionError(
                f"Label overlap between val and test: max_val_idx={max_va}, "
                f"horizon={horizon}, min_test_idx={min_te}."
            )
        if not (max_va + horizon + embargo < min_te):
            raise AssertionError(
                f"Embargo violated between val and test: max_val_idx={max_va}, "
                f"horizon={horizon}, embargo={embargo}, min_test_idx={min_te} "
                f"(required max_val_idx + horizon + embargo < min_test_idx)."
            )

    if tr_idx and te_idx:
        max_tr = tr_idx[-1]
        min_te = te_idx[0]
        if not (max_tr + horizon + embargo < min_te):
            raise AssertionError(
                f"Purge+embargo violated between train and test: max_train_idx={max_tr}, "
                f"horizon={horizon}, embargo={embargo}, min_test_idx={min_te}."
            )


def purged_walk_forward(
    dates: Sequence[dt.date | dt.datetime | str],
    train_days: int = 756,
    val_days: int = 126,
    test_days: int = 126,
    horizon: int = 5,
    embargo: int = 5,
    step_days: int | None = None,
) -> list[WalkForwardFold]:
    """Generate purged & embargoed rolling walk-forward folds over unique trading dates.

    For each fold with raw windows:
      - raw train: `[start, val_start_idx)`
      - raw val:   `[val_start_idx, test_start_idx)`
      - test:      `[test_start_idx, test_end_idx)`
    we retain:
      - train indices `i` strictly satisfying `i + horizon + embargo < val_start_idx`
      - val indices `j` strictly satisfying `j + horizon + embargo < test_start_idx`
        (when `test_days > 0`).
    """
    if train_days <= 0:
        raise ValueError(f"train_days must be positive, got {train_days}.")
    if val_days <= 0:
        raise ValueError(f"val_days must be positive, got {val_days}.")
    if test_days < 0:
        raise ValueError(f"test_days must be non-negative, got {test_days}.")
    if horizon < 0 or embargo < 0:
        raise ValueError(f"horizon ({horizon}) and embargo ({embargo}) must be non-negative.")

    resolved_step = step_days if step_days is not None else (test_days if test_days > 0 else val_days)
    if resolved_step <= 0:
        raise ValueError(f"step_days must be positive, got {resolved_step}.")

    gap = horizon + embargo
    if train_days <= gap:
        raise ValueError(
            f"train_days ({train_days}) must exceed horizon + embargo ({gap}) "
            "so purged train set is non-empty."
        )
    if test_days > 0 and val_days <= gap:
        raise ValueError(
            f"val_days ({val_days}) must exceed horizon + embargo ({gap}) "
            "so purged val set is non-empty."
        )

    unique_dates = _sorted_unique_dates(dates)
    n_dates = len(unique_dates)
    folds: list[WalkForwardFold] = []

    start = 0
    fold_id = 0
    while True:
        val_start_idx = start + train_days
        test_start_idx = val_start_idx + val_days
        test_end_idx = test_start_idx + test_days

        if test_end_idx > n_dates:
            break

        # Strict purge + embargo: retain i with i + horizon + embargo < val_start_idx
        train_cutoff = val_start_idx - gap
        train_dates = unique_dates[start:train_cutoff]
        n_purged_train_val = (val_start_idx - start) - len(train_dates)

        if test_days > 0:
            val_cutoff = test_start_idx - gap
            val_dates = unique_dates[val_start_idx:val_cutoff]
            n_purged_val_test = (test_start_idx - val_start_idx) - len(val_dates)
            test_dates = unique_dates[test_start_idx:test_end_idx]
        else:
            val_dates = unique_dates[val_start_idx:test_start_idx]
            n_purged_val_test = 0
            test_dates = []

        fold = WalkForwardFold(
            fold_id=fold_id,
            train_dates=train_dates,
            val_dates=val_dates,
            test_dates=test_dates,
            n_purged_train_val=n_purged_train_val,
            n_purged_val_test=n_purged_val_test,
        )
        verify_fold_zero_overlap(fold, unique_dates, horizon=horizon, embargo=embargo)
        folds.append(fold)

        start += resolved_step
        fold_id += 1

    return folds


def fixed_date_split(
    dates: Sequence[dt.date | dt.datetime | str],
    train_end: dt.date | dt.datetime | str,
    val_start: dt.date | dt.datetime | str,
    val_end: dt.date | dt.datetime | str,
    test_start: dt.date | dt.datetime | str | None = None,
    test_end: dt.date | dt.datetime | str | None = None,
    horizon: int = 5,
    embargo: int = 5,
    allow_test: bool = False,
    include_test: bool = False,
    train_start: dt.date | dt.datetime | str | None = None,
) -> WalkForwardFold:
    """Create a fixed calendar-date split with purge, embargo, and test-period lock.

    Test-period lock rules:
    - If `include_test=True` while `allow_test=False`, raises `PermissionError`.
    - When `allow_test=False`, `test_dates` is always returned as `[]`.
    - Even when `allow_test=False`, if `test_start` falls within `dates`, `val_dates` is
      still purged and embargoed relative to `test_start` so validation labels can never
      touch the locked test window.
    """
    if include_test and not allow_test:
        raise PermissionError(
            "Test-period lock violation: include_test=True is forbidden when allow_test=False."
        )
    if horizon < 0 or embargo < 0:
        raise ValueError(f"horizon ({horizon}) and embargo ({embargo}) must be non-negative.")

    unique_dates = _sorted_unique_dates(dates)
    date_to_idx = {d: idx for idx, d in enumerate(unique_dates)}

    tr_start_d = _normalize_date(train_start) if train_start is not None else None
    tr_end_d = _normalize_date(train_end)
    va_start_d = _normalize_date(val_start)
    va_end_d = _normalize_date(val_end)
    te_start_d = _normalize_date(test_start) if test_start is not None else None
    te_end_d = _normalize_date(test_end) if test_end is not None else None

    raw_train = [
        d for d in unique_dates if (tr_start_d is None or d >= tr_start_d) and d <= tr_end_d
    ]
    raw_val = [d for d in unique_dates if va_start_d <= d <= va_end_d]
    raw_test: list[dt.date] = []
    if te_start_d is not None and te_end_d is not None:
        raw_test = [d for d in unique_dates if te_start_d <= d <= te_end_d]

    gap = horizon + embargo

    # Purge + embargo train relative to first validation date
    if raw_val:
        val_start_idx = date_to_idx[raw_val[0]]
        train_dates = [d for d in raw_train if date_to_idx[d] + gap < val_start_idx]
        n_purged_train_val = len(raw_train) - len(train_dates)
    else:
        train_dates = raw_train
        n_purged_train_val = 0

    # Purge + embargo val relative to first test-period trading date (if present in dates)
    first_test_idx: int | None = None
    if raw_test:
        first_test_idx = date_to_idx[raw_test[0]]
    elif te_start_d is not None:
        for idx, d in enumerate(unique_dates):
            if d >= te_start_d:
                first_test_idx = idx
                break

    if first_test_idx is not None:
        val_dates = [d for d in raw_val if date_to_idx[d] + gap < first_test_idx]
        n_purged_val_test = len(raw_val) - len(val_dates)
    else:
        val_dates = raw_val
        n_purged_val_test = 0

    final_test_dates = raw_test if allow_test else []

    fold = WalkForwardFold(
        fold_id=0,
        train_dates=train_dates,
        val_dates=val_dates,
        test_dates=final_test_dates,
        n_purged_train_val=n_purged_train_val,
        n_purged_val_test=n_purged_val_test,
    )
    verify_fold_zero_overlap(fold, unique_dates, horizon=horizon, embargo=embargo)
    return fold
