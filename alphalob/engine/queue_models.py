"""Queue-position cancellation models (hftbacktest-style) in pure Python and Numba.

Implements three cancellation attribution models with bit-exact parity between
pure Python reference functions and Numba ``@njit(cache=True)`` kernels:

- ``QUEUE_MODEL_RISK_AVERSE (0)``: Conservative model assuming cancellations
  happen behind our order first; ``ahead_qty`` only shrinks if
  ``new_level_qty < ahead_qty`` (i.e. ``ahead_qty = min(ahead_qty, new_level_qty)``).
- ``QUEUE_MODEL_PROPORTIONAL (1)``: Proportional reduction of ``ahead_qty`` by
  ``cancel_qty * (ahead_qty / max(prev_level_qty, 1e-12))``, clamped to
  ``[0.0, new_level_qty]``.
- ``QUEUE_MODEL_PROB_POWER (2)``: hftbacktest power probability model with
  ``f(x) = x**alpha``, ``prob_behind = f(behind) / (f(ahead) + f(behind))``,
  ``prob_ahead = 1.0 - prob_behind``, and
  ``ahead_qty = ahead_qty - cancel_qty * prob_ahead``, clamped to
  ``[0.0, new_level_qty]``.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from alphalob.schema import (
    QUEUE_MODEL_PROB_POWER,
    QUEUE_MODEL_PROPORTIONAL,
    QUEUE_MODEL_RISK_AVERSE,
)

__all__ = [
    "QUEUE_MODEL_RISK_AVERSE",
    "QUEUE_MODEL_PROPORTIONAL",
    "QUEUE_MODEL_PROB_POWER",
    "queue_model_name_to_id",
    "queue_model_id_to_name",
    "update_queue_risk_averse_py",
    "update_queue_proportional_py",
    "update_queue_prob_power_py",
    "update_queue_pos_py",
    "update_queue_risk_averse_njit",
    "update_queue_proportional_njit",
    "update_queue_prob_power_njit",
    "update_queue_pos_njit",
]

_NAME_TO_ID: dict[str, np.int8] = {
    "risk_averse": QUEUE_MODEL_RISK_AVERSE,
    "proportional": QUEUE_MODEL_PROPORTIONAL,
    "prob_power": QUEUE_MODEL_PROB_POWER,
}

_ID_TO_NAME: dict[int, str] = {
    int(QUEUE_MODEL_RISK_AVERSE): "risk_averse",
    int(QUEUE_MODEL_PROPORTIONAL): "proportional",
    int(QUEUE_MODEL_PROB_POWER): "prob_power",
}


def queue_model_name_to_id(name: str) -> np.int8:
    """Convert a queue model name ('risk_averse', 'proportional', 'prob_power') to np.int8."""
    key = name.strip().lower()
    if key not in _NAME_TO_ID:
        valid = ", ".join(sorted(_NAME_TO_ID.keys()))
        raise ValueError(f"Unknown queue model '{name}'. Valid options: {valid}")
    return _NAME_TO_ID[key]


def queue_model_id_to_name(model_id: int | np.int8) -> str:
    """Convert a numeric queue model id back to its canonical string name."""
    key = int(model_id)
    if key not in _ID_TO_NAME:
        raise ValueError(f"Unknown queue model id: {model_id}")
    return _ID_TO_NAME[key]


# ---------------------------------------------------------------------------
# Pure Python Reference Implementations
# ---------------------------------------------------------------------------


def update_queue_risk_averse_py(
    ahead_qty: float,
    prev_level_qty: float,
    new_level_qty: float,
) -> float:
    """Conservative risk-averse queue position update on level reduction."""
    if new_level_qty <= 0.0 or ahead_qty <= 0.0:
        return 0.0
    if new_level_qty >= prev_level_qty:
        return ahead_qty if ahead_qty <= new_level_qty else new_level_qty
    ahead = ahead_qty if ahead_qty <= prev_level_qty else prev_level_qty
    res = ahead if ahead <= new_level_qty else new_level_qty
    return res if res > 0.0 else 0.0


def update_queue_proportional_py(
    ahead_qty: float,
    prev_level_qty: float,
    new_level_qty: float,
) -> float:
    """Proportional queue position update on level reduction."""
    if new_level_qty <= 0.0 or ahead_qty <= 0.0:
        return 0.0
    if new_level_qty >= prev_level_qty:
        return ahead_qty if ahead_qty <= new_level_qty else new_level_qty
    ahead = ahead_qty if ahead_qty <= prev_level_qty else prev_level_qty
    cancel_qty = prev_level_qty - new_level_qty
    denom = prev_level_qty if prev_level_qty > 1e-12 else 1e-12
    res = ahead - cancel_qty * (ahead / denom)
    if res < 0.0:
        res = 0.0
    elif res > new_level_qty:
        res = new_level_qty
    return res


def update_queue_prob_power_py(
    ahead_qty: float,
    prev_level_qty: float,
    new_level_qty: float,
    alpha: float = 2.0,
) -> float:
    """hftbacktest power probability queue position update on level reduction."""
    if new_level_qty <= 0.0 or ahead_qty <= 0.0:
        return 0.0
    if new_level_qty >= prev_level_qty:
        return ahead_qty if ahead_qty <= new_level_qty else new_level_qty
    ahead = ahead_qty if ahead_qty <= prev_level_qty else prev_level_qty
    behind = prev_level_qty - ahead
    if behind < 0.0:
        behind = 0.0
    cancel_qty = prev_level_qty - new_level_qty
    f_ahead = math.pow(ahead, alpha) if ahead > 0.0 else 0.0
    f_behind = math.pow(behind, alpha) if behind > 0.0 else 0.0
    denom = f_ahead + f_behind
    if denom <= 1e-18:
        res = 0.0
    else:
        prob_behind = f_behind / denom
        prob_ahead = 1.0 - prob_behind
        res = ahead - cancel_qty * prob_ahead
    if res < 0.0:
        res = 0.0
    elif res > new_level_qty:
        res = new_level_qty
    return res


def update_queue_pos_py(
    ahead_qty: float,
    prev_level_qty: float,
    new_level_qty: float,
    queue_model_id: int | np.int8,
    alpha: float = 2.0,
) -> float:
    """Dispatch queue position update to the selected pure Python model."""
    mid = int(queue_model_id)
    if mid == 0:
        return update_queue_risk_averse_py(ahead_qty, prev_level_qty, new_level_qty)
    if mid == 1:
        return update_queue_proportional_py(ahead_qty, prev_level_qty, new_level_qty)
    if mid == 2:
        return update_queue_prob_power_py(ahead_qty, prev_level_qty, new_level_qty, alpha)
    raise ValueError(f"Unknown queue_model_id: {queue_model_id}")


# ---------------------------------------------------------------------------
# Numba @njit(cache=True) Implementations (bit-exact with Python above)
# ---------------------------------------------------------------------------


@njit(cache=True)
def update_queue_risk_averse_njit(
    ahead_qty: float,
    prev_level_qty: float,
    new_level_qty: float,
) -> float:
    """Conservative risk-averse queue position update (Numba kernel)."""
    if new_level_qty <= 0.0 or ahead_qty <= 0.0:
        return 0.0
    if new_level_qty >= prev_level_qty:
        return ahead_qty if ahead_qty <= new_level_qty else new_level_qty
    ahead = ahead_qty if ahead_qty <= prev_level_qty else prev_level_qty
    res = ahead if ahead <= new_level_qty else new_level_qty
    return res if res > 0.0 else 0.0


@njit(cache=True)
def update_queue_proportional_njit(
    ahead_qty: float,
    prev_level_qty: float,
    new_level_qty: float,
) -> float:
    """Proportional queue position update (Numba kernel)."""
    if new_level_qty <= 0.0 or ahead_qty <= 0.0:
        return 0.0
    if new_level_qty >= prev_level_qty:
        return ahead_qty if ahead_qty <= new_level_qty else new_level_qty
    ahead = ahead_qty if ahead_qty <= prev_level_qty else prev_level_qty
    cancel_qty = prev_level_qty - new_level_qty
    denom = prev_level_qty if prev_level_qty > 1e-12 else 1e-12
    res = ahead - cancel_qty * (ahead / denom)
    if res < 0.0:
        res = 0.0
    elif res > new_level_qty:
        res = new_level_qty
    return res


@njit(cache=True)
def update_queue_prob_power_njit(
    ahead_qty: float,
    prev_level_qty: float,
    new_level_qty: float,
    alpha: float = 2.0,
) -> float:
    """hftbacktest power probability queue position update (Numba kernel)."""
    if new_level_qty <= 0.0 or ahead_qty <= 0.0:
        return 0.0
    if new_level_qty >= prev_level_qty:
        return ahead_qty if ahead_qty <= new_level_qty else new_level_qty
    ahead = ahead_qty if ahead_qty <= prev_level_qty else prev_level_qty
    behind = prev_level_qty - ahead
    if behind < 0.0:
        behind = 0.0
    cancel_qty = prev_level_qty - new_level_qty
    f_ahead = math.pow(ahead, alpha) if ahead > 0.0 else 0.0
    f_behind = math.pow(behind, alpha) if behind > 0.0 else 0.0
    denom = f_ahead + f_behind
    if denom <= 1e-18:
        res = 0.0
    else:
        prob_behind = f_behind / denom
        prob_ahead = 1.0 - prob_behind
        res = ahead - cancel_qty * prob_ahead
    if res < 0.0:
        res = 0.0
    elif res > new_level_qty:
        res = new_level_qty
    return res


@njit(cache=True)
def update_queue_pos_njit(
    ahead_qty: float,
    prev_level_qty: float,
    new_level_qty: float,
    queue_model_id: np.int8,
    alpha: float = 2.0,
) -> float:
    """Dispatch queue position update to the selected Numba kernel."""
    if queue_model_id == 0:
        return update_queue_risk_averse_njit(ahead_qty, prev_level_qty, new_level_qty)
    if queue_model_id == 1:
        return update_queue_proportional_njit(ahead_qty, prev_level_qty, new_level_qty)
    return update_queue_prob_power_njit(ahead_qty, prev_level_qty, new_level_qty, alpha)
