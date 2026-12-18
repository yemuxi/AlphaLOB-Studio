"""Gym-like causal RL environment for optimal parent-order execution on ``InteractiveLOBEnv``.

Strict Causality & Realism Guarantees:
- Observations are built EXCLUSIVELY from ``InteractiveLOBEnv.get_snapshot(n_levels=5)``
  (which reflects market events only up to ``current_ts_ns - feed_latency_ns``) and the
  agent's own realized execution state. Zero future data is ever accessed.
- All order submissions and cancellations respect ``order_latency_ns`` and
  ``queue_model_id``.
- Final-step automatic terminal cleanup sweeps remaining inventory so completion
  ratio stays near 100%.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from alphalob.engine.lob_engine import InteractiveLOBEnv, QTY_EPS
from alphalob.execution.algos import _extract_reference_price
from alphalob.execution.is_metrics import compute_implementation_shortfall
from alphalob.schema import (
    FILL_RECORD_DTYPE,
    ORDER_TYPE_LIMIT,
    ORDER_TYPE_MARKET,
    SIDE_ASK,
    SIDE_BID,
)

__all__ = [
    "OBS_DIM",
    "N_ACTIONS",
    "SLICE_MULTIPLIERS",
    "AGGRESSIVENESS_LEVELS",
    "OptimalExecutionEnv",
]

OBS_DIM: int = 6
SLICE_MULTIPLIERS: tuple[float, float, float] = (0.5, 1.0, 1.5)
AGGRESSIVENESS_LEVELS: tuple[str, str, str] = (
    "passive_touch",
    "passive_improve_or_touch",
    "aggressive_market",
)
N_ACTIONS: int = len(SLICE_MULTIPLIERS) * len(AGGRESSIVENESS_LEVELS)  # 9


class OptimalExecutionEnv:
    """Parent-order optimal execution RL environment wrapping ``InteractiveLOBEnv``.

    Observation vector (6-dim ``np.float32``, strictly causal):
        0. ``remaining_qty_ratio``: ``remaining_qty / target_qty`` in ``[0, 1]``
        1. ``remaining_time_ratio``: ``steps_remaining / n_steps`` in ``[0, 1]``
        2. ``spread_bps``: observed top-of-book spread in bps
        3. ``top5_depth_imbalance``: side-aligned top-5 depth imbalance in ``[-1, 1]``
        4. ``recent_vol_bps``: rolling std of recent observed mid-price returns in bps
        5. ``signed_drift_bps``: ``side * (mid - arrival_price) / arrival_price * 10000``

    Discrete action space (9 actions = 3 slice rates x 3 aggressiveness levels):
        - Slice rate multipliers on ``remaining_qty / steps_left``: ``{0.5, 1.0, 1.5}``
        - Aggressiveness: ``{passive_touch, passive_improve_or_touch, aggressive_market}``
        - Automatic terminal market sweep on the final step for near-100% completion.

    Step reward:
        Negative incremental Implementation Shortfall (in bps weighted by slice fraction)
        plus a penalty for any unfinished inventory at horizon end.
    """

    obs_dim: int = OBS_DIM
    n_actions: int = N_ACTIONS

    def __init__(
        self,
        horizon_seconds: float = 300.0,
        decision_interval_seconds: float = 15.0,
        side: int = int(SIDE_BID),
        target_qty: float = 1.0,
        latency_ms: float = 5.0,
        queue_model: str = "prob_power",
        tick_size: float = 0.1,
        queue_power_alpha: float = 2.0,
        latency_jitter_ms: float = 0.0,
        unfinished_penalty_bps: float = 25.0,
        seed: int = 42,
        events: np.ndarray | None = None,
        start_ts_ns: int | None = None,
    ) -> None:
        if float(horizon_seconds) <= 0.0:
            raise ValueError(f"horizon_seconds must be > 0, got {horizon_seconds}")
        if float(decision_interval_seconds) <= 0.0:
            raise ValueError(
                f"decision_interval_seconds must be > 0, got {decision_interval_seconds}"
            )
        if int(side) not in (int(SIDE_BID), int(SIDE_ASK)):
            raise ValueError(f"side must be +1 (BUY) or -1 (SELL), got {side}")
        if float(target_qty) <= 0.0 or not math.isfinite(float(target_qty)):
            raise ValueError(f"target_qty must be positive finite, got {target_qty}")
        if float(latency_ms) < 0.0:
            raise ValueError(f"latency_ms must be >= 0, got {latency_ms}")
        if float(latency_jitter_ms) < 0.0:
            raise ValueError(f"latency_jitter_ms must be >= 0, got {latency_jitter_ms}")
        if float(tick_size) <= 0.0:
            raise ValueError(f"tick_size must be > 0, got {tick_size}")

        self.horizon_seconds = float(horizon_seconds)
        self.decision_interval_seconds = float(decision_interval_seconds)
        self.horizon_ns = int(round(self.horizon_seconds * 1_000_000_000.0))
        self.decision_interval_ns = int(round(self.decision_interval_seconds * 1_000_000_000.0))
        self.n_steps = max(1, int(math.ceil(self.horizon_ns / self.decision_interval_ns)))

        self.side = int(side)
        self.target_qty = float(target_qty)
        self.latency_ms = float(latency_ms)
        self.latency_jitter_ms = float(latency_jitter_ms)
        self.queue_model = str(queue_model)
        self.tick_size = float(tick_size)
        self.queue_power_alpha = float(queue_power_alpha)
        self.unfinished_penalty_bps = float(unfinished_penalty_bps)
        self.seed = int(seed)

        order_lat_ns = int(round(self.latency_ms * 1_000_000.0))
        feed_lat_ns = int(round(self.latency_ms * 1_000_000.0))
        jitter_ns = int(round(self.latency_jitter_ms * 1_000_000.0))

        self.lob_env = InteractiveLOBEnv(
            tick_size=self.tick_size,
            queue_model_id=self.queue_model,
            queue_power_alpha=self.queue_power_alpha,
            order_latency_ns=order_lat_ns,
            feed_latency_ns=feed_lat_ns,
            latency_jitter_ns=jitter_ns,
            seed=self.seed,
        )

        self._default_events = events
        self._default_start_ts_ns = start_ts_ns

        # Episode runtime state
        self.effective_start_ts_ns: int = 0
        self.end_ts_ns: int = 0
        self.arrival_price: float = 1.0
        self.terminal_price: float = 1.0
        self.last_valid_mid: float = 1.0
        self.step_idx: int = 0
        self.filled_qty: float = 0.0
        self.remaining_qty: float = self.target_qty
        self.done: bool = False
        self.total_reward: float = 0.0
        self._obs_mid_history: list[float] = []

    @staticmethod
    def decode_action(action: int) -> tuple[float, int]:
        """Decode discrete action index ``0..8`` into ``(slice_rate_mult, aggr_idx)``."""
        a = int(action)
        if a < 0 or a >= N_ACTIONS:
            raise ValueError(f"action must be in [0, {N_ACTIONS - 1}], got {action}")
        rate_idx = a // len(AGGRESSIVENESS_LEVELS)
        aggr_idx = a % len(AGGRESSIVENESS_LEVELS)
        return SLICE_MULTIPLIERS[rate_idx], aggr_idx

    def _cancel_wait_ns(self) -> int:
        return int(self.lob_env.order_latency_ns + 5 * self.lob_env.latency_jitter_ns + 1)

    def _record_mid(self, snap: dict[str, Any]) -> float:
        mid = _extract_reference_price(snap, self.tick_size, self.last_valid_mid)
        self.last_valid_mid = mid
        self._obs_mid_history.append(mid)
        if len(self._obs_mid_history) > 16:
            self._obs_mid_history = self._obs_mid_history[-16:]
        return mid

    def _build_obs(self, snap: dict[str, Any]) -> np.ndarray:
        """Build strictly causal 6-dim observation exclusively from ``snap`` and own state."""
        rem_qty_ratio = float(np.clip(self.remaining_qty / self.target_qty, 0.0, 1.0))
        rem_time_ratio = float(
            np.clip(float(self.n_steps - self.step_idx) / float(self.n_steps), 0.0, 1.0)
        )

        mid = float(snap.get("mid_price", float("nan")))
        spread_ticks = int(snap.get("spread_ticks", -1))
        if math.isfinite(mid) and mid > 0.0 and spread_ticks >= 0:
            spread_bps = float(
                np.clip((float(spread_ticks) * self.tick_size) / mid * 10000.0, 0.0, 500.0)
            )
            cur_mid = mid
        else:
            spread_bps = 0.0
            cur_mid = self.last_valid_mid

        raw_imb = float(snap.get("imbalance", 0.0))
        if not math.isfinite(raw_imb):
            raw_imb = 0.0
        top5_imb = float(np.clip(float(self.side) * raw_imb, -1.0, 1.0))

        mids = self._obs_mid_history[-10:]
        if len(mids) >= 3:
            arr = np.asarray(mids, dtype=np.float64)
            rets_bps = np.diff(arr) / np.maximum(arr[:-1], 1e-12) * 10000.0
            recent_vol_bps = float(np.clip(float(np.std(rets_bps, ddof=1)), 0.0, 500.0))
        elif len(mids) == 2:
            ret_bps = abs(mids[1] - mids[0]) / max(mids[0], 1e-12) * 10000.0
            recent_vol_bps = float(np.clip(ret_bps, 0.0, 500.0))
        else:
            recent_vol_bps = 0.0

        if math.isfinite(cur_mid) and cur_mid > 0.0 and self.arrival_price > 0.0:
            signed_drift_bps = float(
                np.clip(
                    float(self.side)
                    * (cur_mid - self.arrival_price)
                    / self.arrival_price
                    * 10000.0,
                    -500.0,
                    500.0,
                )
            )
        else:
            signed_drift_bps = 0.0

        obs = np.array(
            [
                rem_qty_ratio,
                rem_time_ratio,
                spread_bps,
                top5_imb,
                recent_vol_bps,
                signed_drift_bps,
            ],
            dtype=np.float32,
        )
        return obs

    def _incremental_is_bps(self, fills_list: list[np.ndarray]) -> float:
        total = 0.0
        for fills in fills_list:
            if len(fills) == 0:
                continue
            qtys = np.asarray(fills["qty"], dtype=np.float64)
            prices = np.asarray(fills["price_tick"], dtype=np.float64) * self.tick_size
            inc = (
                (qtys / self.target_qty)
                * float(self.side)
                * ((prices - self.arrival_price) / self.arrival_price)
                * 10000.0
            )
            total += float(np.sum(inc))
        return total

    def reset(
        self,
        events: np.ndarray | None = None,
        start_ts_ns: int | None = None,
        horizon_ns: int | None = None,
        decision_interval_ns: int | None = None,
        side: int | None = None,
        target_qty: float | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """Reset the environment for a new parent-order execution episode."""
        ev = events if events is not None else self._default_events
        if ev is None or len(ev) == 0:
            raise ValueError("Non-empty events array must be provided to OptimalExecutionEnv.reset.")

        if horizon_ns is not None:
            if int(horizon_ns) <= 0:
                raise ValueError(f"horizon_ns must be > 0, got {horizon_ns}")
            self.horizon_ns = int(horizon_ns)
            self.horizon_seconds = float(self.horizon_ns) * 1e-9
        if decision_interval_ns is not None:
            if int(decision_interval_ns) <= 0:
                raise ValueError(f"decision_interval_ns must be > 0, got {decision_interval_ns}")
            self.decision_interval_ns = int(decision_interval_ns)
            self.decision_interval_seconds = float(self.decision_interval_ns) * 1e-9
        self.n_steps = max(1, int(math.ceil(self.horizon_ns / self.decision_interval_ns)))

        if side is not None:
            if int(side) not in (int(SIDE_BID), int(SIDE_ASK)):
                raise ValueError(f"side must be +1 or -1, got {side}")
            self.side = int(side)
        if target_qty is not None:
            if float(target_qty) <= 0.0 or not math.isfinite(float(target_qty)):
                raise ValueError(f"target_qty must be positive finite, got {target_qty}")
            self.target_qty = float(target_qty)

        t0 = int(ev[0]["ts_ns"])
        req_start = (
            int(start_ts_ns)
            if start_ts_ns is not None
            else (int(self._default_start_ts_ns) if self._default_start_ts_ns is not None else t0)
        )

        if req_start > t0:
            start_idx = int(np.searchsorted(ev["ts_ns"], req_start, side="right"))
            start_idx = min(start_idx, len(ev))
            self.lob_env.reset(ev, start_idx=start_idx, seed=seed)
            if self.lob_env.current_ts_ns < req_start:
                self.lob_env.advance_to(req_start)
        else:
            self.lob_env.reset(ev, start_idx=0, seed=seed)
            if req_start > self.lob_env.current_ts_ns:
                self.lob_env.advance_to(req_start)

        self.effective_start_ts_ns = int(self.lob_env.current_ts_ns)
        self.end_ts_ns = self.effective_start_ts_ns + self.horizon_ns

        valid_ticks = ev["price_tick"][ev["price_tick"] > 0]
        anchor_px = (
            float(valid_ticks[0]) * self.tick_size if len(valid_ticks) > 0 else self.tick_size
        )
        snap = self.lob_env.get_snapshot(n_levels=5)
        self.arrival_price = _extract_reference_price(snap, self.tick_size, anchor_px)
        self.terminal_price = self.arrival_price
        self.last_valid_mid = self.arrival_price

        self.step_idx = 0
        self.filled_qty = 0.0
        self.remaining_qty = self.target_qty
        self.done = False
        self.total_reward = 0.0
        self._obs_mid_history = [self.arrival_price]

        return self._build_obs(snap)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Execute one decision interval under ``action`` and return ``(obs, reward, done, info)``."""
        if self.done:
            raise RuntimeError("Episode already finished. Call reset() before step().")

        rate_mult, aggr_idx = self.decode_action(action)
        k = self.step_idx
        is_final = k == self.n_steps - 1

        step_end = (
            self.end_ts_ns
            if is_final
            else min(self.end_ts_ns, self.effective_start_ts_ns + (k + 1) * self.decision_interval_ns)
        )
        cancel_wait = self._cancel_wait_ns()
        step_fills: list[np.ndarray] = []

        # 1. Cancel any open/pending orders from previous step and wait for ack
        if self.lob_env.open_orders or self.lob_env._pending_orders:
            self.lob_env.cancel_all_open()
            wait_ts = min(step_end, self.lob_env.current_ts_ns + cancel_wait)
            if wait_ts >= self.lob_env.current_ts_ns:
                f = self.lob_env.advance_to(wait_ts)
                if len(f) > 0:
                    step_fills.append(f)

        all_f = self.lob_env.all_fills
        self.filled_qty = float(np.sum(all_f["qty"])) if len(all_f) > 0 else 0.0
        self.remaining_qty = max(0.0, self.target_qty - self.filled_qty)

        # 2. Submit new child order according to policy action (or automatic final sweep)
        if self.remaining_qty > QTY_EPS:
            if is_final:
                self.lob_env.submit_order(
                    ORDER_TYPE_MARKET,
                    np.int8(self.side),
                    0,
                    self.remaining_qty,
                )
                sweep_ts = max(step_end, self.lob_env.current_ts_ns + cancel_wait)
                f = self.lob_env.advance_to(sweep_ts)
                if len(f) > 0:
                    step_fills.append(f)
            else:
                steps_left = max(1, self.n_steps - k)
                slice_qty = min(
                    self.remaining_qty,
                    rate_mult * (self.remaining_qty / float(steps_left)),
                )
                if slice_qty > QTY_EPS:
                    snap_now = self.lob_env.get_snapshot(n_levels=5)
                    bb = int(snap_now["best_bid_tick"])
                    ba = int(snap_now["best_ask_tick"])
                    spread_ticks = int(snap_now["spread_ticks"])

                    touch_tick = bb if self.side == int(SIDE_BID) else ba
                    if aggr_idx == 2 or touch_tick <= 0:
                        self.lob_env.submit_order(
                            ORDER_TYPE_MARKET,
                            np.int8(self.side),
                            0,
                            slice_qty,
                        )
                    elif aggr_idx == 1:
                        if spread_ticks >= 2 and bb > 0 and ba > 0:
                            price_tick = bb + 1 if self.side == int(SIDE_BID) else ba - 1
                        else:
                            price_tick = touch_tick
                        self.lob_env.submit_order(
                            ORDER_TYPE_LIMIT,
                            np.int8(self.side),
                            price_tick,
                            slice_qty,
                        )
                    else:
                        self.lob_env.submit_order(
                            ORDER_TYPE_LIMIT,
                            np.int8(self.side),
                            touch_tick,
                            slice_qty,
                        )

                adv_ts = max(step_end, self.lob_env.current_ts_ns)
                f = self.lob_env.advance_to(adv_ts)
                if len(f) > 0:
                    step_fills.append(f)
        else:
            adv_ts = max(step_end, self.lob_env.current_ts_ns)
            if adv_ts > self.lob_env.current_ts_ns:
                f = self.lob_env.advance_to(adv_ts)
                if len(f) > 0:
                    step_fills.append(f)

        # 3. Update filled state and advance step counter
        all_f = self.lob_env.all_fills
        self.filled_qty = float(np.sum(all_f["qty"])) if len(all_f) > 0 else 0.0
        self.remaining_qty = max(0.0, self.target_qty - self.filled_qty)
        self.step_idx += 1
        self.done = (self.step_idx >= self.n_steps) or (self.remaining_qty <= QTY_EPS)

        # 4. If episode finished, cancel any lingering open/pending orders
        if self.done and (self.lob_env.open_orders or self.lob_env._pending_orders):
            self.lob_env.cancel_all_open()
            f = self.lob_env.advance_to(self.lob_env.current_ts_ns + cancel_wait)
            if len(f) > 0:
                step_fills.append(f)
            all_f = self.lob_env.all_fills
            self.filled_qty = float(np.sum(all_f["qty"])) if len(all_f) > 0 else 0.0
            self.remaining_qty = max(0.0, self.target_qty - self.filled_qty)

        # 5. Compute step reward = -incremental_IS_bps (- terminal unfinished penalty if done)
        inc_is_bps = self._incremental_is_bps(step_fills)
        reward = -inc_is_bps

        snap_after = self.lob_env.get_snapshot(n_levels=5)
        cur_mid = self._record_mid(snap_after)

        if self.done:
            self.terminal_price = cur_mid
            if self.remaining_qty > QTY_EPS:
                unfilled_frac = self.remaining_qty / self.target_qty
                raw_opp_bps = (
                    float(self.side)
                    * (self.terminal_price - self.arrival_price)
                    / self.arrival_price
                    * 10000.0
                )
                reward -= unfilled_frac * (max(raw_opp_bps, 0.0) + self.unfinished_penalty_bps)

        self.total_reward += float(reward)
        obs = self._build_obs(snap_after)

        step_filled_qty = (
            float(sum(float(np.sum(f["qty"])) for f in step_fills)) if step_fills else 0.0
        )
        info: dict[str, Any] = {
            "step_idx": self.step_idx,
            "action": int(action),
            "rate_mult": rate_mult,
            "aggr_level": AGGRESSIVENESS_LEVELS[aggr_idx],
            "step_filled_qty": step_filled_qty,
            "filled_qty": self.filled_qty,
            "remaining_qty": self.remaining_qty,
            "incremental_is_bps": inc_is_bps,
            "observed_ts_ns": int(snap_after["observed_ts_ns"]),
        }
        return obs, float(reward), bool(self.done), info

    def get_episode_result(self) -> dict[str, Any]:
        """Compute full episode Implementation Shortfall summary dictionary."""
        fills = self.lob_env.all_fills
        if len(fills) == 0:
            fills = np.empty(0, dtype=FILL_RECORD_DTYPE)
        metrics = compute_implementation_shortfall(
            fills=fills,
            target_qty=self.target_qty,
            side=self.side,
            arrival_price=self.arrival_price,
            tick_size=self.tick_size,
            terminal_price=self.terminal_price,
        )
        metrics["algo"] = "rl_ppo"
        metrics["fills"] = fills
        metrics["total_reward"] = float(self.total_reward)
        metrics["n_steps_executed"] = int(self.step_idx)
        return metrics
