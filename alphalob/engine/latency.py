"""Deterministic bidirectional latency generator for the L2 matching engine.

Produces uplink (``order_latency_ns``) and downlink (``feed_latency_ns``)
latencies in integer nanoseconds, clamped to ``>= 0``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

NS_PER_MS: int = 1_000_000

__all__ = [
    "NS_PER_MS",
    "ms_to_ns",
    "generate_latency_ns",
    "generate_bidirectional_latency_ns",
    "LatencyModel",
]


def ms_to_ns(ms: float) -> int:
    """Convert non-negative milliseconds to integer nanoseconds (>= 0)."""
    if ms < 0.0:
        raise ValueError(f"Milliseconds must be >= 0, got {ms}")
    return max(0, int(round(ms * NS_PER_MS)))


def _sample_from_rng(
    rng: np.random.Generator,
    base_ms: float,
    jitter_ms: float,
    size: int | None,
) -> np.int64 | np.ndarray:
    if base_ms < 0.0:
        raise ValueError(f"base_ms must be >= 0, got {base_ms}")
    if jitter_ms < 0.0:
        raise ValueError(f"jitter_ms must be >= 0, got {jitter_ms}")

    if size is None:
        if jitter_ms == 0.0:
            return np.int64(ms_to_ns(base_ms))
        val_ms = base_ms + float(rng.normal(0.0, jitter_ms))
        if val_ms < 0.0:
            val_ms = 0.0
        return np.int64(max(0, int(round(val_ms * NS_PER_MS))))

    if size < 0:
        raise ValueError(f"size must be >= 0, got {size}")
    if size == 0:
        return np.empty(0, dtype=np.int64)
    if jitter_ms == 0.0:
        return np.full(size, ms_to_ns(base_ms), dtype=np.int64)

    samples_ms = base_ms + rng.normal(0.0, jitter_ms, size=size)
    samples_ms = np.maximum(0.0, samples_ms)
    samples_ns = np.rint(samples_ms * NS_PER_MS).astype(np.int64)
    return np.maximum(np.int64(0), samples_ns)


def generate_latency_ns(
    base_ms: float,
    jitter_ms: float = 0.0,
    seed: int = 42,
    size: int | None = None,
) -> np.int64 | np.ndarray:
    """Generate deterministic latency scalar or int64 array in nanoseconds (>= 0).

    Parameters
    ----------
    base_ms : float
        Mean/base latency in milliseconds (>= 0).
    jitter_ms : float, default 0.0
        Gaussian jitter standard deviation in milliseconds (>= 0).
    seed : int, default 42
        Random seed for deterministic sampling.
    size : int | None, default None
        If None, returns a single ``np.int64`` scalar; otherwise returns a 1-D
        ``np.ndarray`` of dtype ``np.int64`` and shape ``(size,)``.
    """
    rng = np.random.default_rng(seed)
    return _sample_from_rng(rng, base_ms, jitter_ms, size)


def generate_bidirectional_latency_ns(
    order_base_ms: float,
    feed_base_ms: float,
    jitter_ms: float = 0.0,
    seed: int = 42,
    size: int | None = None,
) -> tuple[np.int64 | np.ndarray, np.int64 | np.ndarray]:
    """Generate deterministic (order_latency_ns, feed_latency_ns) pair clamped >= 0."""
    ss = np.random.SeedSequence(seed)
    child_order, child_feed = ss.spawn(2)
    order_lat = _sample_from_rng(
        np.random.default_rng(child_order), order_base_ms, jitter_ms, size
    )
    feed_lat = _sample_from_rng(
        np.random.default_rng(child_feed), feed_base_ms, jitter_ms, size
    )
    return order_lat, feed_lat


class LatencyModel:
    """Stateful deterministic bidirectional latency sampler."""

    def __init__(
        self,
        order_base_ms: float = 5.0,
        feed_base_ms: float = 5.0,
        jitter_ms: float = 0.0,
        seed: int = 42,
    ) -> None:
        if order_base_ms < 0.0:
            raise ValueError(f"order_base_ms must be >= 0, got {order_base_ms}")
        if feed_base_ms < 0.0:
            raise ValueError(f"feed_base_ms must be >= 0, got {feed_base_ms}")
        if jitter_ms < 0.0:
            raise ValueError(f"jitter_ms must be >= 0, got {jitter_ms}")
        self.order_base_ms = float(order_base_ms)
        self.feed_base_ms = float(feed_base_ms)
        self.jitter_ms = float(jitter_ms)
        self.seed = int(seed)
        self.reset(self.seed)

    def reset(self, seed: int | None = None) -> None:
        """Reset internal RNG streams deterministically."""
        actual_seed = self.seed if seed is None else int(seed)
        self.seed = actual_seed
        ss = np.random.SeedSequence(actual_seed)
        c_order, c_feed = ss.spawn(2)
        self._order_rng = np.random.default_rng(c_order)
        self._feed_rng = np.random.default_rng(c_feed)

    def sample_order_latency_ns(
        self, size: int | None = None
    ) -> np.int64 | np.ndarray:
        """Sample uplink order latency in nanoseconds (>= 0)."""
        return _sample_from_rng(
            self._order_rng, self.order_base_ms, self.jitter_ms, size
        )

    def sample_feed_latency_ns(
        self, size: int | None = None
    ) -> np.int64 | np.ndarray:
        """Sample downlink market-data feed latency in nanoseconds (>= 0)."""
        return _sample_from_rng(
            self._feed_rng, self.feed_base_ms, self.jitter_ms, size
        )

    def sample_pair_ns(
        self, size: int | None = None
    ) -> tuple[np.int64 | np.ndarray, np.int64 | np.ndarray]:
        """Sample (order_latency_ns, feed_latency_ns) pair."""
        return (
            self.sample_order_latency_ns(size=size),
            self.sample_feed_latency_ns(size=size),
        )

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> LatencyModel:
        """Construct from configs/exec.yaml dictionary."""
        engine_cfg = cfg.get("engine", cfg)
        seed = int(cfg.get("seed", engine_cfg.get("seed", 42)))
        return cls(
            order_base_ms=float(engine_cfg.get("order_latency_ms", 5.0)),
            feed_base_ms=float(engine_cfg.get("feed_latency_ms", 5.0)),
            jitter_ms=float(engine_cfg.get("latency_jitter_ms", 0.0)),
            seed=seed,
        )
