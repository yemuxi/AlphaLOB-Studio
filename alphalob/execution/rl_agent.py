"""PPO reinforcement-learning optimal execution agent and full evaluation suite.

ANTI-CHEATING & TEST-PERIOD LOCK:
- ``train_rl_executor`` STRICTLY forbids any episode with ``split == "test"`` or
  date/timestamps in ``configs/data.yaml`` ``crypto.test_dates`` (raises
  ``PermissionError``).
- ``evaluate_execution_suite`` enforces ``allow_test=False`` by default and raises
  ``PermissionError`` if test-split episodes are supplied without ``allow_test=True``.
- All evaluation summaries explicitly carry ``"simulated": True`` disclosure.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from torch.distributions import Categorical

from alphalob.config import load_yaml
from alphalob.engine.lob_engine import InteractiveLOBEnv
from alphalob.execution.algos import (
    AlmgrenChrissExecutor,
    TWAPExecutor,
    VWAPExecutor,
    _load_crypto_test_dates,
)
from alphalob.execution.is_metrics import compute_paired_is_stats
from alphalob.execution.rl_env import N_ACTIONS, OBS_DIM, OptimalExecutionEnv
from alphalob.schema import (
    EXECUTION_IS_SCHEMA,
    cast_polars_schema,
    validate_polars_schema,
)

__all__ = [
    "ActorCriticMLP",
    "PPOExecutionAgent",
    "train_rl_executor",
    "evaluate_execution_suite",
]

_SEC_PER_DAY = 86_400
_MIN_EPOCH_NS = 1_577_836_800_000_000_000  # 2020-01-01T00:00:00Z in ns
_SIM_DISCLOSURE = "simulated, calibrated on Binance trades and bookDepth"


def _utc_dates_from_ts_ns(events: np.ndarray) -> set[str]:
    """Extract distinct UTC ``YYYY-MM-DD`` strings from event ``ts_ns`` if epoch-based."""
    if events is None or len(events) == 0:
        return set()
    ts_ns = np.asarray(events["ts_ns"], dtype=np.int64)
    mask = ts_ns >= _MIN_EPOCH_NS
    if not np.any(mask):
        return set()
    day_ids = np.unique(ts_ns[mask] // (_SEC_PER_DAY * 1_000_000_000))
    out: set[str] = set()
    for did in day_ids:
        d_str = dt.datetime.fromtimestamp(int(did) * _SEC_PER_DAY, tz=dt.timezone.utc).strftime(
            "%Y-%m-%d"
        )
        out.add(d_str)
    return out


def _assert_no_test_episodes(
    episodes: Sequence[dict[str, Any]],
    cfg: dict[str, Any] | None,
    context: str,
) -> None:
    """Raise ``PermissionError`` if any episode belongs to the locked test split/dates."""
    test_dates = _load_crypto_test_dates(cfg)
    for idx, ep in enumerate(episodes):
        split = str(ep.get("split", "")).strip().lower()
        date_str = str(ep.get("date", "")).strip()
        ep_id = str(ep.get("episode_id", f"ep_{idx}"))
        if split == "test":
            raise PermissionError(
                f"Test-period lock violation in {context}: episode {ep_id!r} has split='test'."
            )
        if date_str in test_dates:
            raise PermissionError(
                f"Test-period lock violation in {context}: episode {ep_id!r} has "
                f"date {date_str!r} in locked crypto test_dates."
            )
        ev = ep.get("events")
        if ev is not None and len(ev) > 0:
            leak = _utc_dates_from_ts_ns(ev).intersection(test_dates)
            if leak:
                raise PermissionError(
                    f"Test-period lock violation in {context}: episode {ep_id!r} contains "
                    f"event timestamps from locked test_dates {sorted(leak)}."
                )


def _resolve_device(device: str) -> torch.device:
    req = str(device).strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)


class ActorCriticMLP(nn.Module):
    """Compact two-layer Actor-Critic MLP for 6-dim execution observations."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        n_actions: int = N_ACTIONS,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)

        # Stateless causal feature scaling (bps features scaled by 0.1)
        scale = torch.tensor([1.0, 1.0, 0.1, 1.0, 0.1, 0.1], dtype=torch.float32)
        if self.obs_dim != 6:
            scale = torch.ones(self.obs_dim, dtype=torch.float32)
        self.register_buffer("obs_scale", scale)

        self.actor_fc1 = nn.Linear(self.obs_dim, self.hidden_dim)
        self.actor_fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.actor_head = nn.Linear(self.hidden_dim, self.n_actions)

        self.critic_fc1 = nn.Linear(self.obs_dim, self.hidden_dim)
        self.critic_fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.critic_head = nn.Linear(self.hidden_dim, 1)

        _ortho_init(self.actor_fc1, math.sqrt(2.0))
        _ortho_init(self.actor_fc2, math.sqrt(2.0))
        _ortho_init(self.actor_head, 0.01)
        _ortho_init(self.critic_fc1, math.sqrt(2.0))
        _ortho_init(self.critic_fc2, math.sqrt(2.0))
        _ortho_init(self.critic_head, 1.0)

    def _norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(obs * self.obs_scale, -10.0, 10.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._norm_obs(obs)
        h_a = torch.tanh(self.actor_fc2(torch.tanh(self.actor_fc1(x))))
        logits = self.actor_head(h_a)
        h_c = torch.tanh(self.critic_fc2(torch.tanh(self.critic_fc1(x))))
        value = self.critic_head(h_c).squeeze(-1)
        return logits, value


class PPOExecutionAgent:
    """Proximal Policy Optimization (PPO) agent with GAE for optimal execution."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        n_actions: int = N_ACTIONS,
        hidden_dim: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        epochs_per_update: int = 4,
        minibatch_size: int = 64,
        max_grad_norm: float = 0.5,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.entropy_coef = float(entropy_coef)
        self.value_coef = float(value_coef)
        self.epochs_per_update = int(epochs_per_update)
        self.minibatch_size = int(minibatch_size)
        self.max_grad_norm = float(max_grad_norm)
        self.seed = int(seed)
        self.device = _resolve_device(device)

        torch.manual_seed(self.seed)
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self._rng = np.random.default_rng(self.seed)

        self.net = ActorCriticMLP(
            obs_dim=self.obs_dim,
            n_actions=self.n_actions,
            hidden_dim=self.hidden_dim,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr, eps=1e-5)

        self.training_history: list[dict[str, float]] = []
        self.train_dates: list[str] = []

    @torch.no_grad()
    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[int, float, float]:
        """Select action and return ``(action, log_prob, state_value)``."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, value = self.net(obs_t)
        dist = Categorical(logits=logits)
        if deterministic:
            action_t = torch.argmax(logits, dim=-1)
        else:
            # Sample deterministically from seeded NumPy RNG for cross-device reproducibility
            probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy().astype(np.float64)
            probs = np.clip(probs, 0.0, 1.0)
            p_sum = float(np.sum(probs))
            if p_sum <= 0.0 or not np.isfinite(p_sum):
                probs = np.full(self.n_actions, 1.0 / float(self.n_actions), dtype=np.float64)
            else:
                probs /= p_sum
            a_int = int(self._rng.choice(self.n_actions, p=probs))
            action_t = torch.tensor([a_int], dtype=torch.long, device=self.device)
        log_prob = dist.log_prob(action_t)
        return int(action_t.item()), float(log_prob.item()), float(value.item())

    def act(self, obs: np.ndarray, deterministic: bool = True) -> int:
        """Return discrete action index for ``obs``."""
        action, _, _ = self.select_action(obs, deterministic=deterministic)
        return action

    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        last_value: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Generalized Advantage Estimation (GAE) advantages and discounted returns."""
        n = len(rewards)
        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in range(n - 1, -1, -1):
            next_non_terminal = 0.0 if dones[t] else 1.0
            next_val = float(last_value) if t == n - 1 else float(values[t + 1])
            delta = float(rewards[t]) + self.gamma * next_val * next_non_terminal - float(values[t])
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            advantages[t] = float(gae)
        returns = advantages + values.astype(np.float32)
        return advantages, returns

    def update(
        self,
        obs_buf: np.ndarray,
        act_buf: np.ndarray,
        logp_buf: np.ndarray,
        ret_buf: np.ndarray,
        adv_buf: np.ndarray,
    ) -> dict[str, float]:
        """Run PPO clipped surrogate + value + entropy update epochs on a collected batch."""
        n_samples = len(obs_buf)
        if n_samples == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "total_loss": 0.0}

        obs_t = torch.as_tensor(obs_buf, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_buf, dtype=torch.long, device=self.device)
        old_logp_t = torch.as_tensor(logp_buf, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret_buf, dtype=torch.float32, device=self.device)
        adv_arr = np.asarray(adv_buf, dtype=np.float32)
        if n_samples > 1:
            adv_arr = (adv_arr - float(np.mean(adv_arr))) / (float(np.std(adv_arr)) + 1e-8)
        adv_t = torch.as_tensor(adv_arr, dtype=torch.float32, device=self.device)

        mb_size = min(self.minibatch_size, n_samples)
        pi_losses: list[float] = []
        v_losses: list[float] = []
        entropies: list[float] = []
        tot_losses: list[float] = []

        self.net.train()
        for _ in range(self.epochs_per_update):
            perm = self._rng.permutation(n_samples)
            for start in range(0, n_samples, mb_size):
                idx = perm[start : start + mb_size]
                idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)

                logits, values = self.net(obs_t[idx_t])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(act_t[idx_t])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - old_logp_t[idx_t])
                mb_adv = adv_t[idx_t]
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = 0.5 * torch.mean((values - ret_t[idx_t]) ** 2)
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                pi_losses.append(float(policy_loss.item()))
                v_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                tot_losses.append(float(loss.item()))

        self.net.eval()
        return {
            "policy_loss": float(np.mean(pi_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
            "total_loss": float(np.mean(tot_losses)),
        }

    def execute_episode(
        self,
        env: OptimalExecutionEnv,
        events: np.ndarray,
        start_ts_ns: int | None = None,
        horizon_ns: int | None = None,
        decision_interval_ns: int | None = None,
        side: int | None = None,
        target_qty: float | None = None,
        deterministic: bool = True,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run one deterministic (or stochastic) episode on ``OptimalExecutionEnv``."""
        self.net.eval()
        obs = env.reset(
            events=events,
            start_ts_ns=start_ts_ns,
            horizon_ns=horizon_ns,
            decision_interval_ns=decision_interval_ns,
            side=side,
            target_qty=target_qty,
            seed=seed,
        )
        done = False
        while not done:
            action = self.act(obs, deterministic=deterministic)
            obs, _, done, _ = env.step(action)
        return env.get_episode_result()

    def save(self, path: Path | str) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "obs_dim": self.obs_dim,
                "n_actions": self.n_actions,
                "hidden_dim": self.hidden_dim,
                "lr": self.lr,
                "gamma": self.gamma,
                "gae_lambda": self.gae_lambda,
                "clip_eps": self.clip_eps,
                "entropy_coef": self.entropy_coef,
                "value_coef": self.value_coef,
                "epochs_per_update": self.epochs_per_update,
                "minibatch_size": self.minibatch_size,
                "max_grad_norm": self.max_grad_norm,
                "seed": self.seed,
            },
            "state_dict": self.net.state_dict(),
            "train_dates": list(self.train_dates),
        }
        torch.save(payload, out_path)

    @classmethod
    def load(cls, path: Path | str, device: str = "cpu") -> PPOExecutionAgent:
        payload = torch.load(Path(path), map_location=_resolve_device(device), weights_only=True)
        cfg = payload["config"]
        agent = cls(device=device, **cfg)
        agent.net.load_state_dict(payload["state_dict"])
        agent.net.eval()
        agent.train_dates = list(payload.get("train_dates", []))
        return agent


def _resolve_exec_cfg(cfg: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Extract ``(engine_cfg, execution_cfg, ppo_cfg)`` merged with ``configs/exec.yaml``."""
    base: dict[str, Any] = {}
    try:
        base = load_yaml("exec")
    except FileNotFoundError:
        base = {}

    engine_cfg = dict(base.get("engine", {}))
    exec_cfg = dict(base.get("execution", {}))
    ppo_cfg = dict(exec_cfg.get("rl_ppo", {}))

    if cfg is not None:
        if "engine" in cfg and isinstance(cfg["engine"], dict):
            engine_cfg.update(cfg["engine"])
        if "execution" in cfg and isinstance(cfg["execution"], dict):
            for k, v in cfg["execution"].items():
                if k == "rl_ppo" and isinstance(v, dict):
                    ppo_cfg.update(v)
                else:
                    exec_cfg[k] = v
        if "rl_ppo" in cfg and isinstance(cfg["rl_ppo"], dict):
            ppo_cfg.update(cfg["rl_ppo"])
        # Allow flat overrides in unit tests (e.g. {"total_updates": 4, "hidden_dim": 32})
        for flat_k in (
            "hidden_dim",
            "lr",
            "gamma",
            "gae_lambda",
            "clip_eps",
            "entropy_coef",
            "value_coef",
            "epochs_per_update",
            "minibatch_size",
            "total_updates",
            "total_updates_mvp",
            "episodes_per_update",
            "device",
        ):
            if flat_k in cfg:
                ppo_cfg[flat_k] = cfg[flat_k]
        for eng_k in (
            "tick_size",
            "default_queue_model",
            "queue_power_alpha",
            "order_latency_ms",
            "latency_jitter_ms",
        ):
            if eng_k in cfg:
                engine_cfg[eng_k] = cfg[eng_k]

    return engine_cfg, exec_cfg, ppo_cfg


def _extract_episode_timing(
    ep: dict[str, Any],
    default_horizon_sec: float,
    default_interval_sec: float,
    default_tick_size: float,
) -> tuple[int, int, int, float]:
    ev = ep["events"]
    start_ts_ns = int(ep["start_ts_ns"]) if ep.get("start_ts_ns") is not None else int(ev[0]["ts_ns"])
    if ep.get("horizon_ns") is not None:
        horizon_ns = int(ep["horizon_ns"])
    else:
        h_sec = float(ep.get("horizon_seconds", default_horizon_sec))
        horizon_ns = int(round(h_sec * 1_000_000_000.0))
    if ep.get("decision_interval_ns") is not None:
        decision_interval_ns = int(ep["decision_interval_ns"])
    else:
        d_sec = float(ep.get("decision_interval_seconds", default_interval_sec))
        decision_interval_ns = int(round(d_sec * 1_000_000_000.0))
    tick_size = float(ep.get("tick_size", default_tick_size))
    return start_ts_ns, horizon_ns, decision_interval_ns, tick_size


def train_rl_executor(
    train_episodes: Sequence[dict[str, Any]],
    cfg: dict[str, Any] | None = None,
    seed: int = 42,
) -> PPOExecutionAgent:
    """Train ``PPOExecutionAgent`` STRICTLY on ``split == 'train'`` episodes.

    Args:
        train_episodes: Non-empty sequence of episode dicts, each containing
            ``events``, ``side``, ``target_qty``, ``date``, ``split`` (must NOT be ``"test"``),
            and optional timing fields.
        cfg: Optional config dict (full ``exec.yaml`` or flat PPO overrides).
        seed: Deterministic training seed.

    Returns:
        Trained ``PPOExecutionAgent``.

    Raises:
        PermissionError: If any episode has ``split == "test"`` or date/timestamps in
            ``configs/data.yaml`` ``crypto.test_dates``.
        ValueError: If ``train_episodes`` is empty.
    """
    if not train_episodes:
        raise ValueError("train_episodes cannot be empty.")

    # STRICT TEST-PERIOD LOCK
    _assert_no_test_episodes(train_episodes, cfg, context="train_rl_executor")

    engine_cfg, exec_cfg, ppo_cfg = _resolve_exec_cfg(cfg)

    default_tick_size = float(engine_cfg.get("tick_size", 0.1))
    default_qm = str(engine_cfg.get("default_queue_model", "prob_power"))
    queue_alpha = float(engine_cfg.get("queue_power_alpha", 2.0))
    default_lat_ms = float(engine_cfg.get("order_latency_ms", 5.0))
    jitter_ms = float(engine_cfg.get("latency_jitter_ms", 0.0))

    default_horizon_sec = float(exec_cfg.get("horizon_seconds", 300.0))
    default_interval_sec = float(exec_cfg.get("decision_interval_seconds", 15.0))

    total_updates = int(
        ppo_cfg.get("total_updates", ppo_cfg.get("total_updates_mvp", 40))
    )
    episodes_per_update = int(
        ppo_cfg.get("episodes_per_update", min(len(train_episodes), 4))
    )
    episodes_per_update = max(1, episodes_per_update)

    agent = PPOExecutionAgent(
        obs_dim=OBS_DIM,
        n_actions=N_ACTIONS,
        hidden_dim=int(ppo_cfg.get("hidden_dim", 64)),
        lr=float(ppo_cfg.get("lr", 3e-4)),
        gamma=float(ppo_cfg.get("gamma", 0.99)),
        gae_lambda=float(ppo_cfg.get("gae_lambda", 0.95)),
        clip_eps=float(ppo_cfg.get("clip_eps", 0.2)),
        entropy_coef=float(ppo_cfg.get("entropy_coef", 0.01)),
        value_coef=float(ppo_cfg.get("value_coef", 0.5)),
        epochs_per_update=int(ppo_cfg.get("epochs_per_update", 4)),
        minibatch_size=int(ppo_cfg.get("minibatch_size", 64)),
        seed=int(seed),
        device=str(ppo_cfg.get("device", "cpu")),
    )
    agent.train_dates = sorted({str(ep.get("date", "")) for ep in train_episodes if ep.get("date")})

    rng = np.random.default_rng(int(seed))
    n_train = len(train_episodes)

    env = OptimalExecutionEnv(
        horizon_seconds=default_horizon_sec,
        decision_interval_seconds=default_interval_sec,
        side=1,
        target_qty=1.0,
        latency_ms=default_lat_ms,
        queue_model=default_qm,
        tick_size=default_tick_size,
        queue_power_alpha=queue_alpha,
        latency_jitter_ms=jitter_ms,
        seed=int(seed),
    )

    for upd in range(total_updates):
        batch_obs: list[np.ndarray] = []
        batch_acts: list[int] = []
        batch_logps: list[float] = []
        batch_rets: list[np.ndarray] = []
        batch_advs: list[np.ndarray] = []
        ep_is_list: list[float] = []
        ep_rew_list: list[float] = []

        chosen = rng.integers(0, n_train, size=episodes_per_update)
        for roll_i, ep_idx in enumerate(chosen):
            ep = train_episodes[int(ep_idx)]
            start_ts_ns, horizon_ns, decision_interval_ns, tick_size = _extract_episode_timing(
                ep, default_horizon_sec, default_interval_sec, default_tick_size
            )
            env.tick_size = tick_size
            env.lob_env.tick_size = tick_size

            obs = env.reset(
                events=ep["events"],
                start_ts_ns=start_ts_ns,
                horizon_ns=horizon_ns,
                decision_interval_ns=decision_interval_ns,
                side=int(ep["side"]),
                target_qty=float(ep["target_qty"]),
                seed=int(seed) + upd * 1009 + roll_i,
            )

            ep_obs: list[np.ndarray] = []
            ep_acts: list[int] = []
            ep_logps: list[float] = []
            ep_rews: list[float] = []
            ep_vals: list[float] = []
            ep_dones: list[bool] = []

            done = False
            while not done:
                action, logp, val = agent.select_action(obs, deterministic=False)
                next_obs, reward, done, _ = env.step(action)
                ep_obs.append(obs)
                ep_acts.append(action)
                ep_logps.append(logp)
                ep_rews.append(reward)
                ep_vals.append(val)
                ep_dones.append(done)
                obs = next_obs

            if ep_obs:
                adv, ret = agent.compute_gae(
                    rewards=np.asarray(ep_rews, dtype=np.float32),
                    values=np.asarray(ep_vals, dtype=np.float32),
                    dones=np.asarray(ep_dones, dtype=np.bool_),
                    last_value=0.0,
                )
                batch_obs.extend(ep_obs)
                batch_acts.extend(ep_acts)
                batch_logps.extend(ep_logps)
                batch_advs.append(adv)
                batch_rets.append(ret)

            res = env.get_episode_result()
            if math.isfinite(float(res["is_bps"])):
                ep_is_list.append(float(res["is_bps"]))
            ep_rew_list.append(float(res["total_reward"]))

        if batch_obs:
            losses = agent.update(
                obs_buf=np.asarray(batch_obs, dtype=np.float32),
                act_buf=np.asarray(batch_acts, dtype=np.int64),
                logp_buf=np.asarray(batch_logps, dtype=np.float32),
                ret_buf=np.concatenate(batch_rets, axis=0),
                adv_buf=np.concatenate(batch_advs, axis=0),
            )
        else:
            losses = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "total_loss": 0.0}

        losses["update"] = float(upd)
        losses["mean_ep_reward"] = float(np.mean(ep_rew_list)) if ep_rew_list else 0.0
        losses["mean_ep_is_bps"] = float(np.mean(ep_is_list)) if ep_is_list else float("nan")
        agent.training_history.append(losses)

    agent.net.eval()
    return agent


def evaluate_execution_suite(
    episodes: Sequence[dict[str, Any]],
    vwap_profile: dict[str, Any] | np.ndarray | None,
    rl_agent: PPOExecutionAgent,
    latencies_ms: Sequence[float] = (1.0, 5.0, 20.0, 50.0),
    queue_models: Sequence[str] = ("risk_averse", "proportional", "prob_power"),
    allow_test: bool = False,
    cfg: dict[str, Any] | None = None,
    seed: int = 42,
    n_boot: int = 1000,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Evaluate TWAP, VWAP, Almgren-Chriss, and RL PPO across matched episodes & sweeps.

    Runs:
    1. Matched paired evaluation of all 4 algorithms at the default ``(latency_ms, queue_model)``.
    2. Latency sensitivity sweep across ``latencies_ms`` (holding ``queue_model`` at default).
    3. Queue-model sensitivity sweep across ``queue_models`` (holding ``latency_ms`` at default).

    Args:
        episodes: Non-empty sequence of episode dicts.
        vwap_profile: Train-fitted intraday volume profile from ``fit_vwap_profile``.
        rl_agent: Trained ``PPOExecutionAgent``.
        latencies_ms: Sequence of one-way latency values (ms) for sensitivity analysis.
        queue_models: Sequence of queue cancellation model names for sensitivity analysis.
        allow_test: Must be ``True`` to evaluate episodes with ``split == "test"`` or
            locked ``test_dates`` (reserved exclusively for ``scripts/final_eval.py``).
        cfg: Optional config dict (merged with ``configs/exec.yaml``).
        seed: Deterministic seed for matching environments and bootstrap CIs.
        n_boot: Bootstrap resamples for paired 95% confidence intervals.

    Returns:
        Tuple ``(is_df, summary_stats_dict)`` where ``is_df`` strictly conforms to
        ``EXECUTION_IS_SCHEMA`` and ``summary_stats_dict`` carries ``"simulated": True``.

    Raises:
        PermissionError: If ``allow_test=False`` and any episode is in ``split == "test"``
            or locked ``test_dates``.
    """
    if not episodes:
        raise ValueError("episodes cannot be empty.")
    if not latencies_ms:
        raise ValueError("latencies_ms cannot be empty.")
    if not queue_models:
        raise ValueError("queue_models cannot be empty.")

    if not allow_test:
        _assert_no_test_episodes(episodes, cfg, context="evaluate_execution_suite")

    engine_cfg, exec_cfg, _ = _resolve_exec_cfg(cfg)
    default_tick_size = float(engine_cfg.get("tick_size", 0.1))
    queue_alpha = float(engine_cfg.get("queue_power_alpha", 2.0))
    jitter_ms = float(engine_cfg.get("latency_jitter_ms", 0.0))
    default_horizon_sec = float(exec_cfg.get("horizon_seconds", 300.0))
    default_interval_sec = float(exec_cfg.get("decision_interval_seconds", 15.0))

    ac_cfg = dict(exec_cfg.get("almgren_chriss", {}))
    ac_eta = float(ac_cfg.get("eta_temp_impact", 0.0005))
    ac_gamma = float(ac_cfg.get("gamma_perm_impact", 0.0001))
    ac_lambda = float(ac_cfg.get("risk_aversion_lambda", 1e-6))

    lat_list = [float(x) for x in latencies_ms]
    qm_list = [str(x) for x in queue_models]

    cfg_def_lat = float(engine_cfg.get("order_latency_ms", 5.0))
    cfg_def_qm = str(engine_cfg.get("default_queue_model", "prob_power"))
    base_lat = cfg_def_lat if cfg_def_lat in lat_list else lat_list[0]
    base_qm = cfg_def_qm if cfg_def_qm in qm_list else qm_list[0]

    # Unique ordered (latency_ms, queue_model) pairs covering default + both sweeps
    sweep_configs: list[tuple[float, str]] = []
    seen_cfg: set[tuple[float, str]] = set()
    for pair in (
        [(base_lat, base_qm)]
        + [(lat, base_qm) for lat in lat_list]
        + [(base_lat, qm) for qm in qm_list]
    ):
        if pair not in seen_cfg:
            seen_cfg.add(pair)
            sweep_configs.append(pair)

    twap_exec = TWAPExecutor()
    vwap_exec = VWAPExecutor(vwap_profile=vwap_profile)
    ac_exec = AlmgrenChrissExecutor(eta=ac_eta, gamma=ac_gamma, risk_aversion=ac_lambda)
    baseline_executors = [twap_exec, vwap_exec, ac_exec]

    rows: list[dict[str, Any]] = []

    for lat_ms, qm in sweep_configs:
        lat_ns = int(round(lat_ms * 1_000_000.0))
        jitter_ns = int(round(jitter_ms * 1_000_000.0))

        for ep_idx, ep in enumerate(episodes):
            ep_id = str(ep.get("episode_id", f"ep_{ep_idx:04d}"))
            date_str = str(ep.get("date", ""))
            split_str = str(ep.get("split", "train"))
            side = int(ep["side"])
            part_rate = float(ep.get("participation_rate", 0.10))
            target_qty = float(ep["target_qty"])
            start_ts_ns, horizon_ns, decision_interval_ns, tick_size = _extract_episode_timing(
                ep, default_horizon_sec, default_interval_sec, default_tick_size
            )
            ep_seed = int(seed) + ep_idx

            # 1. Baseline executors (TWAP, VWAP, Almgren-Chriss)
            for executor in baseline_executors:
                lob_env = InteractiveLOBEnv(
                    tick_size=tick_size,
                    queue_model_id=qm,
                    queue_power_alpha=queue_alpha,
                    order_latency_ns=lat_ns,
                    feed_latency_ns=lat_ns,
                    latency_jitter_ns=jitter_ns,
                    seed=ep_seed,
                )
                res = executor.execute_episode(
                    env=lob_env,
                    events=ep["events"],
                    start_ts_ns=start_ts_ns,
                    horizon_ns=horizon_ns,
                    decision_interval_ns=decision_interval_ns,
                    side=side,
                    target_qty=target_qty,
                    tick_size=tick_size,
                )
                rows.append(
                    {
                        "episode_id": ep_id,
                        "date": date_str,
                        "split": split_str,
                        "algo": str(executor.algo_name),
                        "side": side,
                        "participation_rate": part_rate,
                        "target_qty": target_qty,
                        "filled_qty": float(res["filled_qty"]),
                        "fill_ratio": float(res["fill_ratio"]),
                        "arrival_price": float(res["arrival_price"]),
                        "exec_vwap": float(res["exec_vwap"]),
                        "is_bps": float(res["is_bps"]),
                        "latency_ms": float(lat_ms),
                        "queue_model": str(qm),
                    }
                )

            # 2. RL PPO executor
            rl_env = OptimalExecutionEnv(
                horizon_seconds=float(horizon_ns) * 1e-9,
                decision_interval_seconds=float(decision_interval_ns) * 1e-9,
                side=side,
                target_qty=target_qty,
                latency_ms=lat_ms,
                queue_model=qm,
                tick_size=tick_size,
                queue_power_alpha=queue_alpha,
                latency_jitter_ms=jitter_ms,
                seed=ep_seed,
            )
            rl_res = rl_agent.execute_episode(
                env=rl_env,
                events=ep["events"],
                start_ts_ns=start_ts_ns,
                horizon_ns=horizon_ns,
                decision_interval_ns=decision_interval_ns,
                side=side,
                target_qty=target_qty,
                deterministic=True,
                seed=ep_seed,
            )
            rows.append(
                {
                    "episode_id": ep_id,
                    "date": date_str,
                    "split": split_str,
                    "algo": "rl_ppo",
                    "side": side,
                    "participation_rate": part_rate,
                    "target_qty": target_qty,
                    "filled_qty": float(rl_res["filled_qty"]),
                    "fill_ratio": float(rl_res["fill_ratio"]),
                    "arrival_price": float(rl_res["arrival_price"]),
                    "exec_vwap": float(rl_res["exec_vwap"]),
                    "is_bps": float(rl_res["is_bps"]),
                    "latency_ms": float(lat_ms),
                    "queue_model": str(qm),
                }
            )

    is_df = cast_polars_schema(pl.DataFrame(rows), EXECUTION_IS_SCHEMA, select_only=True)
    validate_polars_schema(is_df, EXECUTION_IS_SCHEMA)

    # Summarize default configuration
    base_df = is_df.filter(
        (pl.col("latency_ms") == float(base_lat)) & (pl.col("queue_model") == str(base_qm))
    )
    algos = ("twap", "vwap", "almgren_chriss", "rl_ppo")

    def _summarize_slice(slice_df: pl.DataFrame) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for algo in algos:
            sub = slice_df.filter(pl.col("algo") == algo)
            is_vals = sub["is_bps"].to_numpy().astype(np.float64)
            finite_is = is_vals[np.isfinite(is_vals)]
            fr_vals = sub["fill_ratio"].to_numpy().astype(np.float64)
            out[algo] = {
                "mean_is_bps": float(np.mean(finite_is)) if len(finite_is) > 0 else float("nan"),
                "std_is_bps": (
                    float(np.std(finite_is, ddof=1)) if len(finite_is) > 1 else 0.0
                ),
                "mean_fill_ratio": float(np.mean(fr_vals)) if len(fr_vals) > 0 else float("nan"),
                "n_episodes": int(sub.height),
            }
        return out

    by_algo = _summarize_slice(base_df)
    paired_vs_twap = {
        algo: compute_paired_is_stats(base_df, algo, "twap", n_boot=n_boot, seed=seed)
        for algo in ("vwap", "almgren_chriss", "rl_ppo")
    }
    paired_vs_vwap = {
        algo: compute_paired_is_stats(base_df, algo, "vwap", n_boot=n_boot, seed=seed)
        for algo in ("almgren_chriss", "rl_ppo")
    }

    latency_sensitivity: dict[str, Any] = {}
    for lat in lat_list:
        sub = is_df.filter(
            (pl.col("latency_ms") == float(lat)) & (pl.col("queue_model") == str(base_qm))
        )
        latency_sensitivity[str(lat)] = {
            "by_algo": _summarize_slice(sub),
            "rl_vs_twap": compute_paired_is_stats(sub, "rl_ppo", "twap", n_boot=n_boot, seed=seed),
        }

    queue_model_sensitivity: dict[str, Any] = {}
    for qm in qm_list:
        sub = is_df.filter(
            (pl.col("latency_ms") == float(base_lat)) & (pl.col("queue_model") == str(qm))
        )
        queue_model_sensitivity[str(qm)] = {
            "by_algo": _summarize_slice(sub),
            "rl_vs_twap": compute_paired_is_stats(sub, "rl_ppo", "twap", n_boot=n_boot, seed=seed),
        }

    summary: dict[str, Any] = {
        "simulated": True,
        "disclosure": _SIM_DISCLOSURE,
        "default_latency_ms": float(base_lat),
        "default_queue_model": str(base_qm),
        "n_episodes": int(len(episodes)),
        "by_algo": by_algo,
        "paired_vs_twap": paired_vs_twap,
        "paired_vs_vwap": paired_vs_vwap,
        "latency_sensitivity": latency_sensitivity,
        "queue_model_sensitivity": queue_model_sensitivity,
    }
    return is_df, summary
