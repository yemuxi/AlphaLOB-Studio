"""PPO-based AlphaGen RL factor miner with strict test-period lock and GAE."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from alphalob.mining.policy import RPNPolicyNet
from alphalob.mining.pool import AlphaFactorPool
from alphalob.mining.rl_env import RPNExpressionEnv, evaluate_rpn_tokens
from alphalob.mining.stats import deflated_sharpe_ratio

__all__ = [
    "PPOFactorMiner",
    "mine_factors",
    "load_test_start_date",
]

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATA_CFG = _PROJECT_ROOT / "configs" / "data.yaml"
_DEFAULT_FACTORS_CFG = _PROJECT_ROOT / "configs" / "factors.yaml"


def _parse_date(val: Any) -> date:
    """Parse common date representations (`date`, `datetime`, `np.datetime64`, `str`) to `datetime.date`."""
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, np.datetime64):
        return date.fromisoformat(str(val)[:10])
    if isinstance(val, str):
        return date.fromisoformat(val.strip()[:10])
    if hasattr(val, "date") and callable(val.date):
        d = val.date()
        if isinstance(d, date):
            return d
    raise TypeError(f"Cannot parse date value {val!r} of type {type(val)!r}.")


def load_test_start_date(data_cfg_path: Path | str | None = None) -> date:
    """Load the A-share test-period start date from `configs/data.yaml`."""
    path = _DEFAULT_DATA_CFG if data_cfg_path is None else Path(data_cfg_path)
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        test_start_str = raw.get("splits", {}).get("test_start", "2024-01-01")
        return _parse_date(test_start_str)
    return date(2024, 1, 1)


def _assert_no_test_dates(
    dates: Sequence[Any] | None,
    label: str = "train_dates",
    test_start: date | None = None,
) -> None:
    """Raise `PermissionError` if any date in `dates` is on or after `test_start`."""
    if dates is None:
        return
    cutoff = load_test_start_date() if test_start is None else test_start
    iter_dates: Sequence[Any] = [dates] if isinstance(dates, (str, bytes)) else dates
    for raw_d in iter_dates:
        d = _parse_date(raw_d)
        if d >= cutoff:
            raise PermissionError(
                f"Test-period lock violation in mine_factors: `{label}` contains "
                f"date {d.isoformat()} >= test_start ({cutoff.isoformat()})."
            )


def _load_default_mining_cfg() -> dict[str, Any]:
    """Load default RL mining parameters from `configs/factors.yaml`."""
    defaults: dict[str, Any] = {
        "max_expr_len": 15,
        "max_depth": 5,
        "pool_capacity": 12,
        "max_corr_threshold": 0.70,
        "ridge_alpha": 1.0,
        "length_penalty": 0.002,
        "embed_dim": 64,
        "hidden_dim": 128,
        "lr": 5e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_eps": 0.2,
        "entropy_coef": 0.02,
        "value_coef": 0.5,
        "epochs_per_update": 4,
        "batch_episodes": 32,
        "total_updates": 40,
        "max_grad_norm": 0.5,
        "min_valid": 5,
        "dsr_benchmark_sr": 0.0,
    }
    if _DEFAULT_FACTORS_CFG.exists():
        with _DEFAULT_FACTORS_CFG.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        rl_cfg = raw.get("rl_mining", {})
        if isinstance(rl_cfg, Mapping):
            for k in (
                "max_expr_len",
                "max_depth",
                "pool_capacity",
                "max_corr_threshold",
                "ridge_alpha",
                "length_penalty",
            ):
                if k in rl_cfg:
                    defaults[k] = rl_cfg[k]
            ppo_cfg = rl_cfg.get("ppo", {})
            if isinstance(ppo_cfg, Mapping):
                for k in (
                    "embed_dim",
                    "hidden_dim",
                    "lr",
                    "gamma",
                    "gae_lambda",
                    "clip_eps",
                    "entropy_coef",
                    "value_coef",
                    "epochs_per_update",
                    "batch_episodes",
                    "max_grad_norm",
                ):
                    if k in ppo_cfg:
                        defaults[k] = ppo_cfg[k]
                if "total_updates_mvp" in ppo_cfg:
                    defaults["total_updates"] = ppo_cfg["total_updates_mvp"]
            mt_cfg = rl_cfg.get("multiple_testing", {})
            if isinstance(mt_cfg, Mapping) and "dsr_benchmark_sr" in mt_cfg:
                defaults["dsr_benchmark_sr"] = mt_cfg["dsr_benchmark_sr"]
    return defaults


def _resolve_mining_cfg(cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge user-supplied `cfg` (flat or nested YAML structure) onto defaults."""
    merged = _load_default_mining_cfg()
    if cfg is None:
        return merged

    explicit_total_updates = False
    if "rl_mining" in cfg and isinstance(cfg["rl_mining"], Mapping):
        sub = cfg["rl_mining"]
        for k, v in sub.items():
            if k not in ("ppo", "multiple_testing"):
                merged[k] = v
        if isinstance(sub.get("ppo"), Mapping):
            for k, v in sub["ppo"].items():
                merged[k] = v
                if k == "total_updates":
                    explicit_total_updates = True
            if not explicit_total_updates and "total_updates_mvp" in sub["ppo"]:
                merged["total_updates"] = sub["ppo"]["total_updates_mvp"]
        if isinstance(sub.get("multiple_testing"), Mapping):
            for k, v in sub["multiple_testing"].items():
                merged[k] = v

    if "ppo" in cfg and isinstance(cfg["ppo"], Mapping):
        for k, v in cfg["ppo"].items():
            merged[k] = v
            if k == "total_updates":
                explicit_total_updates = True
        if not explicit_total_updates and "total_updates_mvp" in cfg["ppo"]:
            merged["total_updates"] = cfg["ppo"]["total_updates_mvp"]

    if "multiple_testing" in cfg and isinstance(cfg["multiple_testing"], Mapping):
        for k, v in cfg["multiple_testing"].items():
            merged[k] = v

    for k, v in cfg.items():
        if k not in ("rl_mining", "ppo", "multiple_testing"):
            merged[k] = v
            if k == "total_updates":
                explicit_total_updates = True
    if not explicit_total_updates and "total_updates_mvp" in cfg:
        merged["total_updates"] = cfg["total_updates_mvp"]

    return merged


class PPOFactorMiner:
    """Proximal Policy Optimization trainer for grammar-constrained RPN alpha mining."""

    def __init__(
        self,
        env: RPNExpressionEnv,
        pool: AlphaFactorPool,
        policy: RPNPolicyNet,
        lr: float = 5e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.02,
        value_coef: float = 0.5,
        length_penalty: float = 0.002,
        epochs_per_update: int = 4,
        max_grad_norm: float = 0.5,
        device: str | torch.device = "cpu",
        seed: int = 42,
    ) -> None:
        self.env = env
        self.pool = pool
        self.device = torch.device(device)
        self.policy = policy.to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=float(lr))

        self.gamma: float = float(gamma)
        self.gae_lambda: float = float(gae_lambda)
        self.clip_eps: float = float(clip_eps)
        self.entropy_coef: float = float(entropy_coef)
        self.value_coef: float = float(value_coef)
        self.length_penalty: float = float(length_penalty)
        self.epochs_per_update: int = int(epochs_per_update)
        self.max_grad_norm: float = float(max_grad_norm)
        self.seed: int = int(seed)

    def rollout_episode(
        self,
        train_features: dict[str, torch.Tensor],
        train_label: torch.Tensor,
    ) -> dict[str, Any]:
        """Sample one grammar-valid RPN expression, evaluate in pool, and compute GAE."""
        prefixes: list[list[int]] = []
        masks: list[np.ndarray] = []
        actions: list[int] = []
        log_probs: list[float] = []
        values: list[float] = []

        self.policy.eval()
        self.env.reset()

        with torch.no_grad():
            while not self.env.done:
                cur_prefix = self.env.token_ids
                mask = self.env.get_valid_action_mask(cur_prefix)
                dist, val = self.policy(cur_prefix, mask)
                act_t = dist.sample()
                action_id = int(act_t.item())
                lp = float(dist.log_prob(act_t).item())
                v = float(val.item())

                prefixes.append(cur_prefix)
                masks.append(mask)
                actions.append(action_id)
                log_probs.append(lp)
                values.append(v)

                _, _, info = self.env.step(action_id)

        expr_rpn: tuple[str, ...] = tuple(info["expr_rpn"])
        raw_tensor, expr_str = evaluate_rpn_tokens(expr_rpn, train_features)
        pool_res = self.pool.try_add(expr_rpn, expr_str, raw_tensor, train_label)

        terminal_reward = float(pool_res["delta_ic"]) - self.length_penalty * float(len(expr_rpn))

        n_steps = len(actions)
        rewards = np.zeros(n_steps, dtype=np.float64)
        rewards[-1] = terminal_reward

        advantages = np.zeros(n_steps, dtype=np.float64)
        returns = np.zeros(n_steps, dtype=np.float64)
        next_val = 0.0
        next_adv = 0.0
        for t in range(n_steps - 1, -1, -1):
            delta = rewards[t] + self.gamma * next_val - values[t]
            next_adv = delta + self.gamma * self.gae_lambda * next_adv
            advantages[t] = next_adv
            returns[t] = advantages[t] + values[t]
            next_val = values[t]

        return {
            "prefixes": prefixes,
            "masks": masks,
            "actions": actions,
            "log_probs": log_probs,
            "advantages": advantages,
            "returns": returns,
            "terminal_reward": terminal_reward,
            "expr_rpn": expr_rpn,
            "expr_str": expr_str,
            "pool_res": pool_res,
        }

    def update(self, episodes: Sequence[dict[str, Any]]) -> dict[str, float]:
        """Perform `epochs_per_update` PPO gradient updates on a batch of episodes."""
        all_prefixes: list[list[int]] = []
        all_masks: list[np.ndarray] = []
        all_actions: list[int] = []
        all_old_lps: list[float] = []
        all_advs: list[float] = []
        all_rets: list[float] = []

        for ep in episodes:
            all_prefixes.extend(ep["prefixes"])
            all_masks.extend(ep["masks"])
            all_actions.extend(ep["actions"])
            all_old_lps.extend(ep["log_probs"])
            all_advs.extend(ep["advantages"].tolist())
            all_rets.extend(ep["returns"].tolist())

        n_trans = len(all_actions)
        if n_trans == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        lengths = np.array([len(p) for p in all_prefixes], dtype=np.int64)
        max_len = int(lengths.max())
        padded = np.zeros((n_trans, max_len), dtype=np.int64)
        for i, pref in enumerate(all_prefixes):
            if pref:
                padded[i, : len(pref)] = pref

        tok_t = torch.as_tensor(padded, dtype=torch.long, device=self.device)
        len_t = torch.as_tensor(lengths, dtype=torch.long, device=self.device)
        mask_t = torch.as_tensor(np.asarray(all_masks, dtype=bool), dtype=torch.bool, device=self.device)
        act_t = torch.as_tensor(all_actions, dtype=torch.long, device=self.device)
        old_lp_t = torch.as_tensor(all_old_lps, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(all_advs, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(all_rets, dtype=torch.float32, device=self.device)

        if n_trans > 1:
            adv_std = adv_t.std(unbiased=False)
            if float(adv_std.item()) > 1e-8:
                adv_t = (adv_t - adv_t.mean()) / (adv_std + 1e-8)

        self.policy.train()
        last_pi_loss = 0.0
        last_v_loss = 0.0
        last_ent = 0.0

        for _ in range(self.epochs_per_update):
            dist, values = self.policy(tok_t, mask_t, lengths=len_t)
            new_lp = dist.log_prob(act_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp(torch.clamp(new_lp - old_lp_t, -20.0, 20.0))
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * ((values - ret_t) ** 2).mean()
            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            last_pi_loss = float(policy_loss.item())
            last_v_loss = float(value_loss.item())
            last_ent = float(entropy.item())

        return {
            "policy_loss": last_pi_loss,
            "value_loss": last_v_loss,
            "entropy": last_ent,
        }

    def train(
        self,
        train_features: dict[str, torch.Tensor],
        train_label: torch.Tensor,
        total_updates: int = 40,
        batch_episodes: int = 32,
    ) -> list[dict[str, Any]]:
        """Run `total_updates` PPO training iterations and return per-update history."""
        if total_updates < 1 or batch_episodes < 1:
            raise ValueError(
                f"total_updates and batch_episodes must be >= 1, got {total_updates}, {batch_episodes}."
            )

        history: list[dict[str, Any]] = []
        for upd in range(total_updates):
            episodes = [
                self.rollout_episode(train_features, train_label)
                for _ in range(batch_episodes)
            ]
            losses = self.update(episodes)
            rewards = [ep["terminal_reward"] for ep in episodes]
            accepted = sum(1 for ep in episodes if ep["pool_res"]["accepted"])

            history.append(
                {
                    "update": upd + 1,
                    "mean_reward": float(np.mean(rewards)),
                    "max_reward": float(np.max(rewards)),
                    "pool_ic": float(self.pool.pool_train_ic),
                    "pool_size": len(self.pool),
                    "n_trials": int(self.pool.n_trials),
                    "accepted_in_batch": int(accepted),
                    "policy_loss": losses["policy_loss"],
                    "value_loss": losses["value_loss"],
                    "entropy": losses["entropy"],
                }
            )
        return history


def mine_factors(
    train_features: dict[str, torch.Tensor],
    train_label: torch.Tensor,
    val_features: dict[str, torch.Tensor] | None = None,
    val_label: torch.Tensor | None = None,
    train_dates: Sequence[Any] | None = None,
    cfg: Mapping[str, Any] | None = None,
    seed: int = 42,
    device: str | torch.device | None = None,
    op_names: Sequence[str] | None = None,
    val_dates: Sequence[Any] | None = None,
) -> tuple[AlphaFactorPool, dict[str, Any]]:
    """Run end-to-end AlphaGen PPO factor mining with strict test-period protection.

    Parameters
    ----------
    train_features : dict[str, torch.Tensor]
        Mapping `feature_name -> (T_train, N)` panel tensor.
    train_label : torch.Tensor
        `(T_train, N)` training forward-return label tensor.
    val_features : dict[str, torch.Tensor] | None, default None
        Optional validation feature tensors for out-of-sample scoring (never used
        to refit weights or update the RL policy).
    val_label : torch.Tensor | None, default None
        Optional validation label tensor.
    train_dates : Sequence[Any] | None, default None
        Dates corresponding to rows of `train_label`. If ANY date is
        `>= test_start` (`2024-01-01` from `configs/data.yaml`), immediately
        raises `PermissionError`.
    cfg : Mapping[str, Any] | None, default None
        Optional overrides merged over `configs/factors.yaml` (`rl_mining` section).
    seed : int, default 42
        Random seed for deterministic PPO mining.
    device : str | torch.device | None, default None
        Execution device (`"cpu"` or `"cuda"`). Defaults to `train_label.device`
        unless overridden in `cfg["device"]`.
    op_names : Sequence[str] | None, default None
        Optional subset of operator names from `OP_REGISTRY`.
    val_dates : Sequence[Any] | None, default None
        Optional validation dates; also checked against `test_start`.

    Returns
    -------
    tuple[AlphaFactorPool, dict[str, Any]]
        `(pool, training_history)` where `training_history` contains per-update
        logs, `n_trials`, `train_pool_ic`, `train_dsr`, and optional `val_eval`.
    """
    test_start = load_test_start_date()
    _assert_no_test_dates(train_dates, label="train_dates", test_start=test_start)
    _assert_no_test_dates(val_dates, label="val_dates", test_start=test_start)

    if not train_features:
        raise ValueError("train_features must be non-empty.")
    if train_label.ndim != 2:
        raise ValueError(f"train_label must be 2D `(T, N)`, got {tuple(train_label.shape)}.")
    for fname, ften in train_features.items():
        if ften.shape != train_label.shape:
            raise ValueError(
                f"Feature '{fname}' shape {tuple(ften.shape)} != train_label shape {tuple(train_label.shape)}."
            )

    resolved = _resolve_mining_cfg(cfg)

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))

    if device is not None:
        target_device = torch.device(device)
    elif "device" in resolved and resolved["device"] is not None:
        target_device = torch.device(resolved["device"])
    else:
        target_device = train_label.device

    train_feats_dev = {k: v.detach().to(target_device) for k, v in train_features.items()}
    train_lbl_dev = train_label.detach().to(target_device)

    env = RPNExpressionEnv(
        feature_names=list(train_feats_dev.keys()),
        op_names=op_names,
        max_expr_len=int(resolved["max_expr_len"]),
        max_depth=int(resolved["max_depth"]),
    )
    pool = AlphaFactorPool(
        capacity=int(resolved["pool_capacity"]),
        max_corr_threshold=float(resolved["max_corr_threshold"]),
        ridge_alpha=float(resolved["ridge_alpha"]),
        min_valid=int(resolved["min_valid"]),
    )
    policy = RPNPolicyNet(
        vocab_size=env.vocab_size,
        embed_dim=int(resolved["embed_dim"]),
        hidden_dim=int(resolved["hidden_dim"]),
    )
    miner = PPOFactorMiner(
        env=env,
        pool=pool,
        policy=policy,
        lr=float(resolved["lr"]),
        gamma=float(resolved["gamma"]),
        gae_lambda=float(resolved["gae_lambda"]),
        clip_eps=float(resolved["clip_eps"]),
        entropy_coef=float(resolved["entropy_coef"]),
        value_coef=float(resolved["value_coef"]),
        length_penalty=float(resolved["length_penalty"]),
        epochs_per_update=int(resolved["epochs_per_update"]),
        max_grad_norm=float(resolved["max_grad_norm"]),
        device=target_device,
        seed=int(seed),
    )

    updates_history = miner.train(
        train_features=train_feats_dev,
        train_label=train_lbl_dev,
        total_updates=int(resolved["total_updates"]),
        batch_episodes=int(resolved["batch_episodes"]),
    )

    pool.refresh_holm_pvalues()
    dsr_bench = float(resolved["dsr_benchmark_sr"])
    train_dsr = deflated_sharpe_ratio(
        pool.get_train_combined_daily_ic(),
        n_trials=max(1, pool.n_trials),
        sr_benchmark=dsr_bench,
    )

    val_eval: dict[str, Any] | None = None
    if val_features is not None and val_label is not None:
        val_feats_dev = {k: v.detach().to(target_device) for k, v in val_features.items()}
        val_lbl_dev = val_label.detach().to(target_device)
        val_eval = pool.evaluate_on_split(
            val_feats_dev,
            val_lbl_dev,
            split="val",
            allow_test=False,
            sr_benchmark=dsr_bench,
        )

    training_history: dict[str, Any] = {
        "updates": updates_history,
        "n_trials": int(pool.n_trials),
        "pool_size": len(pool),
        "train_pool_ic": float(pool.pool_train_ic),
        "train_dsr": train_dsr,
        "val_eval": val_eval,
        "device": str(target_device),
        "seed": int(seed),
    }
    return pool, training_history
