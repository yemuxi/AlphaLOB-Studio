"""Grammar-constrained Reverse Polish Notation (RPN) RL environment for alpha mining.

Guarantees 100% syntactic validity, bounded expression length (`max_expr_len`),
bounded AST depth (`max_depth`), zero dead-end states, and strictly causal
tensor evaluation using `OP_REGISTRY` from `alphalob.factors.ops`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from alphalob.factors.ops import OP_REGISTRY

__all__ = [
    "END_TOKEN",
    "RPNExpressionEnv",
    "evaluate_rpn_tokens",
]

END_TOKEN: str = "<END>"

_INFIX_OPS: dict[str, str] = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
}


def _min_reduced_depth(depth_stack: Sequence[int]) -> int:
    """Exact minimum achievable AST depth when reducing an RPN stack via binary ops."""
    k = len(depth_stack)
    if k == 0:
        return 0
    if k == 1:
        return int(depth_stack[0])
    cur = int(depth_stack[-1])
    for d in reversed(depth_stack[:-1]):
        cur = 1 + max(int(d), cur)
    return cur


def _can_reach_terminal(
    depth_stack: Sequence[int],
    rem_tokens: int,
    max_depth: int,
    has_binary_op: bool,
) -> bool:
    """Return True iff `depth_stack` can reduce to stack depth 1 within `rem_tokens` and `max_depth`."""
    if rem_tokens < 0:
        return False
    k = len(depth_stack)
    if k == 0:
        return rem_tokens >= 1 and max_depth >= 1
    if k == 1:
        return int(depth_stack[0]) <= max_depth
    if not has_binary_op:
        return False
    if rem_tokens < (k - 1):
        return False
    return _min_reduced_depth(depth_stack) <= max_depth


class RPNExpressionEnv:
    """Grammar-constrained RPN expression construction environment.

    Vocabulary layout:
        `[END_TOKEN] + list(feature_names) + list(op_names)`

    Action masking guarantees that EVERY action trajectory sampled from
    `get_valid_action_mask()` reaches `END_TOKEN` within `max_expr_len`
    expression tokens, never exceeds `max_depth`, and always evaluates to a
    valid 2D panel tensor with `stack_depth == 1`.
    """

    def __init__(
        self,
        feature_names: Sequence[str],
        op_names: Sequence[str] | None = None,
        max_expr_len: int = 15,
        max_depth: int = 5,
    ) -> None:
        if not feature_names:
            raise ValueError("feature_names must be non-empty.")
        if max_expr_len < 1:
            raise ValueError(f"max_expr_len must be >= 1, got {max_expr_len}.")
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}.")

        feat_list = list(feature_names)
        if len(set(feat_list)) != len(feat_list):
            raise ValueError("feature_names contains duplicates.")
        if END_TOKEN in feat_list:
            raise ValueError(f"feature_names cannot contain reserved token {END_TOKEN!r}.")

        if op_names is None:
            ops_list = list(OP_REGISTRY.keys())
        else:
            ops_list = list(op_names)
            if len(set(ops_list)) != len(ops_list):
                raise ValueError("op_names contains duplicates.")
            unknown = [op for op in ops_list if op not in OP_REGISTRY]
            if unknown:
                raise ValueError(f"Unknown operator(s) not in OP_REGISTRY: {unknown}.")

        overlap = set(feat_list).intersection(ops_list)
        if overlap:
            raise ValueError(f"feature_names and op_names overlap: {sorted(overlap)}.")

        self.feature_names: tuple[str, ...] = tuple(feat_list)
        self.op_names: tuple[str, ...] = tuple(ops_list)
        self.max_expr_len: int = int(max_expr_len)
        self.max_depth: int = int(max_depth)

        self.vocab: tuple[str, ...] = (END_TOKEN, *self.feature_names, *self.op_names)
        self.vocab_size: int = len(self.vocab)
        self.end_id: int = 0
        self.token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.id_to_token: tuple[str, ...] = self.vocab

        self._feature_set: set[str] = set(self.feature_names)
        self._op_arities: dict[str, int] = {op: OP_REGISTRY[op].arity for op in self.op_names}
        self._has_binary_op: bool = any(a == 2 for a in self._op_arities.values())

        # Episode state (list of expression token IDs emitted prior to END_TOKEN)
        self._token_ids: list[int] = []
        self._done: bool = False

    def reset(self) -> list[int]:
        """Reset episode to empty token prefix."""
        self._token_ids = []
        self._done = False
        return []

    @property
    def done(self) -> bool:
        """Whether the current episode has emitted END_TOKEN."""
        return self._done

    @property
    def token_ids(self) -> list[int]:
        """Copy of the current episode's emitted token IDs."""
        return list(self._token_ids)

    def encode_tokens(self, tokens: Sequence[str]) -> list[int]:
        """Convert token strings to vocabulary IDs."""
        out: list[int] = []
        for tok in tokens:
            if tok not in self.token_to_id:
                raise ValueError(f"Unknown token {tok!r}.")
            out.append(self.token_to_id[tok])
        return out

    def decode_tokens(self, token_ids: Sequence[int]) -> tuple[str, ...]:
        """Convert vocabulary IDs to expression token strings (excluding END_TOKEN)."""
        out: list[str] = []
        for idx in token_ids:
            i = int(idx)
            if i < 0 or i >= self.vocab_size:
                raise ValueError(f"Token id {i} out of range [0, {self.vocab_size}).")
            tok = self.id_to_token[i]
            if tok == END_TOKEN:
                break
            out.append(tok)
        return tuple(out)

    def _normalize_prefix(self, tokens: Sequence[str | int] | torch.Tensor | None) -> list[str]:
        if tokens is None:
            return [self.id_to_token[i] for i in self._token_ids]
        if isinstance(tokens, torch.Tensor):
            if tokens.ndim != 1:
                raise ValueError(f"Expected 1D token tensor, got shape {tuple(tokens.shape)}.")
            seq: Sequence[Any] = tokens.detach().cpu().tolist()
        else:
            seq = tokens
        out: list[str] = []
        for item in seq:
            if isinstance(item, (int, np.integer)):
                idx = int(item)
                if idx < 0 or idx >= self.vocab_size:
                    raise ValueError(f"Token id {idx} out of range [0, {self.vocab_size}).")
                out.append(self.id_to_token[idx])
            elif isinstance(item, str):
                if item not in self.token_to_id:
                    raise ValueError(f"Unknown token {item!r}.")
                out.append(item)
            else:
                raise TypeError(f"Unsupported token type: {type(item)!r}.")
        return out

    def _trace_depth_stack(self, tok_strs: Sequence[str]) -> list[int]:
        """Replay RPN token prefix and return per-stack-item AST depths."""
        depth_stack: list[int] = []
        for tok in tok_strs:
            if tok == END_TOKEN:
                raise ValueError("Prefix passed to mask/trace must not contain END_TOKEN.")
            if tok in self._feature_set:
                depth_stack.append(1)
            elif tok in self._op_arities:
                arity = self._op_arities[tok]
                if len(depth_stack) < arity:
                    raise ValueError(
                        f"Illegal RPN prefix: operator {tok!r} (arity={arity}) "
                        f"with stack depth {len(depth_stack)}."
                    )
                popped = depth_stack[-arity:]
                del depth_stack[-arity:]
                new_depth = 1 + max(popped)
                if new_depth > self.max_depth:
                    raise ValueError(
                        f"Illegal RPN prefix: operator {tok!r} exceeded max_depth={self.max_depth}."
                    )
                depth_stack.append(new_depth)
            else:
                raise ValueError(f"Unknown token {tok!r}.")
        return depth_stack

    def get_valid_action_mask(self, tokens: Sequence[str | int] | None = None) -> np.ndarray:
        """Return boolean array `(vocab_size,)` of strictly legal next actions.

        Parameters
        ----------
        tokens : Sequence[str | int] | None, default None
            Current expression token prefix (strings or vocab IDs). If `None`,
            uses the environment's current episode prefix.
        """
        tok_strs = self._normalize_prefix(tokens)
        mask = np.zeros(self.vocab_size, dtype=bool)

        if END_TOKEN in tok_strs:
            return mask

        n_cur = len(tok_strs)
        if n_cur > self.max_expr_len:
            return mask

        depth_stack = self._trace_depth_stack(tok_strs)
        stack_depth = len(depth_stack)
        rem_before = self.max_expr_len - n_cur

        # 1. END_TOKEN: valid iff expression is non-empty and reduces to exactly 1 stack item
        if n_cur >= 1 and stack_depth == 1:
            mask[self.end_id] = True

        # No further expression tokens allowed once max_expr_len is reached
        if rem_before <= 0:
            return mask

        rem_after = rem_before - 1

        # 2. Feature leaves: push depth 1 onto stack
        cand_feat_stack = [*depth_stack, 1]
        if _can_reach_terminal(cand_feat_stack, rem_after, self.max_depth, self._has_binary_op):
            feat_start = 1
            feat_end = 1 + len(self.feature_names)
            mask[feat_start:feat_end] = True

        # 3. Operators: check arity, resulting AST depth, and terminal reachability
        op_offset = 1 + len(self.feature_names)
        # Cache legality per arity since all operators of equal arity share identical depth transition
        arity_ok_cache: dict[int, bool] = {}
        for idx, op_name in enumerate(self.op_names):
            arity = self._op_arities[op_name]
            ok = arity_ok_cache.get(arity)
            if ok is None:
                if stack_depth < arity:
                    ok = False
                else:
                    new_depth = 1 + max(depth_stack[-arity:])
                    if new_depth > self.max_depth:
                        ok = False
                    else:
                        cand_stack = [*depth_stack[:-arity], new_depth]
                        ok = _can_reach_terminal(
                            cand_stack, rem_after, self.max_depth, self._has_binary_op
                        )
                arity_ok_cache[arity] = ok
            if ok:
                mask[op_offset + idx] = True

        return mask

    def step(self, action: int | str) -> tuple[list[int], bool, dict[str, Any]]:
        """Apply one legal action and return `(token_ids_copy, done, info)`."""
        if self._done:
            raise RuntimeError("Cannot call step() after episode has terminated; call reset().")

        if isinstance(action, str):
            if action not in self.token_to_id:
                raise ValueError(f"Unknown action token {action!r}.")
            action_id = self.token_to_id[action]
        else:
            action_id = int(action)
            if action_id < 0 or action_id >= self.vocab_size:
                raise ValueError(f"Action id {action_id} out of range [0, {self.vocab_size}).")

        mask = self.get_valid_action_mask(self._token_ids)
        if not bool(mask[action_id]):
            raise ValueError(
                f"Illegal action {self.id_to_token[action_id]!r} (id={action_id}) "
                f"for prefix {[self.id_to_token[i] for i in self._token_ids]}."
            )

        if action_id == self.end_id:
            self._done = True
            expr_rpn = self.decode_tokens(self._token_ids)
            return list(self._token_ids), True, {"expr_rpn": expr_rpn, "expr_len": len(expr_rpn)}

        self._token_ids.append(action_id)
        return list(self._token_ids), False, {"expr_len": len(self._token_ids)}

    def is_valid_expression(self, tokens: Sequence[str | int]) -> bool:
        """Return True iff `tokens` is a complete, syntactically valid RPN expression."""
        try:
            tok_strs = self._normalize_prefix(tokens)
            if tok_strs and tok_strs[-1] == END_TOKEN:
                tok_strs = tok_strs[:-1]
            if not tok_strs or len(tok_strs) > self.max_expr_len:
                return False
            depth_stack = self._trace_depth_stack(tok_strs)
            return len(depth_stack) == 1 and depth_stack[0] <= self.max_depth
        except (ValueError, TypeError):
            return False

    def sample_random_expression(self, rng: np.random.Generator | None = None) -> tuple[str, ...]:
        """Sample a uniformly random valid RPN expression using the legality mask."""
        gen = np.random.default_rng() if rng is None else rng
        self.reset()
        while not self._done:
            mask = self.get_valid_action_mask()
            valid_ids = np.flatnonzero(mask)
            if valid_ids.size == 0:
                raise RuntimeError("No valid actions available — grammar mask invariant violated.")
            action_id = int(gen.choice(valid_ids))
            _, _, info = self.step(action_id)
        return tuple(info["expr_rpn"])


def evaluate_rpn_tokens(
    tokens: Sequence[str],
    feature_tensors: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, str]:
    """Evaluate an RPN token sequence on `(T, N)` feature tensors strictly causally.

    Parameters
    ----------
    tokens : Sequence[str]
        RPN token sequence (trailing `END_TOKEN` is ignored if present).
    feature_tensors : dict[str, torch.Tensor]
        Mapping `feature_name -> (T, N)` panel tensor.

    Returns
    -------
    tuple[torch.Tensor, str]
        `(result_tensor, expr_str)` where `result_tensor` has shape `(T, N)` and
        `expr_str` is a human-readable infix/functional expression string.
    """
    tok_list = list(tokens)
    if tok_list and tok_list[-1] == END_TOKEN:
        tok_list = tok_list[:-1]
    if not tok_list:
        raise ValueError("Cannot evaluate empty RPN token sequence.")

    val_stack: list[torch.Tensor] = []
    str_stack: list[str] = []

    for tok in tok_list:
        if tok == END_TOKEN:
            raise ValueError("Unexpected interior END_TOKEN in RPN expression.")
        if tok in feature_tensors:
            val_stack.append(feature_tensors[tok])
            str_stack.append(tok)
        elif tok in OP_REGISTRY:
            spec = OP_REGISTRY[tok]
            if len(val_stack) < spec.arity:
                raise ValueError(
                    f"RPN stack underflow for operator {tok!r} (arity={spec.arity}, "
                    f"stack={len(val_stack)})."
                )
            if spec.arity == 1:
                a = val_stack.pop()
                sa = str_stack.pop()
                res = spec.fn(a)
                expr = f"{tok}({sa})"
            elif spec.arity == 2:
                b = val_stack.pop()
                a = val_stack.pop()
                sb = str_stack.pop()
                sa = str_stack.pop()
                res = spec.fn(a, b)
                if tok in _INFIX_OPS:
                    expr = f"({sa} {_INFIX_OPS[tok]} {sb})"
                else:
                    expr = f"{tok}({sa}, {sb})"
            else:
                args = [val_stack.pop() for _ in range(spec.arity)][::-1]
                sargs = [str_stack.pop() for _ in range(spec.arity)][::-1]
                res = spec.fn(*args)
                expr = f"{tok}({', '.join(sargs)})"
            val_stack.append(res)
            str_stack.append(expr)
        else:
            raise ValueError(f"Unknown RPN token {tok!r}: not in feature_tensors or OP_REGISTRY.")

    if len(val_stack) != 1:
        raise ValueError(
            f"Malformed RPN expression {tok_list!r}: final stack size is {len(val_stack)}, expected 1."
        )

    return val_stack[0], str_stack[0]
