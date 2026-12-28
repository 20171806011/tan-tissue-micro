"""Truncated pushforward + NCA-style replay pool trainer for TAN-Cell.

Supports strictly macroscopic supervision (radial shell densities, total
viable/necrotic mass, effective radius, and inhibited/necrotic fractions)
without ever accessing ground-truth microscopic states or equations.
Compatible with both Step 1 (synthetic GT inverse problem) and Step 3
(Browning et al. sparse observed-day wet-lab trajectories).
"""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .observables import compute_macro_observables


def detach_soft_state(state: Any) -> Any:
    """Return a detached, cloned copy of a SoftState dataclass."""
    if dataclasses.is_dataclass(state):
        updates = {}
        for f in dataclasses.fields(state):
            val = getattr(state, f.name)
            if torch.is_tensor(val):
                updates[f.name] = val.detach().clone()
            elif isinstance(val, np.ndarray):
                updates[f.name] = val.copy()
            else:
                updates[f.name] = val
        return dataclasses.replace(state, **updates)
    return copy.deepcopy(state)


def _to_tensor(val: Any, dtype: torch.dtype = torch.float32, device: Optional[torch.device] = None) -> torch.Tensor:
    if torch.is_tensor(val):
        return val.to(dtype=dtype, device=device)
    return torch.as_tensor(val, dtype=dtype, device=device)


@dataclass
class RegimeSpec:
    """Specification for a single training regime/condition trajectory."""

    cond_id: int
    name: str
    T_total: int
    dt: float
    c_ext: Union[Sequence[float], Callable[[int], float]]
    p_ext: Union[Sequence[float], Callable[[int], float]]
    seed_fn: Callable[[], Any]
    targets: Dict[str, torch.Tensor]
    observed_mask: Optional[torch.Tensor] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def get_c_ext(self, step_idx: int) -> float:
        if callable(self.c_ext):
            return float(self.c_ext(step_idx))
        idx = min(max(step_idx, 0), len(self.c_ext) - 1)
        return float(self.c_ext[idx])

    def get_p_ext(self, step_idx: int) -> float:
        if callable(self.p_ext):
            return float(self.p_ext(step_idx))
        idx = min(max(step_idx, 0), len(self.p_ext) - 1)
        return float(self.p_ext[idx])


@dataclass
class PoolSlot:
    """Single slot in the NCA-style replay pool."""

    state: Any
    cond_id: int
    step_idx: int
    age: int = 0
    last_loss: float = 0.0


DefaultTargetExtractor = Callable[[Dict[str, torch.Tensor], Any, Dict[str, Any]], Dict[str, torch.Tensor]]


class ReplayPoolTrainer:
    """NCA-style replay pool trainer with truncated BPTT pushforward.

    Key design contracts (SPEC.md):
    - ``T_push = 6`` truncated pushforward horizon per optimizer step.
    - ``pool_size = 18`` tuples ``(state, cond_id, step_idx)`` distributed
      across regimes.
    - Each optimizer step samples 1 slot per regime, rolls forward ``T_push``
      steps, computes macroscopic-only loss against observed timestamps
      ``step_idx + 1 .. step_idx + T_push``, and writes back the detached
      final ``SoftState`` with ``step_idx <- step_idx + T_push``.
    - Resets slot to fresh ``t = 0`` seed when ``step_idx >= T_total``.
    - Refreshes 1 worst/oldest slot to a fresh ``t = 0`` seed every 6 steps.
    """

    DEFAULT_WEIGHTS: Dict[str, float] = {
        "rho_prol": 1.0,
        "rho_quiesc": 1.0,
        "rho_necr": 1.0,
        "M_alive": 1.2,
        "M_necr": 1.0,
        "R_eff": 1.5,
        "phi": 1.0,
        "eta": 1.0,
    }

    def __init__(
        self,
        sim: Any,
        model: nn.Module,
        regimes: Sequence[Union[RegimeSpec, Dict[str, Any]]],
        *,
        T_push: int = 6,
        pool_size: int = 18,
        refresh_interval: int = 6,
        loss_weights: Optional[Dict[str, float]] = None,
        vmax_smooth_weight: float = 1e-2,
        target_extractor: Optional[DefaultTargetExtractor] = None,
        custom_loss_fn: Optional[Callable[..., torch.Tensor]] = None,
        n_bins: int = 12,
        seed: int = 20261225,
        device: Optional[torch.device] = None,
    ) -> None:
        self.sim = sim
        self.model = model
        self.T_push = int(T_push)
        self.pool_size = int(pool_size)
        self.refresh_interval = int(refresh_interval)
        self.vmax_smooth_weight = float(vmax_smooth_weight)
        self.target_extractor = target_extractor
        self.custom_loss_fn = custom_loss_fn
        self.n_bins = int(n_bins)
        self.rng = np.random.default_rng(seed)
        self.device = device or next(model.parameters()).device

        self.loss_weights = dict(self.DEFAULT_WEIGHTS)
        if loss_weights:
            self.loss_weights.update(loss_weights)

        self.regimes: List[RegimeSpec] = [self._normalize_regime(r, idx) for idx, r in enumerate(regimes)]
        if not self.regimes:
            raise ValueError("ReplayPoolTrainer requires at least one regime.")

        self._regime_by_id: Dict[int, RegimeSpec] = {r.cond_id: r for r in self.regimes}
        self._scales: Dict[int, Dict[str, float]] = self._compute_target_scales()
        self.pool: List[PoolSlot] = []
        self._init_pool()

    def _normalize_regime(self, r: Union[RegimeSpec, Dict[str, Any]], idx: int) -> RegimeSpec:
        if isinstance(r, RegimeSpec):
            targets = {k: _to_tensor(v, dtype=torch.float32, device=self.device) for k, v in r.targets.items()}
            mask = r.observed_mask
            if mask is None:
                mask = torch.ones(r.T_total + 1, dtype=torch.bool, device=self.device)
                mask[0] = False
            else:
                mask = _to_tensor(mask, dtype=torch.bool, device=self.device)
            return dataclasses.replace(r, targets=targets, observed_mask=mask)

        cond_id = int(r.get("cond_id", idx))
        T_total = int(r["T_total"])
        dt = float(r.get("dt", getattr(self.sim.cfg, "dt", 0.25)))
        if "seed_fn" in r and r["seed_fn"] is not None:
            seed_fn = r["seed_fn"]
        elif "initial_state" in r and r["initial_state"] is not None:
            init_state = detach_soft_state(r["initial_state"])
            seed_fn = lambda s=init_state: detach_soft_state(s)  # noqa: E731
        else:
            raise ValueError(f"Regime {cond_id} must provide 'seed_fn' or 'initial_state'.")

        targets = {k: _to_tensor(v, dtype=torch.float32, device=self.device) for k, v in r["targets"].items()}
        mask = r.get("observed_mask", None)
        if mask is None:
            mask_t = torch.ones(T_total + 1, dtype=torch.bool, device=self.device)
            mask_t[0] = False
        else:
            mask_t = _to_tensor(mask, dtype=torch.bool, device=self.device)

        return RegimeSpec(
            cond_id=cond_id,
            name=str(r.get("name", f"regime_{cond_id}")),
            T_total=T_total,
            dt=dt,
            c_ext=r["c_ext"],
            p_ext=r["p_ext"],
            seed_fn=seed_fn,
            targets=targets,
            observed_mask=mask_t,
            meta=dict(r.get("meta", {})),
        )

    def _compute_target_scales(self) -> Dict[int, Dict[str, float]]:
        scales: Dict[int, Dict[str, float]] = {}
        min_scales = {
            "rho_prol": 20.0,
            "rho_quiesc": 15.0,
            "rho_necr": 3.0,
            "M_alive": 25.0,
            "M_necr": 2.0,
            "R_eff": 0.12,
            "phi": 0.15,
            "eta": 0.08,
        }
        for reg in self.regimes:
            reg_scales: Dict[str, float] = {}
            for k, t in reg.targets.items():
                valid = t[reg.observed_mask] if reg.observed_mask is not None and reg.observed_mask.any() else t
                mag = float(valid.abs().mean().item()) if valid.numel() > 0 else 1.0
                std = float(valid.std().item()) if valid.numel() > 1 else 0.0
                floor = min_scales.get(k, 1e-2)
                reg_scales[k] = max(mag, std, floor)
            scales[reg.cond_id] = reg_scales
        return scales

    def _init_pool(self) -> None:
        self.pool = []
        n_reg = len(self.regimes)
        for slot_idx in range(self.pool_size):
            reg = self.regimes[slot_idx % n_reg]
            self.pool.append(
                PoolSlot(
                    state=detach_soft_state(reg.seed_fn()),
                    cond_id=reg.cond_id,
                    step_idx=0,
                    age=0,
                    last_loss=0.0,
                )
            )

    def _refresh_slot(self, slot_idx: int) -> None:
        old = self.pool[slot_idx]
        reg = self._regime_by_id[old.cond_id]
        self.pool[slot_idx] = PoolSlot(
            state=detach_soft_state(reg.seed_fn()),
            cond_id=reg.cond_id,
            step_idx=0,
            age=0,
            last_loss=0.0,
        )

    def _sample_one_per_regime(self) -> List[int]:
        chosen: List[int] = []
        for reg in self.regimes:
            candidates = [i for i, s in enumerate(self.pool) if s.cond_id == reg.cond_id]
            pick = int(self.rng.choice(candidates))
            chosen.append(pick)
        return chosen

    def _compute_window_loss(
        self,
        reg: RegimeSpec,
        pred_steps: List[Tuple[int, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Compute strictly macroscopic loss + V_max smoothness regularizer."""
        scales = self._scales[reg.cond_id]
        total = torch.zeros((), dtype=torch.float32, device=self.device)
        n_obs = 0

        prev_vmax: Optional[torch.Tensor] = None
        prev_active: Optional[torch.Tensor] = None
        reg_term = torch.zeros((), dtype=torch.float32, device=self.device)
        n_reg_steps = 0

        for t_target, obs_dict, vmax, active_mask in pred_steps:
            # Temporal smoothness regularizer on V_max (purely phenotypic, no GT access)
            if prev_vmax is not None and active_mask.any():
                both = active_mask & prev_active
                if both.any():
                    diff = (vmax[both] - prev_vmax[both]) / 0.0040
                    reg_term = reg_term + (diff * diff).mean()
                    n_reg_steps += 1
            prev_vmax = vmax
            prev_active = active_mask

            if reg.observed_mask is not None and not bool(reg.observed_mask[t_target].item()):
                continue

            if self.custom_loss_fn is not None:
                step_loss = self.custom_loss_fn(obs_dict, reg.targets, t_target, reg.cond_id, vmax)
                total = total + step_loss
                n_obs += 1
                continue

            step_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            for key, target_seq in reg.targets.items():
                if key not in obs_dict:
                    continue
                weight = self.loss_weights.get(key, 1.0)
                if weight <= 0.0:
                    continue
                pred_val = obs_dict[key]
                tgt_val = target_seq[t_target]
                s = scales.get(key, 1.0)
                pred_n = pred_val / s
                tgt_n = tgt_val / s
                huber = F.smooth_l1_loss(pred_n, tgt_n, beta=1.0)
                mse = F.mse_loss(pred_n, tgt_n)
                step_loss = step_loss + weight * (0.25 * huber + 0.75 * mse)
            total = total + step_loss
            n_obs += 1

        if n_obs > 0:
            total = total / float(n_obs)
        if n_reg_steps > 0 and self.vmax_smooth_weight > 0.0:
            total = total + self.vmax_smooth_weight * (reg_term / float(n_reg_steps))
        return total

    def pushforward_slot(self, slot_idx: int) -> Tuple[torch.Tensor, int]:
        """Roll a single pool slot forward T_push steps and write back detached state."""
        slot = self.pool[slot_idx]
        reg = self._regime_by_id[slot.cond_id]

        if slot.step_idx >= reg.T_total:
            self._refresh_slot(slot_idx)
            slot = self.pool[slot_idx]

        state = slot.state
        cur_step = slot.step_idx
        horizon = min(self.T_push, reg.T_total - cur_step)
        L = float(getattr(self.sim.cfg, "L", 1.0))
        r_eq = float(getattr(self.sim.cfg, "r_eq", 0.035))

        pred_steps: List[Tuple[int, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]] = []
        for k in range(horizon):
            t_idx = cur_step + k
            c_ext = reg.get_c_ext(t_idx)
            p_ext = reg.get_p_ext(t_idx)
            next_state, stats = self.sim.step(state, self.model, c_ext=c_ext, p_ext=p_ext, dt=reg.dt)

            obs = compute_macro_observables(
                next_state.x,
                next_state.w,
                next_state.d,
                stats["r_prol"],
                stats["r_death"],
                L=L,
                n_bins=self.n_bins,
                r_eq=r_eq,
            )
            if self.target_extractor is not None:
                obs = self.target_extractor(obs, next_state, stats)

            active_mask = (next_state.w + next_state.d) > 1e-3
            pred_steps.append((t_idx + 1, obs, stats["V_max"], active_mask))
            state = next_state

        loss = self._compute_window_loss(reg, pred_steps)
        next_step_idx = cur_step + horizon

        if next_step_idx >= reg.T_total:
            self._refresh_slot(slot_idx)
            self.pool[slot_idx].last_loss = float(loss.detach().item())
        else:
            self.pool[slot_idx] = PoolSlot(
                state=detach_soft_state(state),
                cond_id=slot.cond_id,
                step_idx=next_step_idx,
                age=slot.age + 1,
                last_loss=float(loss.detach().item()),
            )
        return loss, horizon

    def train(
        self,
        n_iters: int = 140,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        eval_fn: Optional[Callable[[nn.Module, int], float]] = None,
        log_every: int = 20,
        readout_lr_mult: float = 1.0,
    ) -> Dict[str, Any]:
        """Run AdamW + cosine schedule training over the NCA replay pool."""
        self.model.train()
        if readout_lr_mult != 1.0 and hasattr(self.model, "readout_mlp"):
            ro_params = list(self.model.readout_mlp.parameters())
            ro_ids = {id(p) for p in ro_params}
            other_params = [p for p in self.model.parameters() if id(p) not in ro_ids]
            param_groups = [
                {"params": other_params, "lr": lr},
                {"params": ro_params, "lr": lr * float(readout_lr_mult)},
            ]
            optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
        else:
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, n_iters), eta_min=lr * 0.35
        )

        loss_history: List[float] = []
        best_loss = float("inf")
        ema_loss: Optional[float] = None
        best_state_dict = copy.deepcopy(self.model.state_dict())

        for it in range(1, n_iters + 1):
            optimizer.zero_grad(set_to_none=True)

            # Increment age of all slots each optimizer iteration
            for s in self.pool:
                s.age += 1

            sampled_indices = self._sample_one_per_regime()
            losses: List[torch.Tensor] = []
            for idx in sampled_indices:
                slot_loss, _ = self.pushforward_slot(idx)
                losses.append(slot_loss)

            batch_loss = torch.stack(losses).mean()
            if batch_loss.requires_grad and torch.isfinite(batch_loss):
                batch_loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip)
                optimizer.step()
            scheduler.step()

            loss_val = float(batch_loss.detach().item())
            loss_history.append(loss_val)

            # Periodically refresh the oldest/worst slot every refresh_interval steps
            if self.refresh_interval > 0 and (it % self.refresh_interval == 0):
                worst_idx = max(
                    range(len(self.pool)),
                    key=lambda i: (self.pool[i].age, self.pool[i].last_loss),
                )
                self._refresh_slot(worst_idx)

            if math.isfinite(loss_val):
                ema_loss = loss_val if ema_loss is None else (0.85 * ema_loss + 0.15 * loss_val)
                if eval_fn is None and it >= max(1, n_iters // 3) and ema_loss < best_loss:
                    best_loss = ema_loss
                    best_state_dict = copy.deepcopy(self.model.state_dict())

            if eval_fn is not None and (it == n_iters or (log_every > 0 and it % log_every == 0)):
                eval_score = float(eval_fn(self.model, it))
                if math.isfinite(eval_score) and eval_score < best_loss:
                    best_loss = eval_score
                    best_state_dict = copy.deepcopy(self.model.state_dict())

        if not math.isfinite(best_loss):
            best_state_dict = copy.deepcopy(self.model.state_dict())
            best_loss = loss_history[-1] if loss_history else float("inf")

        return {
            "loss_history": loss_history,
            "best_loss": float(best_loss),
            "best_state_dict": best_state_dict,
            "final_state_dict": copy.deepcopy(self.model.state_dict()),
        }
