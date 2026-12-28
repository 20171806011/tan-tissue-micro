"""Non-Markovian biological ground-truth micro-model and tissue simulator.

Implements:
- GroundTruthMicroModel: A mechanistic biological cell oracle with internal
  HIF-1alpha hypoxia adaptation, drug/oxidative stress response, surprise-
  triggered acute adaptation, and intermediate band-pass hormetic
  conditioning around k* ~ 0.45. Shares zero architecture with M0-M3 and is
  never exposed during training.
- GroundTruthTissueSim: Wraps SoftTissueSimulator + compute_macro_observables
  to produce strictly macroscopic growth curves and radial profiles for Step 1
  and Step 2 evaluations.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from tan_tissue.config import SimConfig
from tan_tissue.mechanics import compute_soft_forces
from tan_tissue.observables import compute_macro_observables
from tan_tissue.pde import cic_gather, cic_gradient
from tan_tissue.soft_sim import SoftState, SoftTissueSimulator


ScheduleLike = Union[float, Sequence[float], Callable[[int], float]]


def _eval_schedule(sched: ScheduleLike, step_idx: int) -> float:
    if callable(sched):
        return float(sched(step_idx))
    if isinstance(sched, (int, float)):
        return float(sched)
    idx = min(max(step_idx, 0), len(sched) - 1)
    return float(sched[idx])


class GroundTruthMicroModel:
    """Mechanistic non-Markovian biological reference model (oracle).

    Uses an explicit intracellular state vector z = [hif, stress, hormesis, rec]:
    - hif: HIF-1alpha hypoxia adaptation responding to low c and hypoxic shock.
    - stress: Drug efflux / stress adaptation responding to p and drug onset.
    - hormesis: Intermediate band-pass pre-conditioning memory peaking around
      past metabolic favorability k* = 0.45 via exp(-25 * (k_past - 0.45)^2).
    - rec: Post-shock recovery remodeling driven by surprise + hormesis.
    """

    def __init__(self, cfg: Optional[SimConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else SimConfig()

    @torch.no_grad()
    def forward_step(
        self,
        u: Tensor,
        z: Tensor,
        H: Tensor,
        dt: float,
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        cfg = self.cfg
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)

        c = u[:, 0]
        p = u[:, 1]
        rho = u[:, 2]
        grad_c = u[:, 3]

        # Surprise signals relative to sliding history window
        c_mean = H_next[:, :, 0].mean(dim=1)
        p_mean = H_next[:, :, 1].mean(dim=1)
        s_hyp = torch.relu(c_mean - c - 0.04)
        s_reox = torch.relu(c - c_mean - 0.04)
        s_drug = torch.relu(p - p_mean - 0.04)

        # Intermediate band-pass pre-conditioning over trailing history slots
        # Strictly oxygen-shift-gated around c_past ~ 0.42 (low drug).
        past = H_next[:, :-1, :]  # [N, W-1, 4]
        k_past = past[:, :, 0]
        bp_raw = (
            torch.exp(-24.0 * (k_past - 0.42).pow(2)) * torch.exp(-10.0 * past[:, :, 1])
        ).mean(dim=1) * torch.exp(-10.0 * p)
        c_shift = torch.relu(torch.abs(past[:, :, 0] - c.unsqueeze(1)) - 0.06).mean(dim=1) + torch.relu(
            torch.abs(c - c_mean) - 0.04
        )
        bp_cond = bp_raw * torch.clamp(4.5 * c_shift, max=2.0)

        hif = z[:, 0]
        stress = z[:, 1]
        hormesis = z[:, 2]
        rec_mem = z[:, 3]

        # Biological ODE updates (bounded, dissipative, distinct from M3)
        hif_drive = torch.sigmoid(4.5 * (0.48 - c)) + 1.2 * s_hyp
        hif_next = torch.clamp(hif + dt * (hif_drive - 0.50 * hif), 0.0, 2.0)

        horm_next = torch.clamp(hormesis + dt * (5.0 * bp_cond - 0.06 * hormesis), 0.0, 1.5)
        uncond_factor = torch.clamp(1.0 - 0.85 * horm_next, min=0.10)
        stress_drive = (3.4 * p + 4.2 * s_drug) * uncond_factor
        stress_next = torch.clamp(stress + dt * (stress_drive - 0.08 * stress), 0.0, 2.5)

        rec_next = torch.clamp(
            rec_mem + dt * ((2.0 * s_reox + 0.8 * s_hyp) * (0.3 + horm_next) - 0.25 * rec_mem),
            0.0,
            1.5,
        )
        z_next = torch.stack([hif_next, stress_next, horm_next, rec_next], dim=-1)

        # Phenotypic outputs constrained strictly within physical bounds
        # 1. Nutrient consumption V_max in [0, V_max_cap]
        base_uptake = 0.00365 * torch.sigmoid(5.0 * (c - 0.02))
        metabolic_mod = 1.0 - 0.14 * torch.tanh(hif_next) + 0.22 * horm_next - 0.12 * torch.tanh(stress_next)
        V_max = torch.clamp(base_uptake * metabolic_mod, 0.0, cfg.V_max_cap)

        # 2. Proliferation r_prol in [0, r_prol_cap]
        # Post-hypoxia intermediate conditioning (hormesis) triggers strong rebound;
        # post-drug stress causes persistent growth arrest unless pre-conditioned.
        oxy_drive = torch.sigmoid(7.0 * (c - 0.56))
        crowd_inhib = torch.sigmoid(3.5 * (1.70 - rho))
        stress_arrest = 1.0 / (1.0 + 4.5 * stress_next * uncond_factor)
        drug_suppress = 1.0 / (1.0 + 2.2 * p * uncond_factor)
        prol_raw = (
            0.54 * oxy_drive * crowd_inhib * drug_suppress * stress_arrest
            + 0.44 * horm_next * oxy_drive
            + 0.12 * rec_next * oxy_drive
        )
        r_prol = torch.clamp(prol_raw, 0.0, cfg.r_prol_cap)

        # 3. Death r_death in [0, r_death_cap]
        # Smooth anoxic necrosis in core (c < 0.48), hormetic cytoprotection when pre-conditioned,
        # acute shock death + delayed stress apoptosis when unconditioned.
        anoxic_death = 0.78 * torch.sigmoid(14.0 * (0.48 - c)) * torch.clamp(1.0 - 0.30 * horm_next, min=0.50)
        hyp_shock_death = 0.36 * s_hyp * uncond_factor
        drug_death = 0.56 * (p / (p + 0.25)) * (0.35 + 0.65 * oxy_drive) * uncond_factor
        delayed_stress_death = 0.28 * stress_next * uncond_factor
        drug_shock_death = 0.40 * s_drug * uncond_factor
        death_raw = 0.015 + anoxic_death + hyp_shock_death + drug_death + delayed_stress_death + drug_shock_death
        r_death = torch.clamp(death_raw, 0.0, cfg.r_death_cap)

        # 4. Chemotaxis chi in [-chi_cap, +chi_cap] (modest so spheroid stays confluent)
        chi_raw = (0.022 * torch.sigmoid(5.0 * (c - 0.22)) + 0.015 * torch.tanh(grad_c * 2.0)) * (
            1.0 - 0.35 * horm_next
        )
        chi = torch.clamp(chi_raw, -0.04, 0.04)

        return z_next, H_next, {
            "V_max": V_max,
            "r_prol": r_prol,
            "r_death": r_death,
            "chi": chi,
        }


def default_step1_schedules(T_total: int = 24) -> Dict[str, Dict[str, Any]]:
    """Return canonical Step 1 training and held-out OOD schedule definitions."""
    normoxia_c = [1.0] * T_total
    normoxia_p = [0.0] * T_total

    hypoxia_c = [0.35 if 6 <= t <= 10 else 1.0 for t in range(T_total)]
    hypoxia_p = [0.0] * T_total

    drug_c = [1.0] * T_total
    drug_p = [0.55 if 8 <= t <= 11 else 0.0 for t in range(T_total)]

    heldout_c = [0.42 if 4 <= t <= 8 else (0.50 if 15 <= t <= 18 else 1.0) for t in range(T_total)]
    heldout_p = [0.45 if 10 <= t <= 13 else 0.0 for t in range(T_total)]

    return {
        "normoxia": {"cond_id": 0, "c_ext": normoxia_c, "p_ext": normoxia_p},
        "hypoxia_pulse": {"cond_id": 1, "c_ext": hypoxia_c, "p_ext": hypoxia_p},
        "drug_pulse": {"cond_id": 2, "c_ext": drug_c, "p_ext": drug_p},
        "heldout_multipulse": {"cond_id": 3, "c_ext": heldout_c, "p_ext": heldout_p},
    }


class GroundTruthTissueSim:
    """Macroscopic tissue trajectory generator backed by GroundTruthMicroModel.

    Exposes strictly macroscopic observables and zeroed initial latent states
    so trained models (M0-M3) never access the microscopic ground-truth oracle.
    """

    def __init__(self, cfg: Optional[SimConfig] = None, seed: int = 20261225) -> None:
        self.cfg = cfg if cfg is not None else SimConfig()
        self.sim = SoftTissueSimulator(self.cfg)
        self.gt_model = GroundTruthMicroModel(self.cfg)
        self.default_seed = int(seed)

    def init_disk(
        self,
        n_active: int = 180,
        n_slots: int = 1000,
        radius: float = 0.26,
        c_ext: float = 1.0,
        p_ext: float = 0.0,
        seed: Optional[int] = None,
        w_init: float = 0.65,
        device: Optional[Union[torch.device, str]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> SoftState:
        """Create a clean initial SoftState with zeroed latent z."""
        return self.sim.init_state(
            n_active=n_active,
            n_slots=n_slots,
            radius=radius,
            c_ext=c_ext,
            p_ext=p_ext,
            seed=0 if seed is None else int(seed),
            w_init=w_init,
            device=device,
            dtype=dtype,
        )

    init_spheroid = init_disk

    @torch.no_grad()
    def _initial_rates(self, state: SoftState, dt: float) -> Dict[str, Tensor]:
        cfg = self.cfg
        m = torch.clamp(state.w + state.d, min=0.0, max=1.0)
        active_f = (m >= 1e-3).to(state.x.dtype)
        _, rho_loc = compute_soft_forces(state.x, m, cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh)
        c_cell = cic_gather(state.c_grid, state.x, cfg.L)
        p_cell = cic_gather(state.p_grid, state.x, cfg.L)
        grad_c = cic_gradient(state.c_grid, state.x, cfg.L)
        grad_c_norm = torch.sqrt((grad_c * grad_c).sum(dim=-1) + 1e-16)
        u = torch.stack([c_cell, p_cell, rho_loc, grad_c_norm], dim=-1)
        _, _, rates = self.gt_model.forward_step(u, state.z, state.H, dt)
        return {k: v * active_f for k, v in rates.items()}

    @torch.no_grad()
    def step(
        self,
        state: SoftState,
        c_ext: float = 1.0,
        p_ext: float = 0.0,
        dt: Optional[float] = None,
    ) -> Tuple[SoftState, Dict[str, Any]]:
        """Advance ground-truth simulation by one macro-step."""
        return self.sim.step(state, self.gt_model, c_ext=c_ext, p_ext=p_ext, dt=dt)

    @torch.no_grad()
    def rollout(
        self,
        T_steps: int = 24,
        c_ext_schedule: ScheduleLike = 1.0,
        p_ext_schedule: ScheduleLike = 0.0,
        init_state: Optional[SoftState] = None,
        n_active: int = 180,
        n_slots: int = 1000,
        radius: float = 0.26,
        dt: Optional[float] = None,
        seed: Optional[int] = None,
        n_bins: int = 12,
        return_states: bool = False,
    ) -> Dict[str, Any]:
        """Roll out ground-truth tissue dynamics and collect macroscopic targets."""
        cfg = self.cfg
        dt_val = cfg.dt if dt is None else float(dt)
        c0 = _eval_schedule(c_ext_schedule, 0)
        p0 = _eval_schedule(p_ext_schedule, 0)

        if init_state is None:
            state = self.init_disk(
                n_active=n_active,
                n_slots=n_slots,
                radius=radius,
                c_ext=c0,
                p_ext=p0,
                seed=seed,
            )
        else:
            state = init_state.detach()

        # Public initial seed has zeroed GT latent state
        public_initial_state = SoftState(
            x=state.x.detach().clone(),
            z=torch.zeros_like(state.z),
            H=state.H.detach().clone(),
            w=state.w.detach().clone(),
            d=state.d.detach().clone(),
            c_grid=state.c_grid.detach().clone(),
            p_grid=state.p_grid.detach().clone(),
            t=float(state.t),
        )

        init_rates = self._initial_rates(state, dt_val)
        obs_list: List[Dict[str, Tensor]] = [
            compute_macro_observables(
                state.x,
                state.w,
                state.d,
                init_rates["r_prol"],
                init_rates["r_death"],
                L=cfg.L,
                n_bins=n_bins,
                r_eq=cfg.r_eq,
                beta_obs=cfg.beta_obs,
            )
        ]
        macro_states: List[SoftState] = []
        if return_states:
            macro_states.append(public_initial_state)

        c_vals: List[float] = []
        p_vals: List[float] = []

        cur = state
        for t_idx in range(T_steps):
            c_ext = _eval_schedule(c_ext_schedule, t_idx)
            p_ext = _eval_schedule(p_ext_schedule, t_idx)
            c_vals.append(c_ext)
            p_vals.append(p_ext)

            cur, stats = self.step(cur, c_ext=c_ext, p_ext=p_ext, dt=dt_val)
            obs = compute_macro_observables(
                cur.x,
                cur.w,
                cur.d,
                stats["r_prol"],
                stats["r_death"],
                L=cfg.L,
                n_bins=n_bins,
                r_eq=cfg.r_eq,
                beta_obs=cfg.beta_obs,
            )
            obs_list.append(obs)
            if return_states:
                macro_states.append(
                    SoftState(
                        x=cur.x.detach().clone(),
                        z=torch.zeros_like(cur.z),
                        H=cur.H.detach().clone(),
                        w=cur.w.detach().clone(),
                        d=cur.d.detach().clone(),
                        c_grid=cur.c_grid.detach().clone(),
                        p_grid=cur.p_grid.detach().clone(),
                        t=float(cur.t),
                    )
                )

        keys = list(obs_list[0].keys())
        targets: Dict[str, Tensor] = {
            k: torch.stack([o[k].detach() for o in obs_list], dim=0) for k in keys
        }

        result: Dict[str, Any] = {
            "initial_state": public_initial_state,
            "targets": targets,
            "c_ext": c_vals,
            "p_ext": p_vals,
            "T_total": T_steps,
            "dt": dt_val,
        }
        if return_states:
            result["states"] = macro_states
        return result
