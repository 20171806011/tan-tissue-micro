"""Simulation configuration constants for TAN-Cell multicellular tissue models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SimConfig:
    """Exact physical, numerical, and architectural constants from SPEC.md §§2.1–2.6."""

    # §2.1 Spatial Domain, Units & Physical Scale
    L: float = 1.0
    G: int = 64
    dt: float = 0.25
    l0_um: float = 550.0

    # §2.3 Reaction-Diffusion PDE & Patankar-IMEX RB-GS Solver
    M_pde: int = 4
    K_rb: int = 12
    D_c: float = 0.025
    K_m: float = 0.15
    c_ext_norm: float = 1.0
    D_p: float = 0.025
    K_mp: float = 0.25
    lambda_p: float = 0.05
    V_pmax: float = 0.0008
    gamma_0: float = 20.0
    rho_seal: float = 120.0

    # §2.4 Overdamped Mechanics & Chemotaxis
    M_mech: int = 1
    r_eq: float = 0.035
    r_cut: float = 0.055
    k_rep: float = 0.80
    k_adh: float = 0.04
    mu_mech: float = 0.25
    eps_g: float = 0.05

    # §2.5 TAN-Cell Dimensions & Hard Physics Caps
    W: int = 5
    d_u: int = 4
    d_z: int = 4
    V_max_cap: float = 0.0040
    r_prol_cap: float = 0.60
    r_death_cap: float = 0.80
    chi_cap: float = 0.15

    # §2.6 Mitosis, Debris & Observables
    w_div: float = 0.85
    eta_deb: float = 0.85
    lambda_clr: float = 0.02
    beta_obs: float = 20.0

    def __post_init__(self) -> None:
        if int(self.M_mech) < 1:
            raise ValueError(f"M_mech must be >= 1, got {self.M_mech}")
        if int(self.M_pde) < 1:
            raise ValueError(f"M_pde must be >= 1, got {self.M_pde}")

    @property
    def dx(self) -> float:
        """Grid spacing on uniform node-centered [-L, L]^2 grid."""
        return 2.0 * self.L / (self.G - 1)

    @property
    def dt_sub(self) -> float:
        """PDE sub-step duration."""
        return self.dt / self.M_pde

    @property
    def dt_mech(self) -> float:
        """Mechanical sub-step duration."""
        return self.dt / self.M_mech

    @property
    def V_p_max(self) -> float:
        """Alias for V_pmax."""
        return self.V_pmax

    @property
    def eps_grad(self) -> float:
        """Alias for eps_g."""
        return self.eps_g
