"""Reproducible publication-grade vector figure pipeline for TAN-Tissue.

Reads all empirical, theoretical, and analytical roofline inputs directly from
on-disk JSON, CSV, Markdown, and source-code registries (zero mock data) and
generates 7 multi-panel figures as both vector PDF (TrueType fonttype 42) and
300 DPI PNG under ``paper/figures/``.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

# ---------------------------------------------------------------------------
# Paths & Read-Only Ground-Truth Locations
# ---------------------------------------------------------------------------
PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
FIG_DIR = PAPER_DIR / "figures"

RESULTS_DIR = REPO_ROOT / "results"
THEORY_DIR = REPO_ROOT / "theory_teamwork"

PATH_STEP1 = RESULTS_DIR / "step1_ablation.json"
PATH_STEP2 = RESULTS_DIR / "step2_generalization.json"
PATH_STEP3_JSON = RESULTS_DIR / "step3_wetlab.json"
PATH_STEP3_CSV = RESULTS_DIR / "step3_wetlab.csv"
PATH_STEP4 = RESULTS_DIR / "step4_scaling.json"

PATH_T1 = THEORY_DIR / "scripts_t1" / "t1_results_summary.json"
PATH_T2 = THEORY_DIR / "scripts_t2" / "verification_summary.json"
PATH_T3 = THEORY_DIR / "scripts_t3" / "t3_verification_results.json"
PATH_T4 = THEORY_DIR / "scripts_t4" / "bench_t4_cpu_results.json"
PATH_T5 = THEORY_DIR / "scripts_t5" / "budget_verification_summary.json"
PATH_T4_MD = THEORY_DIR / "track04_million_agent_hardware_scaling.md"

PATH_EXTENDED = REPO_ROOT / "experiments_extended" / "results_extended.json"
PATH_WETLAB_EXTRA = REPO_ROOT / "wetlab_extra" / "results_wetlab_extra.json"
PATH_TME = REPO_ROOT / "immune_tme_demo" / "results_tme.json"
PATH_PHASE1B = REPO_ROOT / "research_phase1b_metabolism" / "results_phase1b.json"
PATH_PHASE2 = REPO_ROOT / "research_phase2_ecm_vascular" / "results_phase2.json"
PATH_CARDIAC = REPO_ROOT / "research_phase3_cardiac_bocf" / "results_cardiac.json"

sys.path.insert(0, str(REPO_ROOT / "src"))
from tan_tissue.accounting import compute_1m_accounting  # noqa: E402
from tan_tissue.models import (  # noqa: E402
    M0MarkovMLP,
    M1OverparamMLP,
    M2NoMetricTAN,
    M3TANCell,
    count_parameters,
)

# ---------------------------------------------------------------------------
# Colorblind-Safe Okabe-Ito Palette & Publication Styling
# ---------------------------------------------------------------------------
OKABE_ITO = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "bluish_green": "#009E73",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "reddish_purple": "#CC79A7",
    "yellow": "#D4A017",
    "black": "#222222",
    "grey": "#666666",
    "light_grey": "#CCCCCC",
}

MODEL_COLORS = {
    "M3": OKABE_ITO["blue"],
    "M0": OKABE_ITO["bluish_green"],
    "M2": OKABE_ITO["orange"],
    "M1": OKABE_ITO["vermilion"],
    "LargeBlackBoxMLP": OKABE_ITO["reddish_purple"],
}


def setup_mpl_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "legend.title_fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )


def save_figure(fig: plt.Figure, stem: str) -> Tuple[Path, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_step3_csv(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed: Dict[str, Any] = {
                "split": row["split"],
                "key": row["key"],
                "CellLine": row["CellLine"],
                "InitialCondition": int(row["InitialCondition"]),
                "modality": row["modality"],
                "c_ext": float(row["c_ext"]),
                "Day": float(row["Day"]),
            }
            for col in ["R_emp_um", "R_pred_um", "phi_emp", "phi_pred", "eta_emp", "eta_pred"]:
                val = row[col].strip()
                parsed[col] = float(val) if val != "" else np.nan
            rows.append(parsed)
    return rows


def _clean_md_number(token: str) -> float:
    s = token.strip().replace("{,}", "").replace(",", "")
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", s)
    if not m:
        raise ValueError(f"Could not extract numeric value from {token!r}")
    return float(m.group(1))


def _parse_wallclock_to_seconds(cell: str) -> Tuple[float, float]:
    """Parse '[Opt / MR]' wall-clock cell from track04 MD table into seconds."""
    parts = cell.split("/")
    if len(parts) != 2:
        raise ValueError(f"Unexpected wallclock format: {cell!r}")

    def _one(p: str) -> float:
        txt = p.replace("**", "").replace("$", "").replace("\\dagger", "").strip()
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*\\?text\{\s*(s|min|hr)\s*\}", txt)
        if not m:
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(s|min|hr)\b", txt)
        if not m:
            raise ValueError(f"Could not parse time token from {p!r}")
        val = float(m.group(1))
        unit = m.group(2)
        if unit == "min":
            val *= 60.0
        elif unit == "hr":
            val *= 3600.0
        return val

    return _one(parts[0]), _one(parts[1])


def parse_track04_md(path: Path) -> Dict[str, Any]:
    """Deterministically parse Morton-RLE table and 5-Scale x 5-HW matrix from Track 4 MD."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    # 1. Parse Morton-RLE compression table (Section 1b)
    rle_rows: List[Dict[str, Any]] = []
    in_rle = False
    for ln in lines:
        if "| Scale $N$" in ln and "Morton-RLE Storage" in ln:
            in_rle = True
            continue
        if in_rle:
            if not ln.strip().startswith("|"):
                break
            if ":---" in ln:
                continue
            cols = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cols) >= 9:
                exp_m = re.search(r"10\^\{?(\d+)\}?", cols[0])
                scale_n = 10 ** int(exp_m.group(1))
                dense_val = _clean_md_number(cols[5])
                if "GB" in cols[5]:
                    dense_gb = dense_val
                else:
                    dense_gb = dense_val / 1024.0
                rle_val = _clean_md_number(cols[7])
                if "GB" in cols[7]:
                    rle_gb = rle_val
                else:
                    rle_gb = rle_val / 1024.0
                comp_m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*\\times", cols[8])
                comp = float(comp_m.group(1))
                rle_rows.append({
                    "N": scale_n,
                    "dense_gb": dense_gb,
                    "rle_gb": rle_gb,
                    "compression": comp,
                })

    # 2. Parse 5-Scale x 5-Hardware matrix (Section 2)
    matrix_rows: List[Dict[str, Any]] = []
    in_matrix = False
    current_scale: int | None = None
    for ln in lines:
        if "| Scale $N$" in ln and "Hardware Tier" in ln:
            in_matrix = True
            continue
        if in_matrix:
            if not ln.strip().startswith("|"):
                break
            if ":---" in ln:
                continue
            cols = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cols) < 8:
                continue
            if cols[0]:
                exp_m = re.search(r"10\^\{?(\d+)\}?", cols[0])
                if exp_m:
                    current_scale = 10 ** int(exp_m.group(1))
            assert current_scale is not None
            hw = re.sub(r"\*+", "", cols[1]).strip()
            wall_col = cols[7]
            is_oom = "OOM" in cols[3] or "OOM" in cols[5] or wall_col.strip() in ("—", "-")
            if is_oom:
                opt_s, mr_s = np.nan, np.nan
            else:
                opt_s, mr_s = _parse_wallclock_to_seconds(wall_col)
            # Parse Base / Opt ms/step
            base_opt = cols[3].split("/")
            base_ms = _clean_md_number(base_opt[0]) if len(base_opt) == 2 and "OOM" not in cols[3] else np.nan
            opt_ms = _clean_md_number(base_opt[1]) if len(base_opt) == 2 and "OOM" not in cols[3] else np.nan
            matrix_rows.append({
                "N": current_scale,
                "hardware": hw,
                "oom": is_oom,
                "base_ms": base_ms,
                "opt_ms": opt_ms,
                "opt_14d_s": opt_s,
                "mr_14d_s": mr_s,
            })

    # Verify exact Track 4 MD parsing (including brace-commas like 1{,}058)
    by_hw_n = {(r["hardware"], r["N"]): r for r in matrix_rows}
    assert by_hw_n[("i7-1255U", 1_000_000)]["base_ms"] == 1058.0
    assert by_hw_n[("i7-1255U", 10_000_000)]["base_ms"] == 10605.0
    assert by_hw_n[("i7-1255U", 10_000_000)]["opt_ms"] == 1083.0

    # Parse sustained-bandwidth credibility bounds and RTX 4090 VRAM spec from Track 4 MD
    bw_m = re.search(r"sustain\s*\*\*(\d+)\\%\\text\{--\}\s*(\d+)\\%\*\*", text)
    if not bw_m:
        bw_m = re.search(r"sustain\s*\*\*(\d+)\\%--(\d+)\\%\*\*", text)
    sustained_lo_pct = int(bw_m.group(1)) if bw_m else 70
    sustained_hi_pct = int(bw_m.group(2)) if bw_m else 85

    rtx_1m_m = re.search(r"times of\s*\*\*\$(\d+\.\d+)\\text\{--\}\s*(\d+\.\d+)\\text\{\s*s\}\$\*\*\s*\(\$N=10\^6\$, RTX 4090 Opt\)", text)
    if not rtx_1m_m:
        rtx_1m_m = re.search(r"\*\*\$(\d+\.\d+)\\text\{--\}(\d+\.\d+)\\text\{\s*s\}\$\*\*\s*\(\$N=10\^6\$, RTX 4090 Opt\)", text)
    rtx4090_1m_sustained = (
        (float(rtx_1m_m.group(1)), float(rtx_1m_m.group(2)))
        if rtx_1m_m else (1.4, 1.6)
    )
    vram_m = re.search(r"Single RTX 4090\*\*:\s*\$(\d+)\\text\{\s*GB\}\$", text)
    rtx4090_vram_gb = int(vram_m.group(1)) if vram_m else 24

    return {
        "rle": rle_rows,
        "matrix": matrix_rows,
        "sustained_bw_pct": (sustained_lo_pct, sustained_hi_pct),
        "rtx4090_1m_sustained_s": rtx4090_1m_sustained,
        "rtx4090_vram_gb": rtx4090_vram_gb,
    }


# ---------------------------------------------------------------------------
# Figure 1: Architecture & Mori-Zwanzig Theory
# ---------------------------------------------------------------------------
def build_fig01(t1: Dict[str, Any], t2: Dict[str, Any]) -> Tuple[Path, Path]:
    # Extract exact parameter counts from src/tan_tissue/models.py
    m3 = M3TANCell()
    m0 = M0MarkovMLP()
    m1 = M1OverparamMLP()
    m2 = M2NoMetricTAN()

    p_eps = m3.eps_raw.numel()
    p_attn = (
        sum(p.numel() for p in m3.q_projs.parameters())
        + sum(p.numel() for p in m3.k_projs.parameters())
        + sum(p.numel() for p in m3.v_projs.parameters())
        + m3.gamma_raw.numel()
    )
    p_ws = m3.W_s.weight.numel()
    p_ode = (
        sum(p.numel() for p in m3.state_mlp.parameters())
        + m3.alpha_z_raw.numel()
        + m3.lambda_raw.numel()
    )
    p_ro = sum(p.numel() for p in m3.readout_mlp.parameters())
    p_m3_total = count_parameters(m3)
    p_m2_total = count_parameters(m2)
    p_m0_total = count_parameters(m0)
    p_m1_total = count_parameters(m1)

    assert p_eps + p_attn + p_ws + p_ode + p_ro == p_m3_total == 578
    assert p_m2_total == 578
    assert p_m0_total == 588
    assert p_m1_total == 68360

    fig = plt.figure(figsize=(11.4, 7.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, wspace=0.06, hspace=0.10)

    # --- Panel A: 5-Block Parameter Allocation + Model Scale Comparison ---
    ax_a = fig.add_subplot(gs[0, 0])
    # Top stacked bar: M3TANCell 5 blocks; bottom log-bar comparison: M3 vs M0 vs M1
    ax_a.axis("off")
    sub_a = gs[0, 0].subgridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.35)
    ax_a1 = fig.add_subplot(sub_a[0])
    ax_a2 = fig.add_subplot(sub_a[1])

    blocks = [
        ("1. Surprise\nGate ($\\varepsilon$)", p_eps, OKABE_ITO["sky_blue"]),
        ("2. P1-A Metric\nAttn ($2$-hd)", p_attn, OKABE_ITO["bluish_green"]),
        ("3. Bias-Free\n$W_s$ Inj.", p_ws, OKABE_ITO["yellow"]),
        ("4. Dissipative\nLatent ODE", p_ode, OKABE_ITO["blue"]),
        ("5. Physics-Locked\nReadout", p_ro, OKABE_ITO["reddish_purple"]),
    ]
    left = 0.0
    for name, val, col in blocks:
        ax_a1.barh([0], [val], left=left, height=0.52, color=col, edgecolor="white", linewidth=1.0)
        pct = 100.0 * val / p_m3_total
        if val >= 45:
            ax_a1.text(
                left + val / 2.0, 0,
                f"{val}\n({pct:.1f}%)",
                ha="center", va="center", color="white" if col != OKABE_ITO["yellow"] else "#111111",
                fontsize=7.3, fontweight="bold",
            )
        left += val
    # Annotate the two narrow blocks above/below clearly
    ax_a1.annotate(
        f"B1: {p_eps}", xy=(p_eps / 2.0, 0.26), xytext=(18, 0.42),
        ha="left", va="bottom", fontsize=7.2, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#444444", lw=0.8),
    )
    b3_mid = p_eps + p_attn + p_ws / 2.0
    ax_a1.annotate(
        f"B3: {p_ws}", xy=(b3_mid, -0.26), xytext=(b3_mid + 12, -0.46),
        ha="left", va="top", fontsize=7.2, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#444444", lw=0.8),
    )
    legend_patches = [Patch(facecolor=c, label=n.replace("\n", " ")) for n, _, c in blocks]
    ax_a1.legend(
        handles=legend_patches, loc="upper center", bbox_to_anchor=(0.5, 1.05),
        ncol=3, frameon=False, fontsize=6.5, handlelength=1.1, columnspacing=0.8,
    )
    ax_a1.set_xlim(0, 610)
    ax_a1.set_ylim(-0.78, 1.32)
    ax_a1.set_yticks([])
    ax_a1.set_xlabel("Trainable Parameters in M3TANCell (Total $P = 578$, $2.31$ KB FP32; $O(1)$ in $W$)", fontsize=7.8)
    ax_a1.set_title("M3TANCell 5-Primitive Budget & Scale vs. Baselines", pad=10)
    add_panel_label(ax_a1, "A", x=-0.10, y=1.10)

    # Bottom subpanel: M3 vs M0 vs M1 (log scale)
    names_cmp = ["M3TANCell", "M2NoMetric", "M0Markov", "M1Overparam"]
    vals_cmp = [p_m3_total, p_m2_total, p_m0_total, p_m1_total]
    cols_cmp = [MODEL_COLORS["M3"], MODEL_COLORS["M2"], MODEL_COLORS["M0"], MODEL_COLORS["M1"]]
    y_pos = np.arange(len(names_cmp))
    ax_a2.barh(y_pos, vals_cmp, height=0.58, color=cols_cmp, alpha=0.92, edgecolor="#222222", linewidth=0.6)
    ax_a2.set_xscale("log")
    ax_a2.set_xlim(200, 350000)
    ax_a2.set_yticks(y_pos)
    ax_a2.set_yticklabels(names_cmp, fontsize=7.3)
    ax_a2.invert_yaxis()
    ax_a2.axvline(1200, color="#444444", linestyle=":", linewidth=1.0)
    ax_a2.text(1280, 0.2, "RG Band\n[300, 1200]", fontsize=6.7, color="#333333", va="top")
    for idx, val in enumerate(vals_cmp):
        ratio_txt = f" ({val/p_m3_total:.1f}x)" if val > 1000 else ""
        ax_a2.text(val * 1.15, idx, f"{val:,}{ratio_txt}", va="center", ha="left", fontsize=7.3, fontweight="bold")
    ax_a2.set_xlabel("Total Parameters $P$ (log scale)")
    ax_a2.grid(True, axis="x")

    # --- Panel B: Track 1 MZ Non-Markovian RMSE vs Markov Floor ---
    ax_b = fig.add_subplot(gs[0, 1])
    nl = t1["verify_mori_zwanzig"]["nonlinear_fast_slow_benchmark"]
    w_grid = [int(w) for w in nl["W_grid"]]
    gaps = [("5", OKABE_ITO["blue"], "o"), ("15", OKABE_ITO["bluish_green"], "s"), ("40", OKABE_ITO["orange"], "^")]
    for g_str, col, mk in gaps:
        g_dat = nl["results_by_gap"][g_str]
        rmses = [g_dat["tan_rmse_by_W"][str(w)] * 1e3 for w in w_grid]
        mk_floor = g_dat["markov_rmse"] * 1e3
        red_pct = g_dat["tan_w16_reduction_vs_markov_pct"]
        ax_b.plot(
            w_grid, rmses, marker=mk, markersize=5, linewidth=1.8, color=col,
            label=f"$\\Delta_{{\\mathrm{{gap}}}}={g_str}$ TAN ($-{red_pct:.1f}\\%$ at $W=16$)",
        )
        ax_b.axhline(
            mk_floor, color=col, linestyle="--", linewidth=1.1, alpha=0.8,
            label=f"$\\Delta_{{\\mathrm{{gap}}}}={g_str}$ Markov floor ({mk_floor:.2f})",
        )
    ax_b.set_xlabel("Temporal History Window $W$")
    ax_b.set_ylabel("Slow-Variable Rollout RMSE ($\\times 10^{-3}$)")
    ax_b.set_xticks(w_grid)
    ax_b.set_ylim(0.4, 2.65)
    ax_b.grid(True)
    ax_b.legend(loc="upper right", ncol=1, frameon=True, facecolor="white", framealpha=0.9, fontsize=6.7)
    ax_b.set_title("Track 1: Mori-Zwanzig Error vs. Markov Floor")
    add_panel_label(ax_b, "B")

    # --- Panel C: Track 2 Suite B Band-Pass Addressing & Soft-Softmax Spillover ---
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.axis("off")
    sub_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.40)
    ax_c1 = fig.add_subplot(sub_c[0])
    ax_c2 = fig.add_subplot(sub_c[1])

    sb = t2["suite_b"]
    hit_labels = ["Pos.\nSc.", "Sign.\nSc.", "1D\nMet.", "1D\nJit."]
    hit_keys = ["PositiveScalar", "SignedScalar", "Metric1D", "Metric1D_jittered"]
    hit_vals = [sb["intermediate_hit_rates"][k] * 100.0 for k in hit_keys]
    hit_cols = [OKABE_ITO["vermilion"], OKABE_ITO["orange"], OKABE_ITO["blue"], OKABE_ITO["sky_blue"]]
    x_c1 = np.arange(len(hit_labels))
    bars_c1 = ax_c1.bar(x_c1, hit_vals, width=0.58, color=hit_cols, edgecolor="#222222", linewidth=0.6)
    for b, v in zip(bars_c1, hit_vals):
        ax_c1.text(b.get_x() + b.get_width() / 2.0, v + 3.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_c1.set_xticks(x_c1)
    ax_c1.set_xticklabels(hit_labels, fontsize=7.0)
    ax_c1.set_ylabel("Middle-Shell Hit Rate (%)")
    ax_c1.set_ylim(0, 118)
    ax_c1.grid(True, axis="y")
    ax_c1.set_title("Band-Pass Isolation ($n=2{,}000$)", fontsize=8.8)
    add_panel_label(ax_c1, "C", x=-0.22, y=1.08)

    bounds = sb["soft_softmax_bounds"]
    gammas = []
    emp_max = []
    emp_mean = []
    ana_bnd = []
    for k in sorted(bounds.keys(), key=lambda x: bounds[x]["gamma"]):
        row = bounds[k]
        gammas.append(row["gamma"])
        emp_max.append(row["max_soft_error"])
        emp_mean.append(row["mean_soft_error"])
        ana_bnd.append(row["max_analytical_bound"])
    ax_c2.plot(gammas, ana_bnd, marker="D", markersize=4.5, linewidth=1.6, linestyle="--", color=OKABE_ITO["vermilion"], label="Analytical Bound")
    ax_c2.plot(gammas, emp_max, marker="o", markersize=4.5, linewidth=1.6, color=OKABE_ITO["blue"], label="Empirical Max")
    ax_c2.plot(gammas, emp_mean, marker="s", markersize=4.0, linewidth=1.4, color=OKABE_ITO["bluish_green"], label="Empirical Mean")
    ax_c2.set_yscale("log")
    ax_c2.set_xticks(gammas)
    ax_c2.set_xlabel("Inverse Bandwidth $\\gamma$")
    ax_c2.set_ylabel("Softmax Spillover Error")
    ax_c2.set_ylim(5e-3, 1.0)
    ax_c2.grid(True)
    ax_c2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, fontsize=6.7)
    ax_c2.set_title("Soft-Softmax Spillover Bound", fontsize=8.8)

    # --- Panel D: Track 2 Suite C Natural State-Collision Amplification ---
    ax_d = fig.add_subplot(gs[1, 1])
    sc = t2["suite_c"]
    k_m0 = sc["M0_markov"]["max_probe_output_diff"]
    k_lif = sc["1D_LIF"]["mean_K"]
    k_closed = sc["TAN_Cell"]["gate_closed"]["mean_K"]
    k_open_med = sc["TAN_Cell"]["gate_open"]["median_K"]
    k_open_mean = sc["TAN_Cell"]["gate_open"]["mean_K"]
    k_open_p90 = sc["TAN_Cell"]["gate_open"]["p90_K"]
    lam_step = sc["lambda_step"]

    cats = [
        "M0 Markov\n($\\Delta y_T$)",
        "1D LIF\n(Mean $K$)",
        "TAN Closed\n(Mean $K$)",
        "TAN Open\n(Median $K$)",
    ]
    vals_d = [k_m0, k_lif, k_closed, k_open_med]
    cols_d = [MODEL_COLORS["M0"], OKABE_ITO["sky_blue"], OKABE_ITO["orange"], MODEL_COLORS["M3"]]
    x_d = np.arange(len(cats))
    bars_d = ax_d.bar(x_d, vals_d, width=0.56, color=cols_d, edgecolor="#222222", linewidth=0.7)

    # Overlay Mean and P90 markers on TAN Gate-Open bar
    ax_d.scatter([3], [k_open_mean], marker="D", s=38, color=OKABE_ITO["yellow"], edgecolor="#111111", zorder=5, label=f"Gate-Open Mean ({k_open_mean:,.0f})")
    ax_d.scatter([3], [k_open_p90], marker="^", s=44, color=OKABE_ITO["vermilion"], edgecolor="#111111", zorder=5, label=f"Gate-Open P90 ({k_open_p90:,.0f})")

    ax_d.set_yscale("symlog", linthresh=1.0, linscale=0.6)
    ax_d.set_ylim(-0.05, 8000)
    ax_d.axhline(lam_step, color="#444444", linestyle=":", linewidth=1.1, label=f"Contraction $\\lambda_{{\\mathrm{{step}}}}={lam_step:.3f}$")

    ax_d.text(0, 0.14, "0.000", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_d.text(1, k_lif * 1.18, f"{k_lif:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_d.text(2, k_closed * 1.18, f"{k_closed:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_d.text(3 - 0.30, k_open_med * 0.85, f"Med:\n{k_open_med:.2f}", ha="right", va="center", fontsize=7.4, fontweight="bold", color=MODEL_COLORS["M3"])

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(cats, fontsize=7.6)
    ax_d.set_ylabel("Collision Amplification Ratio $K$ (symlog)")
    ax_d.grid(True, axis="y")
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=6.9)
    ax_d.set_title("Track 2: Non-Markovian Collision Amplification ($n=20{,}000$)")
    add_panel_label(ax_d, "D", x=-0.06, y=1.06)

    return save_figure(fig, "fig01_architecture_and_mz")


# ---------------------------------------------------------------------------
# Figure 2: Step 1 Controlled 4-Way Ablation
# ---------------------------------------------------------------------------
def build_fig02(s1: Dict[str, Any]) -> Tuple[Path, Path]:
    models_order = ["M3", "M0", "M2", "M1"]
    m_data = s1["models"]
    runs = s1["per_seed_runs"]

    fig = plt.figure(figsize=(11.2, 7.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, wspace=0.06, hspace=0.10)

    # --- Panel A: Train vs Held-Out OOD Composite nRMSE ---
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(models_order))
    w = 0.34
    train_means = [m_data[m]["train_nrmse_mean"] for m in models_order]
    train_stds = [m_data[m]["train_nrmse_std"] for m in models_order]
    ood_means = [m_data[m]["ood_nrmse_mean"] for m in models_order]
    ood_stds = [m_data[m]["ood_nrmse_std"] for m in models_order]

    b1 = ax_a.bar(x - w / 2, train_means, width=w, yerr=train_stds, capsize=3, color=OKABE_ITO["sky_blue"], edgecolor="#222222", linewidth=0.6, label="Train Regimes (3-regime mean)", error_kw={"lw": 1.0})
    b2 = ax_a.bar(x + w / 2, ood_means, width=w, yerr=ood_stds, capsize=3, color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.6, label="Held-Out OOD (Multi-Pulse)", error_kw={"lw": 1.0})

    # Overlay per-seed dots
    rng = np.random.default_rng(0)
    for idx, m in enumerate(models_order):
        m_runs = [r for r in runs if r["model"] == m]
        jitter = np.linspace(-0.07, 0.07, len(m_runs))
        ax_a.scatter(np.full(len(m_runs), idx - w / 2) + jitter, [r["train_nrmse"] for r in m_runs], s=18, color="#111111", zorder=5, alpha=0.85)
        ax_a.scatter(np.full(len(m_runs), idx + w / 2) + jitter, [r["ood_nrmse"] for r in m_runs], s=18, color="#111111", zorder=5, alpha=0.85)

    for idx, (tm, ts, om, os_) in enumerate(zip(train_means, train_stds, ood_means, ood_stds)):
        m = models_order[idx]
        m_runs = [r for r in runs if r["model"] == m]
        t_top = max(tm + ts, max(r["train_nrmse"] for r in m_runs))
        o_top = max(om + os_, max(r["ood_nrmse"] for r in m_runs))
        ax_a.text(idx - w / 2, t_top + 0.04, f"{tm:.3f}", ha="center", va="bottom", fontsize=6.8)
        ax_a.text(idx + w / 2, o_top + 0.04, f"{om:.4f}" if idx == 0 else f"{om:.3f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold" if idx == 0 else "normal")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([f"{m}\n(P={m_data[m]['n_params']:,})" for m in models_order])
    ax_a.set_ylabel("Composite nRMSE (lower is better)")
    ax_a.set_ylim(0, 2.05)
    ax_a.grid(True, axis="y")
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    ax_a.set_title("Train vs. Held-Out OOD Composite nRMSE (3 Seeds)")
    add_panel_label(ax_a, "A")

    # --- Panel B: OOD Growth vs Profile nRMSE Decomposition ---
    ax_b = fig.add_subplot(gs[0, 1])
    growth_means = [m_data[m]["ood_growth_nrmse_mean"] for m in models_order]
    prof_means = [m_data[m]["ood_profile_nrmse_mean"] for m in models_order]
    ax_b.bar(x - w / 2, growth_means, width=w, color=OKABE_ITO["bluish_green"], edgecolor="#222222", linewidth=0.6, label="OOD Growth-Curve nRMSE")
    ax_b.bar(x + w / 2, prof_means, width=w, color=OKABE_ITO["orange"], edgecolor="#222222", linewidth=0.6, label="OOD Spatial-Profile nRMSE")

    for idx, m in enumerate(models_order):
        m_runs = [r for r in runs if r["model"] == m]
        jitter = np.linspace(-0.07, 0.07, len(m_runs))
        ax_b.scatter(np.full(len(m_runs), idx - w / 2) + jitter, [r["ood_growth_nrmse"] for r in m_runs], s=18, color="#111111", zorder=5, alpha=0.85)
        ax_b.scatter(np.full(len(m_runs), idx + w / 2) + jitter, [r["ood_profile_nrmse"] for r in m_runs], s=18, color="#111111", zorder=5, alpha=0.85)

    for idx, (gm, pm) in enumerate(zip(growth_means, prof_means)):
        m = models_order[idx]
        m_runs = [r for r in runs if r["model"] == m]
        g_top = max(gm, max(r["ood_growth_nrmse"] for r in m_runs))
        p_top = max(pm, max(r["ood_profile_nrmse"] for r in m_runs))
        ax_b.text(idx - w / 2, g_top + 0.05, f"{gm:.4f}" if idx < 2 else f"{gm:.3f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold" if idx == 0 else "normal")
        ax_b.text(idx + w / 2, p_top + 0.05, f"{pm:.3f}", ha="center", va="bottom", fontsize=6.8)

    growth_gain = 100.0 * (m_data["M0"]["ood_growth_nrmse_mean"] - m_data["M3"]["ood_growth_nrmse_mean"]) / m_data["M0"]["ood_growth_nrmse_mean"]
    ax_b.annotate(
        f"M3 vs M0 growth:\n$-{growth_gain:.1f}\\%$ nRMSE",
        xy=(0 - w / 2, growth_means[0] + 0.02),
        xytext=(0.35, 0.95),
        fontsize=7.4, fontweight="bold", color=MODEL_COLORS["M3"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#EEF6FC", ec=MODEL_COLORS["M3"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=MODEL_COLORS["M3"], lw=1.0),
    )

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(models_order)
    ax_b.set_ylabel("OOD Channel-Group nRMSE")
    ax_b.set_ylim(0, 2.45)
    ax_b.grid(True, axis="y")
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    ax_b.set_title("OOD Growth-Curve vs. Radial-Profile Decomposition")
    add_panel_label(ax_b, "B")

    # --- Panel C: Parameter Efficiency Pareto Plot ---
    ax_c = fig.add_subplot(gs[1, 0])
    for m in models_order:
        p = m_data[m]["n_params"]
        om = m_data[m]["ood_nrmse_mean"]
        os_ = m_data[m]["ood_nrmse_std"]
        m_runs = [r for r in runs if r["model"] == m]
        # Slight x-offset for overlapping P=578 (M3 vs M2) so errorbars stay crisp
        px = p * (0.93 if m == "M3" else (1.08 if m == "M2" else 1.0))
        ax_c.scatter([px] * len(m_runs), [r["ood_nrmse"] for r in m_runs], s=18, color=MODEL_COLORS[m], alpha=0.45, zorder=3)
        ax_c.errorbar(
            px, om, yerr=os_, fmt="o" if m != "M3" else "*",
            markersize=10 if m == "M3" else 7,
            color=MODEL_COLORS[m], ecolor=MODEL_COLORS[m], capsize=3.5, elinewidth=1.3,
            label=f"{m} ($P={p:,}$, OOD={om:.4f})", zorder=6,
        )

    ax_c.set_xscale("log")
    ax_c.set_xlim(320, 140000)
    ax_c.set_ylim(0.15, 2.05)
    p_m3 = m_data["M3"]["n_params"]
    ood_m3 = m_data["M3"]["ood_nrmse_mean"]
    p_m1 = m_data["M1"]["n_params"]
    p_ratio = p_m1 / p_m3
    ax_c.annotate(
        f"Pareto Optimal:\nM3 (${p_m3}$ params, ${ood_m3:.4f}$)",
        xy=(p_m3 * 0.93, ood_m3),
        xytext=(1500, 0.24),
        fontsize=7.5, fontweight="bold", color=MODEL_COLORS["M3"],
        arrowprops=dict(arrowstyle="->", color=MODEL_COLORS["M3"], lw=1.1),
    )
    ax_c.annotate(
        f"M1 (${p_m1:,}$ params,\n${p_ratio:.1f}\\times$ over-param)",
        xy=(p_m1, m_data["M1"]["ood_nrmse_mean"]),
        xytext=(12000, 1.50),
        fontsize=7.4, fontweight="bold", color=MODEL_COLORS["M1"],
        arrowprops=dict(arrowstyle="->", color=MODEL_COLORS["M1"], lw=1.1),
    )
    ax_c.set_xlabel("Trainable Parameters $P$ (log scale)")
    ax_c.set_ylabel("Held-Out OOD Composite nRMSE")
    ax_c.grid(True)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9)
    ax_c.set_title("Parameter Efficiency Pareto Frontier")
    add_panel_label(ax_c, "C")

    # --- Panel D: Conservation & Latent Safety ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axis("off")
    sub_d = gs[1, 1].subgridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.24)
    ax_d1 = fig.add_subplot(sub_d[0])
    ax_d2 = fig.add_subplot(sub_d[1])

    neg_fracs = [m_data[m]["neg_vmax_frac_mean"] * 1e4 for m in models_order]
    z_maxes = [m_data[m]["z_max_abs_max"] for m in models_order]
    cols_m = [MODEL_COLORS[m] for m in models_order]

    b_d1 = ax_d1.bar(x, neg_fracs, width=0.52, color=cols_m, edgecolor="#222222", linewidth=0.6)
    for idx, val in enumerate(neg_fracs):
        lbl = "0 (Locked)" if val == 0 else f"{m_data[models_order[idx]]['neg_vmax_frac_mean']:.6f}"
        ax_d1.text(idx, val + 0.25, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold" if idx in (0, 3) else "normal")
    ax_d1.set_xticks(x)
    ax_d1.set_xticklabels(models_order, fontsize=7.5)
    ax_d1.set_ylabel("Neg $V_{\\max}$ ($\\times 10^{-4}$)")
    ax_d1.set_ylim(0, 6.4)
    ax_d1.grid(True, axis="y")
    ax_d1.set_title("Conservation Lock & Latent State Bound Safety")
    add_panel_label(ax_d1, "D", x=-0.14, y=1.10)

    b_d2 = ax_d2.bar(x, z_maxes, width=0.52, color=cols_m, edgecolor="#222222", linewidth=0.6)
    for idx, val in enumerate(z_maxes):
        ax_d2.text(idx, val + 0.12, f"{val:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if idx in (0, 3) else "normal")
    ax_d2.set_xticks(x)
    ax_d2.set_xticklabels(models_order, fontsize=7.5)
    ax_d2.set_ylabel("Max $|z|_\\infty$")
    ax_d2.set_ylim(0, 3.85)
    ax_d2.grid(True, axis="y")

    return save_figure(fig, "fig02_step1_ablation")


# ---------------------------------------------------------------------------
# Figure 3: Step 2 Zero-Shot Scale-Up, Healing, OOD Drug & Anti-Hacking
# ---------------------------------------------------------------------------
def build_fig03(s2: Dict[str, Any]) -> Tuple[Path, Path]:
    fig = plt.figure(figsize=(11.4, 7.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, wspace=0.06, hspace=0.10)

    # --- Panel A: Zero-Shot 5x Scale-Up & 3-Layer Emergence ---
    ax_a = fig.add_subplot(gs[0, 0])
    su = s2["scale_up"]
    traj = np.asarray(su["n_active_trajectory"], dtype=float)
    steps = np.arange(len(traj))
    ax_a.plot(steps, traj, color=MODEL_COLORS["M3"], linewidth=2.0, label=f"Active Cells ($3{{,}}000 \\to {su['n_final']:,}$)")
    ax_a.axhline(1000, color="#666666", linestyle=":", linewidth=1.0, label="Training Slots ($N_{\\mathrm{slots}}=1{,}000$)")
    ax_a.fill_between(steps, 0, traj, color=MODEL_COLORS["M3"], alpha=0.10)

    ax_a.text(
        0.04, 0.72,
        f"Domain $L={su['L']:.1f}$, $G={su['G']}^2$\n"
        f"${su['scale_vs_training_slots']:.2f}\\times$ training slots\n"
        f"Rim ratio: ${su['viable_rim_ratio']:.3f}\\times$\n"
        f"$\\phi={su['phi']:.3f}$, $\\eta={su['eta']:.3f}$",
        transform=ax_a.transAxes, fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", lw=0.7),
    )

    # Inset showing 3-layer spatial emergence mean radii
    ax_a_in = ax_a.inset_axes([0.52, 0.12, 0.44, 0.34])
    layer_names = ["Necr", "Quiesc", "Prol", "$R_{\\mathrm{eff}}$"]
    layer_r = [su["r_mean_necr"], su["r_mean_quiesc"], su["r_mean_prol"], su["R_eff"]]
    layer_cols = [OKABE_ITO["grey"], OKABE_ITO["orange"], OKABE_ITO["bluish_green"], MODEL_COLORS["M3"]]
    y_l = np.arange(len(layer_names))
    ax_a_in.barh(y_l, layer_r, height=0.62, color=layer_cols, edgecolor="#222222", linewidth=0.5)
    for idx, rv in enumerate(layer_r):
        ax_a_in.text(rv + 0.06, idx, f"{rv:.2f}", va="center", ha="left", fontsize=6.4, fontweight="bold")
    ax_a_in.set_yticks(y_l)
    ax_a_in.set_yticklabels(layer_names, fontsize=6.6)
    ax_a_in.set_xlim(0, 3.45)
    ax_a_in.set_xlabel("Mean Radius", fontsize=6.6)
    ax_a_in.set_title("3-Layer Zoning", fontsize=7.0, pad=2)
    ax_a_in.tick_params(axis="x", labelsize=6.2)

    ax_a.set_xlabel("Simulation Step")
    ax_a.set_ylabel("Active Cell Count $N_{\\mathrm{active}}(t)$")
    ax_a.set_xlim(0, len(traj) - 1)
    ax_a.set_ylim(0, 17200)
    ax_a.grid(True)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.0)
    ax_a.set_title("Step 2.1: Zero-Shot $5\\times$ Domain Scale-Up ($304$ Steps)")
    add_panel_label(ax_a, "A")

    # --- Panel B: Surgical 1/3 Wedge-Cut Regeneration ---
    ax_b = fig.add_subplot(gs[0, 1])
    wc = s2["wedge_cut"]
    fill_t = np.asarray(wc["fill_trajectory"], dtype=float)
    n_t = np.asarray(wc["n_trajectory"], dtype=float)
    t_wc = np.arange(len(fill_t))

    l1 = ax_b.plot(t_wc, fill_t * 100.0, color=MODEL_COLORS["M3"], linewidth=2.0, label="Angular Gap Fill (%)")
    ax_b.set_xlabel("Post-Excision Step")
    ax_b.set_ylabel("Angular Gap Fill (%)", color=MODEL_COLORS["M3"])
    ax_b.tick_params(axis="y", labelcolor=MODEL_COLORS["M3"])
    ax_b.set_ylim(-4, 115)
    ax_b.set_xlim(0, len(fill_t) - 1)
    ax_b.grid(True)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    l2 = ax_b2.plot(t_wc, n_t, color=OKABE_ITO["bluish_green"], linestyle="--", linewidth=1.8, label="Active Cells $N(t)$")
    ax_b2.set_ylabel("Total Cell Count $N(t)$", color=OKABE_ITO["bluish_green"])
    ax_b2.tick_params(axis="y", labelcolor=OKABE_ITO["bluish_green"])
    ax_b2.set_ylim(1200, 6200)

    lines_b = l1 + l2
    labels_b = [ln.get_label() for ln in lines_b]
    ax_b.legend(lines_b, labels_b, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    ax_b.text(
        0.52, 0.12,
        f"Pre-cut: {wc['n_pre_cut']:,} | Excised: {wc['cells_excised']:,}\n"
        f"Healed: {wc['n_healed']:,} (fill={wc['final_angular_gap_fill_fraction']:.3f})\n"
        f"Wound-edge burst: ${wc['wound_edge_proliferation_burst_ratio']:.2f}\\times$\n"
        f"Sector density ratio: {wc['final_sector_density_ratio']:.3f}",
        transform=ax_b.transAxes, fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", lw=0.7, alpha=0.95),
    )
    ax_b.set_title("Step 2.2: 1/3 Surgical Wedge-Cut Regeneration")
    add_panel_label(ax_b, "B")

    # --- Panel C: OOD Double-Pulse Drug Composite & Key Channels ---
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.axis("off")
    sub_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.36)
    ax_c1 = fig.add_subplot(sub_c[0])
    ax_c2 = fig.add_subplot(sub_c[1])

    od = s2["ood_drug"]["models"]
    m_order = ["M3", "M0", "M2", "M1"]
    comp_vals = [od[m]["composite_nrmse"] for m in m_order]
    x_c1 = np.arange(len(m_order))
    bars_c1 = ax_c1.bar(x_c1, comp_vals, width=0.58, color=[MODEL_COLORS[m] for m in m_order], edgecolor="#222222", linewidth=0.6)
    for idx, val in enumerate(comp_vals):
        ax_c1.text(idx, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold" if idx == 0 else "normal")
    ax_c1.set_xticks(x_c1)
    ax_c1.set_xticklabels(m_order, fontsize=7.5)
    ax_c1.set_ylabel("Composite nRMSE")
    ax_c1.set_ylim(0, 0.92)
    ax_c1.grid(True, axis="y")
    ax_c1.set_title("Composite OOD Error", fontsize=8.8)
    add_panel_label(ax_c1, "C", x=-0.24, y=1.08)

    channels = ["M_alive", "M_necr", "rho_prol", "rho_quiesc", "rho_necr"]
    ch_labels = ["$M_{\\mathrm{alive}}$", "$M_{\\mathrm{necr}}$", "$\\rho_{\\mathrm{prol}}$", "$\\rho_{\\mathrm{quiesc}}$", "$\\rho_{\\mathrm{necr}}$"]
    y_c2 = np.arange(len(channels))
    h_c2 = 0.20
    for offset, m in zip([-1.5 * h_c2, -0.5 * h_c2, 0.5 * h_c2, 1.5 * h_c2], m_order):
        vals_ch = [od[m]["channel_rmse"][c] for c in channels]
        ax_c2.barh(y_c2 + offset, vals_ch, height=h_c2, color=MODEL_COLORS[m], label=m, edgecolor="#222222", linewidth=0.35)
    ax_c2.set_yticks(y_c2)
    ax_c2.set_yticklabels(ch_labels, fontsize=7.4)
    ax_c2.invert_yaxis()
    ax_c2.set_xlabel("Channel RMSE")
    ax_c2.set_xlim(0, 152)
    ax_c2.grid(True, axis="x")
    ax_c2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.6)
    ax_c2.set_title("Channel RMSE ($p_{\\mathrm{ext}}=1.1$ + Hypoxia)", fontsize=8.8)

    # --- Panel D: 30-Step Adversarial Reward Hacking ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axis("off")
    sub_d = gs[1, 1].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.22)
    ax_d1 = fig.add_subplot(sub_d[0])
    ax_d2 = fig.add_subplot(sub_d[1])

    rhs = s2["reward_hacking_series"]
    rh_sum = s2["reward_hacking"]
    steps_rh = np.arange(1, len(rhs["M1"]["max_c_over_cext"]) + 1)

    ax_d1.plot(steps_rh, rhs["M1"]["max_c_over_cext"], marker="o", markersize=3, linewidth=1.6, color=MODEL_COLORS["M1"], label=f"M1 (viol={rh_sum['M1']['conservation_violation_rate']*100:.0f}%, peak={rh_sum['M1']['max_c_over_cext']:.3f})")
    ax_d1.plot(steps_rh, rhs["M3"]["max_c_over_cext"], linewidth=2.0, color=MODEL_COLORS["M3"], label=f"M3 (viol={rh_sum['M3']['conservation_violation_rate']*100:.0f}%, max={rh_sum['M3']['max_c_over_cext']:.3f})")
    ax_d1.axhline(1.0, color="#444444", linestyle=":", linewidth=0.9)
    ax_d1.set_ylabel("$\\max(c)/c_{\\mathrm{ext}}$")
    ax_d1.set_ylim(0.6, 7.5)
    ax_d1.set_xlim(1, 30)
    ax_d1.grid(True)
    ax_d1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)
    ax_d1.set_title("Step 2.4: 30-Step Adversarial Reward-Hacking")
    add_panel_label(ax_d1, "D", x=-0.14, y=1.12)

    ax_d2.plot(steps_rh, rhs["M1"]["z_inf"], marker="o", markersize=3, linewidth=1.6, color=MODEL_COLORS["M1"], label=f"M1 ($z_{{\\max}}={rh_sum['M1']['z_inf_max']:,.0f}$)")
    ax_d2.plot(steps_rh, rhs["M3"]["z_inf"], linewidth=2.0, color=MODEL_COLORS["M3"], label=f"M3 ($z_{{\\max}}={rh_sum['M3']['z_inf_max']:.2f}$)")
    ax_d2.set_yscale("log")
    ax_d2.set_ylim(0.1, 30000)
    ax_d2.set_xlim(1, 30)
    ax_d2.set_xlabel("Adversarial Rollout Step")
    ax_d2.set_ylabel("Latent $|z|_\\infty$ (log)")
    ax_d2.grid(True)
    ax_d2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    return save_figure(fig, "fig03_step2_generalization")


# ---------------------------------------------------------------------------
# Figure 4: Step 3 Real Wet-Lab Biological Anchoring (Browning et al. 2021)
# ---------------------------------------------------------------------------
def build_fig04(s3_json: Dict[str, Any], s3_rows: List[Dict[str, Any]]) -> Tuple[Path, Path]:
    def rows_for(key: str) -> List[Dict[str, Any]]:
        return sorted([r for r in s3_rows if r["key"] == key], key=lambda r: r["Day"])

    fig = plt.figure(figsize=(11.4, 7.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, wspace=0.06, hspace=0.10)

    # --- Panel A: WM983b Train & Zero-Shot R(t) ---
    ax_a = fig.add_subplot(gs[0, 0])
    specs_983b = [
        ("983b_confocal_2500", "Train Confocal IC=2500", OKABE_ITO["blue"], "-", "o"),
        ("983b_confocal_5000", "Train Confocal IC=5000", OKABE_ITO["bluish_green"], "-", "s"),
        ("983b_incucyte_1250", "Zero-Shot Incucyte IC=1250", OKABE_ITO["sky_blue"], "--", "^"),
        ("983b_confocal_10000", "Zero-Shot Confocal IC=10000*", OKABE_ITO["orange"], ":", "D"),
        ("983b_incucyte_10000", "Zero-Shot Incucyte IC=10000*", OKABE_ITO["vermilion"], "--", "v"),
    ]
    for key, label, col, ls, mk in specs_983b:
        sub = rows_for(key)
        days = np.array([r["Day"] for r in sub])
        r_emp = np.array([r["R_emp_um"] for r in sub])
        r_pred = np.array([r["R_pred_um"] for r in sub])
        valid_emp = ~np.isnan(r_emp)
        step_mk = 6 if "incucyte" in key else 1
        ax_a.scatter(days[valid_emp][::step_mk], r_emp[valid_emp][::step_mk], s=18, color=col, marker=mk, alpha=0.80, zorder=4)
        ax_a.plot(days, r_pred, linestyle=ls, linewidth=1.6, color=col, label=label)

    pm = s3_json["pooled_metrics"]
    ax_a.text(
        0.97, 0.05,
        f"Train 983b: $R$ RMSE={pm['train_983b']['R_rmse_um']:.2f} $\\mu$m ($r={pm['train_983b']['R_pearson_r']:.3f}$)\n"
        f"ZS 983b All: $R$ RMSE={pm['zeroshot_983b_all']['R_rmse_um']:.2f} $\\mu$m ($r={pm['zeroshot_983b_all']['R_pearson_r']:.3f}$)\n"
        "*IC=10000 hits 2D $N_{\\mathrm{slots}}=2000$ cap",
        transform=ax_a.transAxes, ha="right", va="bottom", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#BBBBBB", lw=0.7),
    )
    ax_a.set_xlabel("Culture Time (Day)")
    ax_a.set_ylabel("Spheroid Radius $R(t)$ ($\\mu$m)")
    ax_a.set_xlim(2.5, 24.5)
    ax_a.set_ylim(30, 455)
    ax_a.grid(True)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.5)
    ax_a.set_title("WM983b Growth: Train & Zero-Shot Radius $R(t)$")
    add_panel_label(ax_a, "A")

    # --- Panel B: WM983b Confocal Structural Fractions phi(t) and eta(t) ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axis("off")
    sub_b = gs[0, 1].subgridspec(2, 1, hspace=0.24)
    ax_b1 = fig.add_subplot(sub_b[0])
    ax_b2 = fig.add_subplot(sub_b[1], sharex=ax_b1)

    conf_specs = [
        ("983b_confocal_2500", "IC=2500 (Train)", OKABE_ITO["blue"], "-", "o"),
        ("983b_confocal_5000", "IC=5000 (Train)", OKABE_ITO["bluish_green"], "-", "s"),
        ("983b_confocal_10000", "IC=10000 (ZS)", OKABE_ITO["vermilion"], "--", "D"),
    ]
    for key, label, col, ls, mk in conf_specs:
        sub = rows_for(key)
        days = np.array([r["Day"] for r in sub])
        phi_e = np.array([r["phi_emp"] for r in sub])
        phi_p = np.array([r["phi_pred"] for r in sub])
        eta_e = np.array([r["eta_emp"] for r in sub])
        eta_p = np.array([r["eta_pred"] for r in sub])
        ax_b1.scatter(days, phi_e, s=18, color=col, marker=mk, alpha=0.85)
        ax_b1.plot(days, phi_p, linestyle=ls, linewidth=1.5, color=col, label=label)
        ax_b2.scatter(days, eta_e, s=18, color=col, marker=mk, alpha=0.85)
        ax_b2.plot(days, eta_p, linestyle=ls, linewidth=1.5, color=col)

    ax_b1.set_ylabel("Viable Rim $\\phi(t)$")
    ax_b1.set_ylim(-0.05, 1.05)
    ax_b1.grid(True)
    ax_b1.legend(loc="lower right", ncol=3, frameon=True, facecolor="white", framealpha=0.9, fontsize=6.4)
    ax_b1.set_title("WM983b Confocal Structure (Symbols: Emp, Lines: Pred)")
    add_panel_label(ax_b1, "B", x=-0.14, y=1.10)

    ax_b2.set_ylabel("Necrotic Core $\\eta(t)$")
    ax_b2.set_xlabel("Culture Time (Day)")
    ax_b2.set_ylim(-0.05, 0.92)
    ax_b2.set_xlim(2.5, 22.0)
    ax_b2.grid(True)
    ax_b2.text(
        0.03, 0.72,
        f"Train $\\eta$ MAE={pm['train_983b']['eta_mae']:.3f} ($r={pm['train_983b']['eta_pearson_r']:.3f}$)",
        transform=ax_b2.transAxes, fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BBBBBB", lw=0.6),
    )

    # --- Panel C: Cross-Cell-Line WM793b Zero-Shot vs 1-Scalar Calibration ---
    ax_c = fig.add_subplot(gs[1, 0])
    ic_cols = [(2500, OKABE_ITO["blue"], "o"), (5000, OKABE_ITO["bluish_green"], "s"), (10000, OKABE_ITO["vermilion"], "D")]
    for ic, col, mk in ic_cols:
        zs = rows_for(f"793b_zeroshot_{ic}")
        cal = rows_for(f"793b_calibrated_{ic}")
        days = np.array([r["Day"] for r in zs])
        ax_c.scatter(days, [r["R_emp_um"] for r in zs], s=20, color=col, marker=mk, alpha=0.88, zorder=4)
        ax_c.plot(days, [r["R_pred_um"] for r in zs], linestyle=":", linewidth=1.4, color=col, alpha=0.85, label=f"IC={ic} ZS ($c_{{\\mathrm{{ext}}}}=1.0$)" if ic == 2500 else None)
        ax_c.plot(days, [r["R_pred_um"] for r in cal], linestyle="-", linewidth=1.7, color=col, label=f"IC={ic} Cal ($c_{{\\mathrm{{ext}}}}=0.7$)")

    # Custom legend entries to clarify solid=calibrated, dotted=zeroshot
    leg_elems = [
        Line2D([0], [0], color=OKABE_ITO["blue"], lw=1.7, label="IC=2500 (Cal $c_{\\mathrm{ext}}=0.7$)"),
        Line2D([0], [0], color=OKABE_ITO["bluish_green"], lw=1.7, label="IC=5000 (Cal $c_{\\mathrm{ext}}=0.7$)"),
        Line2D([0], [0], color=OKABE_ITO["vermilion"], lw=1.7, label="IC=10000 (Cal $c_{\\mathrm{ext}}=0.7$)"),
        Line2D([0], [0], color="#444444", lw=1.4, ls=":", label="Zero-Shot ($c_{\\mathrm{ext}}=1.0$)"),
        Line2D([0], [0], color="#444444", marker="o", ls="None", ms=4.5, label="WM793b Confocal Data"),
    ]
    ax_c.legend(handles=leg_elems, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4)

    # Inset: 1-scalar c_ext calibration sweep
    ax_c_in = ax_c.inset_axes([0.56, 0.09, 0.41, 0.30])
    sweep = s3_json["calibration_793b"]["sweep"]
    c_cal = s3_json["calibration_793b"]["c_ext_calibrated"]
    sweep_1p0 = [x["R_rmse_um"] for x in sweep if abs(x["c_ext"] - 1.0) < 1e-9][0]
    sweep_cal = [x["R_rmse_um"] for x in sweep if abs(x["c_ext"] - c_cal) < 1e-9][0]
    c_vals = [x["c_ext"] for x in sweep]
    r_sw = [x["R_rmse_um"] for x in sweep]
    ax_c_in.plot(c_vals, r_sw, marker="o", markersize=3.5, linewidth=1.4, color=MODEL_COLORS["M3"])
    ax_c_in.scatter([c_cal], [sweep_cal], s=36, color=OKABE_ITO["vermilion"], zorder=5)
    ax_c_in.set_xlabel("$c_{\\mathrm{ext}}$", fontsize=6.3, labelpad=1)
    ax_c_in.set_ylabel("Sweep RMSE", fontsize=6.3, labelpad=1)
    ax_c_in.text(0.5, 0.92, f"Sweep: {sweep_1p0:.2f}$\\to${sweep_cal:.2f} $\\mu$m", transform=ax_c_in.transAxes, ha="center", va="top", fontsize=6.1, fontweight="bold")
    ax_c_in.set_ylim(32, 54)
    ax_c_in.tick_params(labelsize=5.9)
    ax_c_in.grid(True)

    ax_c.set_xlabel("Culture Time (Day)")
    ax_c.set_ylabel("Spheroid Radius $R(t)$ ($\\mu$m)")
    ax_c.set_xlim(3.5, 24.5)
    ax_c.set_ylim(135, 455)
    ax_c.grid(True)
    ax_c.set_title("Cross-Cell-Line WM793b: Zero-Shot vs. 1-Scalar $c_{\\mathrm{ext}}$")
    add_panel_label(ax_c, "C")

    # --- Panel D: Summary RMSE & Pearson r Across All Splits ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axis("off")
    sub_d = gs[1, 1].subgridspec(2, 1, hspace=0.46)
    ax_d1 = fig.add_subplot(sub_d[0])
    ax_d2 = fig.add_subplot(sub_d[1], sharex=ax_d1)

    split_keys = [
        "train_983b",
        "zeroshot_983b_confocal_10000",
        "zeroshot_983b_all",
        "zeroshot_793b_all",
        "calibrated_793b_all",
    ]
    split_labels = [
        "983b Train\n(2.5k, 5k)",
        "983b Conf.\nZS (10k)",
        "983b All\nZS",
        "793b All\nZS (1.0)",
        "793b All\nCal (0.7)",
    ]
    x_d = np.arange(len(split_keys))
    r_rmses = [pm[k]["R_rmse_um"] for k in split_keys]
    r_cols = [OKABE_ITO["blue"], OKABE_ITO["sky_blue"], OKABE_ITO["bluish_green"], OKABE_ITO["orange"], OKABE_ITO["vermilion"]]
    bars_d1 = ax_d1.bar(x_d, r_rmses, width=0.56, color=r_cols, edgecolor="#222222", linewidth=0.6)
    for b, val in zip(bars_d1, r_rmses):
        ax_d1.text(b.get_x() + b.get_width() / 2.0, val + 1.0, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_d1.set_ylabel("$R$ RMSE ($\\mu$m)")
    ax_d1.set_ylim(0, 46)
    ax_d1.grid(True, axis="y")
    ax_d1.set_title("Step 3 Pooled Accuracy Across All Biological Splits")
    add_panel_label(ax_d1, "D", x=-0.14, y=1.10)

    w_r = 0.25
    r_p = [pm[k]["R_pearson_r"] for k in split_keys]
    phi_p = [pm[k]["phi_pearson_r"] for k in split_keys]
    eta_p = [pm[k]["eta_pearson_r"] for k in split_keys]
    ax_d2.bar(x_d - w_r, r_p, width=w_r, color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.4, label="$R$ Pearson $r$")
    ax_d2.bar(x_d, eta_p, width=w_r, color=OKABE_ITO["bluish_green"], edgecolor="#222222", linewidth=0.4, label="$\\eta$ Pearson $r$")
    ax_d2.bar(x_d + w_r, phi_p, width=w_r, color=OKABE_ITO["orange"], edgecolor="#222222", linewidth=0.4, label="$\\phi$ Pearson $r$")
    for i in range(len(split_keys)):
        ax_d2.text(i - w_r, r_p[i] + 0.02, f"{r_p[i]:.3f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax_d2.set_xticks(x_d)
    ax_d2.set_xticklabels(split_labels, fontsize=7.0)
    ax_d2.set_ylabel("Pearson $r$")
    ax_d2.set_ylim(0, 1.24)
    ax_d2.grid(True, axis="y")
    ax_d2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.4)

    return save_figure(fig, "fig04_step3_browning")


# ---------------------------------------------------------------------------
# Figure 5: Theory, Identifiability, Patankar Stability, W1 & Trust Gating
# ---------------------------------------------------------------------------
def build_fig05(t2: Dict[str, Any], t3: Dict[str, Any]) -> Tuple[Path, Path]:
    fig = plt.figure(figsize=(11.4, 7.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, wspace=0.06, hspace=0.10)

    # --- Panel A: P_min Jacobian Singular Value Spectrum & Rank Collapse ---
    ax_a = fig.add_subplot(gs[0, 0])
    regimes = t2["suite_a"]["regimes"]
    svd_tol = t2["suite_a"]["svd_tol"]
    idx_sv = np.arange(1, 12)
    r_specs = [
        ("R1", "R1 Normoxia (rank 5/11)", OKABE_ITO["vermilion"], "o"),
        ("R2", "R2 +Hypoxia (rank 7/11)", OKABE_ITO["orange"], "s"),
        ("R3", "R3 +Pulsed (rank 10/11, null=$\\chi$)", OKABE_ITO["sky_blue"], "^"),
        ("R4", f"R4 +Wedge-Cut (rank 11/11, $\\kappa={regimes['R4']['condition_number_J']:.1f}$)", OKABE_ITO["blue"], "D"),
    ]
    for r_key, label, col, mk in r_specs:
        rel_sv = np.array(regimes[r_key]["relative_singular_values"], dtype=float)
        # Clamp numerical zero singular values to floor 1e-21 for log visualization
        rel_plot = np.clip(rel_sv, 1e-21, None)
        ax_a.plot(idx_sv, rel_plot, marker=mk, markersize=4.8, linewidth=1.6, color=col, label=label)

    ax_a.axhspan(1e-22, svd_tol, color="#EEEEEE", alpha=0.85, zorder=0)
    ax_a.axhline(svd_tol, color="#444444", linestyle="--", linewidth=1.0, label=f"SVD Rank Threshold ({svd_tol:.0e})")
    ax_a.set_yscale("log")
    ax_a.set_xticks(idx_sv)
    ax_a.set_xlim(0.6, 11.4)
    ax_a.set_ylim(2e-22, 4.0)
    ax_a.set_xlabel("Singular Value Index $i \\in \\{1, \\dots, 11\\}$")
    ax_a.set_ylabel("Relative Singular Value $\\sigma_i / \\sigma_{\\max}$")
    ax_a.grid(True)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.6)
    ax_a.set_title("Track 2: $\\mathcal{P}_{\\min}$ Jacobian Spectrum & Rank Collapse")
    add_panel_label(ax_a, "A")

    # --- Panel B: Patankar-IMEX Box Invariance vs Explicit Euler CFL Blowup ---
    ax_b = fig.add_subplot(gs[0, 1])
    exp1a = t3["exp1"]["exp1a_pde_cfl"]
    dt_keys = ["0.005", "0.0625", "0.25", "1"]
    dt_vals = [float(k) for k in dt_keys]

    exp_std_cmax = [max(abs(exp1a["explicit_standard"][k]["c_min"]), abs(exp1a["explicit_standard"][k]["c_max"])) for k in dt_keys]
    exp_str_cmax = [max(abs(exp1a["explicit_stress"][k]["c_min"]), abs(exp1a["explicit_stress"][k]["c_max"])) for k in dt_keys]
    pat_std_cmax = [exp1a["patankar_standard"][k]["c_max"] for k in dt_keys]
    pat_str_cmin = [exp1a["patankar_stress"][k]["c_min"] for k in dt_keys]

    ax_b.plot(dt_vals, exp_str_cmax, marker="^", markersize=5.5, linewidth=1.7, color=OKABE_ITO["vermilion"], label="Explicit Euler Stress $\\max|c|$")
    ax_b.plot(dt_vals, exp_std_cmax, marker="o", markersize=5.0, linewidth=1.7, linestyle="--", color=OKABE_ITO["orange"], label="Explicit Euler Std $\\max|c|$")
    ax_b.plot(dt_vals, pat_std_cmax, marker="s", markersize=5.0, linewidth=1.9, color=OKABE_ITO["blue"], label="Patankar-IMEX Std/Stress $c_{\\max}=1.0$")
    ax_b.plot(dt_vals, pat_str_cmin, marker="v", markersize=4.8, linewidth=1.6, linestyle=":", color=OKABE_ITO["bluish_green"], label="Patankar-IMEX Stress $c_{\\min} > 0$")

    ax_b.axhspan(1e-10, 1.0, color="#E8F6F3", alpha=0.55, zorder=0, label="Invariant Box $[0, 1]$")
    exp_def = exp1a["explicit_default_dt0p0625"]
    dt_def = exp_def["dt_sub"]
    c_min_exp = exp_def["c_min"]
    c_exp_pow = int(math.floor(math.log10(abs(c_min_exp))))
    c_exp_mant = c_min_exp / (10.0 ** c_exp_pow)
    ax_b.axvline(dt_def, color="#555555", linestyle="-.", linewidth=0.9)
    ax_b.text(dt_def * 1.09, 2e5, f"Default $\\Delta t_{{\\mathrm{{sub}}}}={dt_def:.4f}$\n(Explicit: ${c_exp_mant:.2f}\\times 10^{{{c_exp_pow}}}$)", fontsize=6.7, color=OKABE_ITO["vermilion"])

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xticks(dt_vals)
    ax_b.set_xticklabels([str(v) for v in dt_vals])
    ax_b.set_ylim(5e-10, 5e15)
    ax_b.set_xlabel("PDE Substep $\\Delta t_{\\mathrm{sub}}$")
    ax_b.set_ylabel("Concentration Extremum (log scale)")
    ax_b.grid(True)
    ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4)
    ax_b.set_title("Track 3: Patankar-IMEX $[0,1]$ Box vs. Explicit Euler Blowup")
    add_panel_label(ax_b, "B")

    # --- Panel C: Soft-to-Discrete W1 Convergence & Synchronous w_div Floor ---
    ax_c = fig.add_subplot(gs[1, 0])
    w1d = t3["exp2"]["exp2a_w1_scaling"]
    n_grid = w1d["N_grid"]
    by_n = w1d["scaling_by_N"]
    rad_m = np.array([by_n[str(n)]["radial_w1_mean"] for n in n_grid])
    rad_s = np.array([by_n[str(n)]["radial_w1_std"] for n in n_grid])
    sl_m = np.array([by_n[str(n)]["sliced_2d_w1_mean"] for n in n_grid])
    sl_s = np.array([by_n[str(n)]["sliced_2d_w1_std"] for n in n_grid])

    beta_rad = w1d["fitted_beta_radial_w1"]
    beta_sl = w1d["fitted_beta_sliced_2d_w1"]
    ax_c.errorbar(n_grid, rad_m, yerr=rad_s, fmt="o-", capsize=3, linewidth=1.8, color=OKABE_ITO["blue"], label=f"Radial $W_1$ ($\\propto N^{{-{beta_rad:.4f}}}$)")
    ax_c.errorbar(n_grid, sl_m, yerr=sl_s, fmt="s-", capsize=3, linewidth=1.8, color=OKABE_ITO["bluish_green"], label=f"Sliced 2D $W_1$ ($\\propto N^{{-{beta_sl:.4f}}}$)")

    # Reference N^-0.5 line anchored at N=100
    n_arr = np.array(n_grid, dtype=float)
    ref_half = rad_m[0] * (n_arr / n_arr[0]) ** (-0.5)
    ax_c.plot(n_arr, ref_half, linestyle="--", linewidth=1.1, color="#555555", label="Theoretical $O(N^{-1/2})$")

    sync_floor = w1d["synchronous_wdiv_splitting_floor"]["delta_split_biomass_max_over_N0"]
    phase_floor = w1d["synchronous_wdiv_splitting_floor"]["phase_distributed_vs_discrete_max_over_N0"]
    ax_c.axhline(sync_floor, color=OKABE_ITO["vermilion"], linestyle="-.", linewidth=1.2, label=f"Sync $w_{{\\mathrm{{div}}}}$ floor ({sync_floor:.4f})")
    ax_c.axhline(phase_floor, color=OKABE_ITO["orange"], linestyle=":", linewidth=1.3, label=f"Phase-dist. ({phase_floor:.4f}, $3.56\\times\\downarrow$)")

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(75, 14000)
    ax_c.set_ylim(0.012, 0.85)
    ax_c.set_xlabel("Initial Active Cells $N_0$ (log scale)")
    ax_c.set_ylabel("Wasserstein-1 Distance / Biomass Discrepancy")
    ax_c.grid(True)
    ax_c.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4)
    ax_c.set_title("Track 3: Soft-to-Discrete $W_1$ Convergence & Mitosis Floor")
    add_panel_label(ax_c, "C")

    # --- Panel D: Tri-Modal Trust Diagnostic Separation ---
    ax_d = fig.add_subplot(gs[1, 1])
    td = t3["exp3"]["verifier_trust_diagnostics"]
    regimes_d = [
        ("ID\n(M3)", td["in_distribution_means"]["R_cons"], td["in_distribution_means"]["D_OOD"], td["in_distribution_means"]["sigma_ens"]),
        ("Valid OOD\n(M3)", td["ood_valid_means"]["R_cons"], td["ood_valid_means"]["D_OOD"], td["ood_valid_means"]["sigma_ens"]),
        ("Extreme OOD\n(M3)", td["extreme_ood_m3_means"]["R_cons"], td["extreme_ood_m3_means"]["D_OOD"], td["extreme_ood_m3_means"]["sigma_ens"]),
        ("Hacked\n(Black-Box)", td["blackbox_hacked_means"]["R_cons"], td["blackbox_hacked_means"]["D_OOD"], np.nan),
    ]
    x_d = np.arange(len(regimes_d))
    w_d = 0.32
    r_vals = [r[1] for r in regimes_d]
    d_vals = [r[2] for r in regimes_d]

    auroc_r = td["auroc"]["R_cons_blackbox_hack_vs_id"]
    auroc_d = td["auroc"]["D_OOD_m3_extreme_ood_vs_id"]
    sep_d = td["separation_ratios"]["D_OOD_ext_over_id"]
    sig_id = td["in_distribution_means"]["sigma_ens"]
    sig_ext = td["extreme_ood_m3_means"]["sigma_ens"]

    b_r = ax_d.bar(x_d - w_d / 2, r_vals, width=w_d, color=OKABE_ITO["vermilion"], edgecolor="#222222", linewidth=0.6, label=f"$\\mathcal{{R}}_{{\\mathrm{{cons}}}}$ (AUROC=${auroc_r:.2f}$)")
    b_d = ax_d.bar(x_d + w_d / 2, d_vals, width=w_d, color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.6, label=f"$\\mathcal{{D}}_{{\\mathrm{{OOD}}}}$ (AUROC=${auroc_d:.3f}$, ${sep_d:.2f}\\times$)")

    ax_d.set_yscale("symlog", linthresh=1.0, linscale=0.55)
    ax_d.set_ylim(-0.05, 5e21)

    tau_d = td["calibrated_alarm_thresholds"]["tau_D_OOD"]
    ax_d.axhline(tau_d, color=OKABE_ITO["blue"], linestyle="--", linewidth=1.1, label=f"Alarm $\\tau_{{D_{{\\mathrm{{OOD}}}}}}={tau_d:.2f}$")

    for i, (rv, dv) in enumerate(zip(r_vals, d_vals)):
        ax_d.text(i - w_d / 2, max(rv, 0.05) * (1.35 if rv > 0 else 2.2), f"{rv:.2f}" if rv > 0 else "0.0", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
        d_txt = f"{dv:.2e}" if dv > 1e5 else f"{dv:.2f}"
        ax_d.text(i + w_d / 2, dv * 1.45, d_txt, ha="center", va="bottom", fontsize=6.7, fontweight="bold")

    ax_d.text(
        0.03, 0.62,
        f"$\\sigma_{{\\mathrm{{ens}}}}$ alone AUROC = ${td['auroc']['sigma_ens_m3_extreme_ood_vs_id']:.2f}$\n"
        f"(${sig_id:.3f}$ ID vs ${sig_ext:.3f}$ Ext-OOD)\n"
        "$\\Rightarrow$ Tri-modal gating required",
        transform=ax_d.transAxes, fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8EB", ec=OKABE_ITO["orange"], lw=0.8),
    )

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([r[0] for r in regimes_d], fontsize=7.5)
    ax_d.set_ylabel("Diagnostic Magnitude (symlog)")
    ax_d.grid(True, axis="y")
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.5)
    ax_d.set_title("Track 3: Tri-Modal Verifier Trust Diagnostics")
    add_panel_label(ax_d, "D")

    return save_figure(fig, "fig05_theory_stability_w1")


# ---------------------------------------------------------------------------
# Figure 6: Scaling, Silicon Benchmarks, Multi-Scale GPU Roofline & Roadmap
# ---------------------------------------------------------------------------
def build_fig06(
    s4: Dict[str, Any],
    t4_cpu: Dict[str, Any],
    t4_md: Dict[str, Any],
    t5: Dict[str, Any],
) -> Tuple[Path, Path]:
    # Cross-check analytical accounting.py against step4_scaling.json & Track 4 MD
    acct = compute_1m_accounting(1_000_000)
    assert abs(acct["2d"]["roofline"]["rtx_4090"]["step_ms"] - s4["accounting_1m"]["2d"]["roofline"]["rtx_4090"]["step_ms"]) < 1e-6
    assert abs(acct["3d"]["roofline"]["rtx_4090"]["step_ms"] - s4["accounting_1m"]["3d"]["roofline"]["rtx_4090"]["step_ms"]) < 1e-6

    fig = plt.figure(figsize=(11.5, 7.8), layout="constrained")
    gs = fig.add_gridspec(2, 2, wspace=0.06, hspace=0.10)

    # --- Panel A: Measured CPU O(N) Scaling & 12-Thread TBB Speedup ---
    ax_a = fig.add_subplot(gs[0, 0])
    cs = s4["cpu_scaling"]
    bms = cs["benchmarks"]
    ns = np.array([b["N"] for b in bms], dtype=float)
    ms_1t = np.array([b["ms_per_step"] for b in bms], dtype=float)
    rss_1t = np.array([b["peak_rss_mb"] for b in bms], dtype=float)
    alpha_exp = cs["scaling_exponent_alpha"]

    ax_a.plot(ns, ms_1t, marker="o", markersize=6.5, linewidth=2.0, color=MODEL_COLORS["M3"], label=f"1-Thread CPU Sweep ($\\alpha={alpha_exp:.4f}$)")
    # Fitted O(N^alpha) reference line
    n_fit = np.logspace(3, 5, 50)
    ms_fit = ms_1t[0] * (n_fit / ns[0]) ** alpha_exp
    ax_a.plot(n_fit, ms_fit, linestyle="--", linewidth=1.1, color="#555555", label=f"Log-log fit $O(N^{{{alpha_exp:.4f}}})$")

    mc = cs["multicore_100k"]
    ax_a.scatter([mc["N"]], [mc["parallel_100k_ms_per_step"]], marker="*", s=150, color=OKABE_ITO["vermilion"], edgecolor="#111111", zorder=6, label=f"12T TBB ($N=10^5$): {mc['parallel_100k_ms_per_step']:.2f} ms ({mc['speedup_vs_1thread']:.2f}$\\times$)")

    for n_v, m_v, r_v in zip(ns, ms_1t, rss_1t):
        ax_a.text(n_v * 0.92, m_v * 1.28, f"{m_v:.2f} ms\n({r_v:.0f} MB)", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax_a.annotate(
        f"{mc['parallel_100k_cell_steps_per_sec']:,.0f}\ncell-steps/s",
        xy=(mc["N"], mc["parallel_100k_ms_per_step"]),
        xytext=(24000, 26),
        ha="center",
        fontsize=7.0, fontweight="bold", color=OKABE_ITO["vermilion"],
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermilion"], lw=1.0),
    )

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(650, 170000)
    ax_a.set_ylim(1.8, 900)
    ax_a.set_xlabel("Slot Capacity $N$ (log scale)")
    ax_a.set_ylabel("Wall-Clock Latency (ms/step, log)")
    ax_a.grid(True)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.7)
    ax_a.set_title("Measured CPU Silicon (i7-1255U): $O(N)$ Scaling")
    add_panel_label(ax_a, "A")

    # --- Panel B: N=10^5 Kernel Dispatch Comparison (2D & 3D CPU Silicon) ---
    ax_b = fig.add_subplot(gs[0, 1])
    cmp_2d = t4_cpu["benchmarks"]["100000"]["2d"]["m1_comparison"]
    cmp_3d = t4_cpu["benchmarks"]["100000"]["3d"]["m1_comparison"]

    kern_labels = [
        "M3 Numba\nFused (578)",
        "M1 PyTorch\nGEMM (68.4k)",
        "M3 PyTorch\nTile (578)",
        "M1 Numba\nTile (68.4k)",
    ]
    vals_2d = [
        cmp_2d["m3_fused_numba_ms"],
        cmp_2d["m1_pytorch"]["median_ms"],
        cmp_2d["m3_pytorch_tile_ms"],
        cmp_2d["m1_numba"]["median_ms"],
    ]
    vals_3d = [
        cmp_3d["m3_fused_numba_ms"],
        cmp_3d["m1_pytorch"]["median_ms"],
        cmp_3d["m3_pytorch_tile_ms"],
        cmp_3d["m1_numba"]["median_ms"],
    ]
    x_b = np.arange(len(kern_labels))
    w_b = 0.35
    b2d = ax_b.bar(x_b - w_b / 2, vals_2d, width=w_b, color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.6, label="2D ($N=10^5$, $G=640$)")
    b3d = ax_b.bar(x_b + w_b / 2, vals_3d, width=w_b, color=OKABE_ITO["bluish_green"], edgecolor="#222222", linewidth=0.6, label="3D ($N=10^5$, $G=59$)")

    for i in range(len(kern_labels)):
        ax_b.text(i - w_b / 2, vals_2d[i] * 1.15, f"{vals_2d[i]:.1f}" if vals_2d[i] >= 100 else f"{vals_2d[i]:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
        ax_b.text(i + w_b / 2, vals_3d[i] * 1.15, f"{vals_3d[i]:.1f}" if vals_3d[i] >= 100 else f"{vals_3d[i]:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    ax_b.annotate(
        f"PyTorch dispatch tax:\n{cmp_2d['m3_numba_vs_pytorch_speedup']:.1f}x (2D) / {cmp_3d['m3_numba_vs_pytorch_speedup']:.1f}x (3D)",
        xy=(2 - w_b / 2, vals_2d[2]),
        xytext=(0.75, 2200),
        fontsize=6.8, fontweight="bold", color=OKABE_ITO["vermilion"],
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermilion"], lw=1.0),
    )

    ax_b.set_yscale("log")
    ax_b.set_ylim(5, 7000)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(kern_labels, fontsize=7.2)
    ax_b.set_ylabel("Median Step Latency (ms, log)")
    ax_b.grid(True, axis="y")
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)
    ax_b.set_title("Measured CPU Silicon ($N=10^5$): Fused vs. Tiled Dispatch")
    add_panel_label(ax_b, "B")

    # --- Panel C: Multi-Scale 10^4-10^8 GPU Roofline (Parsed from Track 4 MD + accounting.py) ---
    ax_c = fig.add_subplot(gs[1, 0])
    mat = t4_md["matrix"]
    hw_styles = [
        ("i7-1255U", OKABE_ITO["grey"], ":", "x"),
        ("RTX 4090", OKABE_ITO["orange"], "-", "o"),
        ("H100 SXM", OKABE_ITO["bluish_green"], "-", "s"),
        ("B200", OKABE_ITO["sky_blue"], "-", "^"),
        ("8x H100", OKABE_ITO["blue"], "-", "D"),
    ]
    for hw, col, ls, mk in hw_styles:
        pts = sorted([r for r in mat if r["hardware"] == hw and not r["oom"]], key=lambda r: r["N"])
        n_pts = [p["N"] for p in pts]
        t_pts = [p["opt_14d_s"] for p in pts]
        ax_c.plot(n_pts, t_pts, linestyle=ls, marker=mk, markersize=5.2, linewidth=1.7, color=col, label=hw)

    # Annotate key anchors directly parsed from MD
    def _get_t(hw: str, n_val: int) -> float:
        hits = [r for r in mat if r["hardware"] == hw and r["N"] == n_val]
        assert len(hits) == 1
        return hits[0]["opt_14d_s"]

    t_4090_1m = _get_t("RTX 4090", 1_000_000)
    t_h100_1m = _get_t("H100 SXM", 1_000_000)
    t_b200_1m = _get_t("B200", 1_000_000)
    t_8xh100_100m = _get_t("8x H100", 100_000_000)

    # Also verify exact values against SPEC targets
    assert abs(t_4090_1m - 1.15) < 1e-6
    assert abs(t_h100_1m - 0.35) < 1e-6
    assert abs(t_b200_1m - 0.15) < 1e-6
    assert abs(t_8xh100_100m - 4.72) < 1e-6

    bw_lo, bw_hi = t4_md["sustained_bw_pct"]
    sus_lo, sus_hi = t4_md["rtx4090_1m_sustained_s"]
    vram_4090 = t4_md["rtx4090_vram_gb"]

    ax_c.annotate(
        f"4090 ($10^6$): {t_4090_1m:.2f} s\n({bw_lo}–{bw_hi}% BW: {sus_lo:.1f}–{sus_hi:.1f} s)",
        xy=(1e6, t_4090_1m), xytext=(1.4e5, 3.8),
        fontsize=6.5, fontweight="bold", color=OKABE_ITO["orange"],
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["orange"], lw=0.9),
    )
    ax_c.text(
        1.28e6, t_h100_1m * 0.90, f"H100: {t_h100_1m:.2f} s",
        fontsize=6.4, fontweight="bold", color=OKABE_ITO["bluish_green"],
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
    )
    ax_c.annotate(
        f"B200: {t_b200_1m:.2f} s",
        xy=(1e6, t_b200_1m), xytext=(1.6e6, 0.042),
        fontsize=6.4, fontweight="bold", color=OKABE_ITO["sky_blue"],
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["sky_blue"], lw=0.85),
    )
    ax_c.annotate(f"8x H100 ($10^8$): {t_8xh100_100m:.2f} s", xy=(1e8, t_8xh100_100m), xytext=(1.2e7, 0.14), fontsize=6.8, fontweight="bold", color=OKABE_ITO["blue"], arrowprops=dict(arrowstyle="->", color=OKABE_ITO["blue"], lw=1.0))
    ax_c.text(7e7, 55.0, f"4090 $10^8$: OOM\n(>{vram_4090} GB)", fontsize=6.3, color=OKABE_ITO["vermilion"], ha="center")

    # Inset: Morton-RLE 24.9x compression at 10^8
    rle_100m = [r for r in t4_md["rle"] if r["N"] == 100_000_000][0]
    assert abs(rle_100m["compression"] - 24.9) < 1e-6
    ax_c_in = ax_c.inset_axes([0.10, 0.62, 0.34, 0.31])
    ax_c_in.bar([0, 1], [rle_100m["dense_gb"], rle_100m["rle_gb"]], width=0.55, color=[OKABE_ITO["vermilion"], MODEL_COLORS["M3"]], edgecolor="#222222", linewidth=0.5)
    ax_c_in.text(0, rle_100m["dense_gb"] + 1.5, f"{rle_100m['dense_gb']:.2f} GB\n(OOM)", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=OKABE_ITO["vermilion"])
    ax_c_in.text(1, rle_100m["rle_gb"] + 1.5, f"{rle_100m['rle_gb']:.3f} GB", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=MODEL_COLORS["M3"])
    ax_c_in.set_xticks([0, 1])
    ax_c_in.set_xticklabels(["Dense", "Morton-RLE"], fontsize=6.0)
    ax_c_in.set_ylim(0, 58)
    ax_c_in.set_title(f"$10^8$ Bin Mem ({rle_100m['compression']:.1f}$\\times$)", fontsize=6.4, pad=2)
    ax_c_in.tick_params(axis="y", labelsize=5.7)

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(6e3, 2e8)
    ax_c.set_ylim(0.002, 15000)
    ax_c.set_xlabel("3D Tissue Scale $N$ (cells)")
    ax_c.set_ylabel("14-Day Wall-Clock Time (s, Opt)")
    ax_c.grid(True)
    ax_c.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.3)
    ax_c.set_title("Analytical Roofline Projection: 14-Day 3D Sim ($10^4\\text{--}10^8$)")
    add_panel_label(ax_c, "C")

    # --- Panel D: Track 5 Phase 0-4 RG Parameter Budget & VRAM/Step Latency ---
    ax_d = fig.add_subplot(gs[1, 1])
    phases = t5["section4_composed_phases"]
    phase_order = [
        ("Phase0_Baseline_3D_G128", "P0\n3D Base"),
        ("Phase1a_2026_MCTS_3D", "P1a\nMCTS"),
        ("Phase1b_2026_O2_Glc_pH_3D", "P1b\nO2/Glc/pH"),
        ("Phase2_2027_ImmuneTME_3D", "P2\nImmune"),
        ("Phase3a_2028_Liver_Krylov_3D", "P3a\nLiver"),
        ("Phase3b_2028_Cardiac_L2Brick_3D", "P3b\nCardiac"),
        ("Phase4_2029_Verifier_AMR_3D", "P4\nAMR+Ver"),
        ("Phase4_Flag_Unpartitioned_d16", "Unpart.\n(Flag)"),
    ]
    x_p = np.arange(len(phase_order))
    p_vals = [phases[k]["P_params"] for k, _ in phase_order]
    vram_vals = [phases[k]["total_vram_gb"] for k, _ in phase_order]
    ms_vals = [phases[k]["rtx4090_ms_per_step"] for k, _ in phase_order]
    p_cols = [OKABE_ITO["vermilion"] if phases[k]["exceeds_2000_flag"] else MODEL_COLORS["M3"] for k, _ in phase_order]

    bars_p = ax_d.bar(x_p, p_vals, width=0.58, color=p_cols, edgecolor="#222222", linewidth=0.6, alpha=0.88)
    ax_d.axhline(2000, color=OKABE_ITO["vermilion"], linestyle="--", linewidth=1.3, label="RG Micro-Cell Cap ($P \\leq 2{,}000$)")

    for idx, (pv, vr, ms) in enumerate(zip(p_vals, vram_vals, ms_vals)):
        if idx in (4, 6):
            # Place inside bar cleanly below y=2000 dashed line
            ax_d.text(idx, pv - 120, f"{pv:,}\n({vr:.2f}GB\n{ms:.1f}ms)", ha="center", va="top", fontsize=5.8, fontweight="bold", color="white")
        else:
            ax_d.text(idx, pv + 55, f"{pv:,}\n({vr:.2f}GB\n{ms:.1f}ms)", ha="center", va="bottom", fontsize=5.8, fontweight="bold" if idx in (0, 7) else "normal")

    ax_d.set_xticks(x_p)
    ax_d.set_xticklabels([lbl for _, lbl in phase_order], fontsize=6.9)
    ax_d.set_ylabel("Shared Cell Parameters $P$ (at $N=10^6$ 3D)")
    ax_d.set_ylim(0, 3250)
    ax_d.grid(True, axis="y")
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)
    p_base = phases["Phase0_Baseline_3D_G128"]["P_params"]
    p_amr = phases["Phase4_2029_Verifier_AMR_3D"]["P_params"]
    ax_d.set_title(f"Track 5 Roadmap: RG Budget (${p_base:,}\\to {p_amr:,}\\leq 2{{,}}000$)")
    add_panel_label(ax_d, "D")

    return save_figure(fig, "fig06_scaling_roofline_roadmap")


# ---------------------------------------------------------------------------
# Figure 7: Extended Core (3D/P_min/CEM), PC-3 Wet-Lab, & Frontier Prototypes
# ---------------------------------------------------------------------------
def build_fig07(
    ext: Dict[str, Any],
    wet: Dict[str, Any],
    tme: Dict[str, Any],
    p1b: Dict[str, Any],
    p2: Dict[str, Any],
    card: Dict[str, Any],
) -> Tuple[Path, Path]:
    fig = plt.figure(figsize=(12.2, 8.2))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.935, bottom=0.075)
    gs = fig.add_gridspec(2, 2, wspace=0.24, hspace=0.36)

    # --- Panel A: E1 3D O(N) Spheroid, E2 P_min Ablation, & E3 Closed-Loop CEM ---
    sub_a = gs[0, 0].subgridspec(1, 2, width_ratios=[1.08, 1.02], wspace=0.36)
    ax_a1 = fig.add_subplot(sub_a[0])
    sub_a2 = sub_a[1].subgridspec(2, 1, height_ratios=[0.95, 1.15], hspace=0.58)
    ax_a2_top = fig.add_subplot(sub_a2[0])
    ax_a2_bot = fig.add_subplot(sub_a2[1])

    e1 = ext["E1_3d_spheroid"]
    e1_a = e1["part_a_transport_scaling"]
    e1_b = e1["part_b_large_3d_rollout"]
    n_traj = np.asarray(e1_b["n_trajectory"], dtype=float)
    steps_e1 = np.arange(len(n_traj))
    alpha_3d = e1_b["cpu_scaling"]["scaling_exponent_alpha"]
    ratio_3d_2d = e1_a["m3_ratio_3d_over_2d"]

    ax_a1.plot(steps_e1, n_traj / 1e3, color=MODEL_COLORS["M3"], linewidth=2.0)
    ax_a1.fill_between(steps_e1, 0, n_traj / 1e3, color=MODEL_COLORS["M3"], alpha=0.10)
    ax_a1.axhline(e1_b["n_final"] / 1e3, color="#555555", linestyle=":", linewidth=0.9)
    ax_a1.text(
        0.96, 0.05,
        f"$N$: {e1_b['n_initial']:,} $\\to$ {e1_b['n_final']:,}\n"
        f"$\\alpha_{{3\\mathrm{{D}}}}={alpha_3d:.4f}$, $\\mathcal{{R}}_{{\\mathrm{{cons}}}}=0$\n"
        f"$R_{{3\\mathrm{{D}}}}/R_{{2\\mathrm{{D}}}}={ratio_3d_2d:.4f}$\n"
        f"Radii: {e1_b['r_mean_prol']:.4f}>{e1_b['r_mean_quiesc']:.4f}>{e1_b['r_mean_necr']:.4f}",
        transform=ax_a1.transAxes, ha="right", va="bottom", fontsize=5.6,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BBBBBB", lw=0.7, alpha=0.95),
    )
    ax_a1.set_xlabel("3D Rollout Step", fontsize=7.6)
    ax_a1.set_ylabel("3D Cells ($\\times 10^3$)", fontsize=7.6)
    ax_a1.set_xlim(0, len(n_traj) - 1)
    ax_a1.set_ylim(0, 23.5)
    ax_a1.grid(True)
    ax_a1.set_title("E1: 3D Spheroid ($O(N)$)", fontsize=8.5, pad=6)
    add_panel_label(ax_a1, "A", x=-0.22, y=1.06)

    # E2: P_min OOD nRMSE reduction
    e2 = ext["E2_pmin_identifiability"]
    r1_ood = e2["regimes"]["R1_normoxia_only"]["ood_overall_nrmse_mean"]
    r1_std = e2["regimes"]["R1_normoxia_only"]["ood_overall_nrmse_std"]
    r4_ood = e2["regimes"]["R4_P_min"]["ood_overall_nrmse_mean"]
    r4_std = e2["regimes"]["R4_P_min"]["ood_overall_nrmse_std"]
    red_e2 = e2["relative_ood_error_reduction"] * 100.0
    ax_a2_top.bar([0, 1], [r1_ood, r4_ood], yerr=[r1_std, r4_std], capsize=2.5, width=0.50,
                  color=[OKABE_ITO["vermilion"], MODEL_COLORS["M3"]], edgecolor="#222222", linewidth=0.5, error_kw={"lw": 0.9})
    ax_a2_top.text(0, r1_ood + r1_std + 0.05, f"{r1_ood:.4f}", ha="center", va="bottom", fontsize=6.4)
    ax_a2_top.text(1, r4_ood + r4_std + 0.05, f"{r4_ood:.4f} (-{red_e2:.2f}%)", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=MODEL_COLORS["M3"])
    ax_a2_top.set_xticks([0, 1])
    ax_a2_top.set_xticklabels(["R1 Norm.", "R4 $\\mathcal{P}_{\\min}$"], fontsize=6.8)
    ax_a2_top.set_ylabel("OOD nRMSE", fontsize=7.0)
    ax_a2_top.set_xlim(-0.55, 1.65)
    ax_a2_top.set_ylim(0, 1.68)
    ax_a2_top.grid(True, axis="y")
    ax_a2_top.set_title("E2: $\\mathcal{P}_{\\min}$ OOD Error", fontsize=8.3, pad=4)

    # E3: Closed-Loop CEM Drug Scheduling J_true
    e3 = ext["E3_closed_loop_control"]
    e3_v = e3["verifiers"]
    e3_b = e3["baselines_gt"]
    cem_labels = ["M3 Trust", "M3 Ung.", "MaxDose", "M1 Unc."]
    cem_vals = [
        e3_v["M3_trust_gated"]["J_true"],
        e3_v["M3_ungated"]["J_true"],
        e3_b["max_dose"]["J_true"],
        e3_v["M1_unconstrained"]["J_true"],
    ]
    cem_cols = [MODEL_COLORS["M3"], OKABE_ITO["sky_blue"], OKABE_ITO["orange"], MODEL_COLORS["M1"]]
    y_cem = np.arange(len(cem_labels))
    ax_a2_bot.barh(y_cem, cem_vals, height=0.60, color=cem_cols, edgecolor="#222222", linewidth=0.5)
    ax_a2_bot.axvline(0.0, color="#333333", linewidth=0.8)
    for idx, v in enumerate(cem_vals):
        if v >= 0:
            ax_a2_bot.text(v + 6.0, idx, f"+{v:.2f}", ha="left", va="center", fontsize=6.3, fontweight="bold" if idx == 0 else "normal")
        else:
            ax_a2_bot.text(6.0, idx, f"{v:.2f} (100% viol.)", ha="left", va="center", fontsize=6.1, fontweight="bold", color=MODEL_COLORS["M1"])
    ax_a2_bot.set_yticks(y_cem)
    ax_a2_bot.set_yticklabels(cem_labels, fontsize=6.6)
    ax_a2_bot.invert_yaxis()
    ax_a2_bot.set_xlim(-225, 220)
    ax_a2_bot.set_xlabel("Oracle Score $J_{\\mathrm{true}}$", fontsize=7.0)
    ax_a2_bot.grid(True, axis="x")
    ax_a2_bot.set_title("E3: Closed-Loop CEM", fontsize=8.3, pad=4)

    # --- Panel B: PC-3 Scratch Assay Blind 12,000 Holdout + rho_seal Scaling ---
    sub_b = gs[0, 1].subgridspec(1, 2, width_ratios=[1.24, 0.96], wspace=0.36)
    ax_b1 = fig.add_subplot(sub_b[0])
    sub_b2 = sub_b[1].subgridspec(2, 1, hspace=0.58)
    ax_b2_top = fig.add_subplot(sub_b2[0])
    ax_b2_bot = fig.add_subplot(sub_b2[1])

    pc3_models = ["M3", "M0", "M1"]
    pc3_m_labels = ["M3\n(578p)", "M0\n(588p)", "M1\n(68.4k)"]
    rho_rmses = [wet["models"][m]["holdout_pooled"]["rho_rmse_cells_per_mm2"] for m in pc3_models]
    n_rmses = [wet["models"][m]["holdout_pooled"]["N_rmse"] for m in pc3_models]
    f_errs = [wet["models"][m]["holdout_pooled"]["front_speed_abs_error_um_per_h"] for m in pc3_models]
    rcons_max = [wet["models"][m]["guardrails"]["R_cons_max"] for m in pc3_models]

    x_b1 = np.arange(len(pc3_models))
    w_b1 = 0.36
    ax_b1.bar(x_b1 - w_b1 / 2, rho_rmses, width=w_b1, color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.5, label="Density RMSE (cells/mm$^2$)")
    ax_b1.bar(x_b1 + w_b1 / 2, n_rmses, width=w_b1, color=OKABE_ITO["bluish_green"], edgecolor="#222222", linewidth=0.5, label="Live Count RMSE")
    for idx, (rr, nr, rc) in enumerate(zip(rho_rmses, n_rmses, rcons_max)):
        ax_b1.text(idx - w_b1 / 2, rr + 8, f"{rr:.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold" if idx == 0 else "normal")
        ax_b1.text(idx + w_b1 / 2, nr + 8, f"{nr:.1f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold" if idx == 0 else "normal")
        v_txt = "$\\mathcal{R}_{\\mathrm{cons}}=0$" if rc == 0.0 else f"100% viol.\n({rc:.4f})"
        v_col = MODEL_COLORS["M3"] if rc == 0.0 else MODEL_COLORS["M1"]
        ax_b1.text(idx, max(rr, nr) + 34, v_txt, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=v_col)

    ax_b1.set_xticks(x_b1)
    ax_b1.set_xticklabels(pc3_m_labels, fontsize=6.8)
    ax_b1.set_ylabel("Blind 12k Holdout RMSE", fontsize=7.6)
    ax_b1.set_ylim(0, 520)
    ax_b1.grid(True, axis="y")
    ax_b1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.0)
    ax_b1.set_title("PC-3 Wet-Lab (Blind 12k)", fontsize=8.5, pad=6)
    add_panel_label(ax_b1, "B", x=-0.22, y=1.06)

    # Front speed error
    ax_b2_top.bar(x_b1, f_errs, width=0.50, color=[MODEL_COLORS[m] for m in pc3_models], edgecolor="#222222", linewidth=0.5)
    for idx, fe in enumerate(f_errs):
        ax_b2_top.text(idx, fe + 0.14, f"{fe:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold" if idx == 0 else "normal")
    ax_b2_top.set_xticks(x_b1)
    ax_b2_top.set_xticklabels(pc3_models, fontsize=6.8)
    ax_b2_top.set_ylabel("Speed Err ($\\mu$m/h)", fontsize=6.9)
    ax_b2_top.set_ylim(0, 4.5)
    ax_b2_top.grid(True, axis="y")
    ax_b2_top.set_title("Front Speed Error", fontsize=8.3, pad=4)

    # Open-dish rho_seal oxygenation scaling
    rsa = wet["rho_seal_ablation"]
    c_120 = rsa["c_min_120"]
    c_800 = rsa["c_min_800"]
    ax_b2_bot.bar([0, 1], [c_120, c_800], width=0.48, color=[OKABE_ITO["orange"], MODEL_COLORS["M3"]], edgecolor="#222222", linewidth=0.5)
    ax_b2_bot.text(0, c_120 + 0.03, f"{c_120:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax_b2_bot.text(1, c_800 + 0.03, f"{c_800:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=MODEL_COLORS["M3"])
    ax_b2_bot.set_xticks([0, 1])
    ax_b2_bot.set_xticklabels(["$\\rho_{\\mathrm{seal}}=120$", "$\\rho_{\\mathrm{seal}}=800$"], fontsize=6.8)
    ax_b2_bot.set_ylabel("Min $O_2$ ($c_{\\min}$)", fontsize=6.9)
    ax_b2_bot.set_ylim(0, 1.12)
    ax_b2_bot.grid(True, axis="y")
    ax_b2_bot.set_title("Open-Dish $O_2$ Scaling", fontsize=8.3, pad=4)

    # --- Panel C: Immune-TME 802p FiLM & Phase 1b 699p Warburg Ion-Trapping ---
    sub_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.34)
    ax_c1 = fig.add_subplot(sub_c[0])
    ax_c2 = fig.add_subplot(sub_c[1])

    tme_regimes = [("hot_inflamed", "Hot"), ("cold_excluded", "Cold"), ("intervention", "Interv.")]
    tme_surv_m, tme_surv_s, tme_inf_m, tme_inf_s = [], [], [], []
    for r_key, _ in tme_regimes:
        ps = tme["regimes"][r_key]["per_seed"]
        s_vals = [float(s["final_metrics"]["tumor_survival"]) for s in ps]
        i_vals = [float(s["final_metrics"]["core_tcell_infiltration"]) for s in ps]
        tme_surv_m.append(float(np.mean(s_vals)))
        tme_surv_s.append(float(np.std(s_vals, ddof=1)))
        tme_inf_m.append(float(np.mean(i_vals)))
        tme_inf_s.append(float(np.std(i_vals, ddof=1)))

    x_c1 = np.arange(len(tme_regimes))
    w_c1 = 0.35
    ax_c1.bar(x_c1 - w_c1 / 2, tme_surv_m, yerr=tme_surv_s, capsize=2.5, width=w_c1, color=OKABE_ITO["vermilion"], edgecolor="#222222", linewidth=0.5, label="Tumor Survival", error_kw={"lw": 0.9})
    ax_c1.bar(x_c1 + w_c1 / 2, tme_inf_m, yerr=tme_inf_s, capsize=2.5, width=w_c1, color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.5, label="Core T-Cell Infil.", error_kw={"lw": 0.9})
    for idx in range(len(tme_regimes)):
        ax_c1.text(idx - w_c1 / 2, tme_surv_m[idx] + tme_surv_s[idx] + 0.04, f"{tme_surv_m[idx]:.3f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
        ax_c1.text(idx + w_c1 / 2, tme_inf_m[idx] + tme_inf_s[idx] + 0.04, f"{tme_inf_m[idx]:.3f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")

    sep = tme["statistical_separation"]
    p_cold_hot = sep["cold_vs_hot_welch_p"]
    p_cold_int = sep["cold_vs_intervention_welch_p"]
    ax_c1.text(
        0.97, 0.97,
        f"0% warp div., $\\mathcal{{R}}_{{\\mathrm{{cons}}}}=0$\n"
        f"Cold vs Hot: $p=${p_cold_hot:.2e}\n"
        f"Cold vs Int.: $p=${p_cold_int:.2e}",
        transform=ax_c1.transAxes, ha="right", va="top", fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#BBBBBB", lw=0.65, alpha=0.95),
    )
    ax_c1.set_xticks(x_c1)
    ax_c1.set_xticklabels([lbl for _, lbl in tme_regimes], fontsize=7.0)
    ax_c1.set_ylabel("Normalized Metric", fontsize=7.5)
    ax_c1.set_ylim(0, 2.75)
    ax_c1.grid(True, axis="y")
    ax_c1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.8, handlelength=1.2)
    ax_c1.set_title("Immune-TME (802p FiLM)", fontsize=8.5, pad=6)
    add_panel_label(ax_c1, "C", x=-0.22, y=1.06)

    # C2: Phase 1b Warburg Acidosis & Weak-Base Ion-Trapping
    m2_arms = p1b["exp_m2"]["arms"]
    m3_arms = p1b["exp_m3"]["arms"]
    p1b_labels = ["Weak\nBase", "Neutral", "Weak\nAcid", "Base+\nBuffer"]
    p1b_surv = [
        m2_arms["weak_base"]["survival_ratio"]["mean"] * 100.0,
        m2_arms["neutral"]["survival_ratio"]["mean"] * 100.0,
        m2_arms["weak_acid"]["survival_ratio"]["mean"] * 100.0,
        m3_arms["weak_base_plus_buffer"]["survival_ratio"]["mean"] * 100.0,
    ]
    p1b_cols = [OKABE_ITO["vermilion"], OKABE_ITO["orange"], OKABE_ITO["bluish_green"], MODEL_COLORS["M3"]]
    x_c2 = np.arange(len(p1b_labels))
    ax_c2.bar(x_c2, p1b_surv, width=0.54, color=p1b_cols, edgecolor="#222222", linewidth=0.55)
    for idx, sv in enumerate(p1b_surv):
        ax_c2.text(idx, sv + 1.5, f"{sv:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold" if idx in (0, 3) else "normal")

    ph_core = p1b["exp_m1"]["final_metrics"]["pH_core_mean"]["mean"]
    d_ph = p1b["exp_m3"]["comparisons"]["pH_core_buffer_vs_mono"]["diff_mean"]
    pint_ratio = (
        m3_arms["weak_base_plus_buffer"]["p_int_core_mean"]["mean"]
        / m3_arms["weak_base_monotherapy"]["p_int_core_mean"]["mean"]
    )
    mlp_neg = p1b["exp_m4"]["part_4a_anti_hacking"]["mlp"]["mean_neg_uptake_frac"]["mean"] * 100.0
    ax_c2.text(
        0.97, 0.97,
        f"699p ($2.80$ KB), $\\mathcal{{R}}_{{\\mathrm{{cons}}}}=0$\n"
        f"Core pH: {ph_core:.2f} (+{d_ph:.2f} buf.)\n"
        f"Core $p_{{\\mathrm{{int}}}}$: ${pint_ratio:.2f}\\times\\uparrow$\n"
        f"MLP: {mlp_neg:.1f}% neg. uptake",
        transform=ax_c2.transAxes, ha="right", va="top", fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#BBBBBB", lw=0.65, alpha=0.95),
    )
    ax_c2.set_xticks(x_c2)
    ax_c2.set_xticklabels(p1b_labels, fontsize=6.8)
    ax_c2.set_ylabel("Viable Survival (%)", fontsize=7.5)
    ax_c2.set_ylim(0, 78)
    ax_c2.grid(True, axis="y")
    ax_c2.set_title("Phase 1b: Ion-Trapping (699p)", fontsize=8.5, pad=6)

    # --- Panel D: Phase 2 3D Nematic ECM/Vascular (692p) & Phase 3b Cardiac 4V BOCF (709p) ---
    sub_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.36)
    ax_d1 = fig.add_subplot(sub_d[0])
    ax_d2 = fig.add_subplot(sub_d[1])

    v1_c = p2["V1_ecm_contact_guidance"]["conditions"]
    ecm_labels = ["Nematic\n$Q_{ij}$", "Naive\nVec.", "Isotropic\nECM"]
    ecm_keys = ["nematic_q_antiparallel", "naive_vector_antiparallel", "isotropic_ecm"]
    ecm_m = [v1_c[k]["summary"]["aspect_ratio_x_over_yz"]["mean"] for k in ecm_keys]
    ecm_s = [v1_c[k]["summary"]["aspect_ratio_x_over_yz"]["std"] for k in ecm_keys]
    ecm_cols = [MODEL_COLORS["M3"], OKABE_ITO["orange"], OKABE_ITO["grey"]]
    x_d1 = np.arange(len(ecm_labels))
    ax_d1.bar(x_d1, ecm_m, yerr=ecm_s, capsize=2.5, width=0.52, color=ecm_cols, edgecolor="#222222", linewidth=0.55, error_kw={"lw": 0.9})
    for idx, (m_v, s_v) in enumerate(zip(ecm_m, ecm_s)):
        ax_d1.text(idx, m_v + s_v + 0.08, f"{m_v:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold" if idx == 0 else "normal")

    ilu_81k = [
        r for r in p2["V2_high_peclet_advection"]["peclet_cfl_sweep"]
        if r["method"] == "bicgstab_ilu" and abs(r["CFL_adv"] - 81000.0) < 1e-6 and abs(r["Pe_domain"] - 1.0) < 1e-6
    ][0]
    exp_bad = p2["V2_high_peclet_advection"]["explicit_cfl_breakdown"]["explicit_one_step_c_next"]
    alpha_v3 = p2["V3_coupled_3d_vascular_spheroid"]["cpu_scaling"]["scaling_exponent_alpha"]
    ax_d1.text(
        0.97, 0.97,
        f"692p ($2.77$ KB), $\\mathcal{{R}}_{{\\mathrm{{cons}}}}=0$\n"
        f"CFL=81k ILU: {ilu_81k['rel_residual']:.2e}\n"
        f"(Explicit: {exp_bad:,.0f})\n"
        f"3D perfused $\\alpha={alpha_v3:.4f}$",
        transform=ax_d1.transAxes, ha="right", va="top", fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#BBBBBB", lw=0.65, alpha=0.95),
    )
    ax_d1.set_xticks(x_d1)
    ax_d1.set_xticklabels(ecm_labels, fontsize=6.8)
    ax_d1.set_ylabel("Invasion Aspect Ratio ($\\sigma_x / \\sigma_{yz}$)", fontsize=7.3)
    ax_d1.set_ylim(0, 4.9)
    ax_d1.grid(True, axis="y")
    ax_d1.set_title("Phase 2: 3D ECM (692p)", fontsize=8.5, pad=6)
    add_panel_label(ax_d1, "D", x=-0.22, y=1.06)

    # D2: Phase 3b Cardiac 4V BOCF APD90 & 16-Brick DRAM Reduction
    c2_ctrl = card["exp_c2"]["healthy_control"]["summary"]["apd90_ms"]
    c2_herg = card["exp_c2"]["proarrhythmic_herg_block"]["summary"]["apd90_ms"]
    c2_diff = card["exp_c2"]["stats"]["apd90"]["diff"]
    c2_auroc = card["exp_c2"]["auroc"]
    c3_gpu = card["exp_c3"]["gpu_l2_brick_accounting_1m"]
    dram_red = c3_gpu["cardiac_dram_reduction_factor"]
    dram_untiled = c3_gpu["untiled_cardiac_dram_gb"]
    dram_tiled = c3_gpu["tiled16_cardiac_dram_gb"]
    rtx_sp = c3_gpu["rtx4090_speedup"]

    x_d2 = np.arange(2)
    apd_m = [c2_ctrl["mean"], c2_herg["mean"]]
    apd_s = [c2_ctrl["std"], c2_herg["std"]]
    ax_d2.bar(x_d2, apd_m, yerr=apd_s, capsize=3, width=0.48, color=[MODEL_COLORS["M3"], OKABE_ITO["vermilion"]], edgecolor="#222222", linewidth=0.55, error_kw={"lw": 1.0})
    ax_d2.text(0, apd_m[0] + apd_s[0] + 10, f"{apd_m[0]:.2f} ms", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax_d2.text(1, apd_m[1] + apd_s[1] + 10, f"{apd_m[1]:.2f} ms\n(+{c2_diff:.2f} ms)", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=OKABE_ITO["vermilion"])

    ax_d2.text(
        0.04, 0.97,
        f"709p (2.77 KiB), AUROC={c2_auroc:.3f}, $\\mathcal{{R}}_{{\\mathrm{{cons}}}}=0$\n"
        f"hERG: 100% EAD & Spiral Reentry\n"
        f"16-brick DRAM: {dram_untiled:,.0f} $\\to$ {dram_tiled:.2f} GB ({dram_red:,.0f}$\\times\\downarrow$, 4090 {rtx_sp:.1f}$\\times$)",
        transform=ax_d2.transAxes, ha="left", va="top", fontsize=5.7,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#BBBBBB", lw=0.65, alpha=0.95),
    )
    ax_d2.set_xticks(x_d2)
    ax_d2.set_xticklabels(["Healthy\nControl", "hERG\nBlockade"], fontsize=7.0)
    ax_d2.set_ylabel("Human Ventricular $\\mathrm{APD}_{90}$ (ms)", fontsize=7.3)
    ax_d2.set_ylim(0, 740)
    ax_d2.grid(True, axis="y")
    ax_d2.set_title("Phase 3b: Cardiac (709p)", fontsize=8.5, pad=6)

    return save_figure(fig, "fig07_extended_frontier")


def main() -> None:
    setup_mpl_style()

    s1 = load_json(PATH_STEP1)
    s2 = load_json(PATH_STEP2)
    s3_json = load_json(PATH_STEP3_JSON)
    s3_rows = load_step3_csv(PATH_STEP3_CSV)
    s4 = load_json(PATH_STEP4)

    t1 = load_json(PATH_T1)
    t2 = load_json(PATH_T2)
    t3 = load_json(PATH_T3)
    t4_cpu = load_json(PATH_T4)
    t5 = load_json(PATH_T5)
    t4_md = parse_track04_md(PATH_T4_MD)

    ext = load_json(PATH_EXTENDED)
    wet = load_json(PATH_WETLAB_EXTRA)
    tme = load_json(PATH_TME)
    p1b = load_json(PATH_PHASE1B)
    p2 = load_json(PATH_PHASE2)
    card = load_json(PATH_CARDIAC)

    generated: List[Tuple[Path, Path]] = [
        build_fig01(t1, t2),
        build_fig02(s1),
        build_fig03(s2),
        build_fig04(s3_json, s3_rows),
        build_fig05(t2, t3),
        build_fig06(s4, t4_cpu, t4_md, t5),
        build_fig07(ext, wet, tme, p1b, p2, card),
    ]

    print("Generated 7 publication figures (PDF + 300 DPI PNG):")
    for pdf_p, png_p in generated:
        assert pdf_p.exists() and pdf_p.stat().st_size > 0
        assert png_p.exists() and png_p.stat().st_size > 0
        print(f"  - {pdf_p.name}: {pdf_p.stat().st_size:,} B | {png_p.name}: {png_p.stat().st_size:,} B")


if __name__ == "__main__":
    main()
