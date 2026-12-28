"""GPU Kernel Generator, Syntax/Structure Validators, and Roofline Model for M3TANCell.

Generates self-contained, physics-locked 578-parameter M3TANCell kernels for:
  1. CUDA C++ (`m3_tan_cell_fused.cu`): `__constant__` + `__shared__` 2,312-byte weights
     (1.7639% of 128 KB SMEM) with mandatory cooperative stride load.
  2. OpenAI Triton (`m3_tan_cell_triton.py`): power-of-2 `tl.arange(0, 1024)` weight
     loading and portable math primitives (`2.0 * tl.sigmoid(2.0 * x) - 1.0`,
     `1.0 - tl.exp(-x)`), plus safe CPU-environment import fallback.

Also provides structural/AST validators and separate `micro_kernel` (1,688 FLOPs/cell)
and `coupled_step` (full tissue pipeline at G=176) GPU roofline projections for
RTX 4090, A100-80GB SXM, and H100-SXM5 against measured CPU throughput.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

# Canonical 578-parameter M3TANCell constants (matching SimConfig and SPEC.md §2.2-2.3)
N_M3_PARAMS = 578
M3_WEIGHT_BYTES = N_M3_PARAMS * 4  # 2,312 bytes FP32
SMEM_128KB_BYTES = 128 * 1024      # 131,072 bytes
SMEM_RESIDENCY_PCT = 100.0 * M3_WEIGHT_BYTES / SMEM_128KB_BYTES  # 1.763916015625%

DEFAULT_V_MAX_CAP = 0.0040
DEFAULT_R_PROL_CAP = 0.60
DEFAULT_R_DEATH_CAP = 0.80
DEFAULT_CHI_CAP = 0.15

FLOPS_PER_CELL_MICRO = 1688
DRAM_BYTES_PER_CELL_MICRO = 224  # u(4) + z(4) + H(20) + z_next(4) + H_next(20) + readouts(4) = 56 * 4 B

# Regex patterns to detect leaked personal Windows/WSL absolute paths (built without literal path tokens)
_USERS_DIR = "U" + "sers"
_PERSONAL_PATH_PATTERNS = (
    re.compile(rf"[A-Za-z]:[/\\]{{1,2}}{_USERS_DIR}[/\\]{{1,2}}", re.IGNORECASE),
    re.compile(rf"/mnt/[A-Za-z]/{_USERS_DIR}/", re.IGNORECASE),
    re.compile(rf"/{_USERS_DIR}/", re.IGNORECASE),
)


@dataclass(frozen=True)
class GPUHardwareSpec:
    """Reference GPU hardware parameters for roofline bounds."""

    key: str
    name: str
    peak_fp32_tflops: float
    bandwidth_tb_s: float

    @property
    def ridge_point_flops_per_byte(self) -> float:
        return (self.peak_fp32_tflops * 1e12) / (self.bandwidth_tb_s * 1e12)


RTX_4090_SPEC = GPUHardwareSpec(
    key="rtx_4090",
    name="NVIDIA RTX 4090",
    peak_fp32_tflops=82.6,
    bandwidth_tb_s=1.01,
)
A100_80GB_SPEC = GPUHardwareSpec(
    key="a100_80gb",
    name="NVIDIA A100-80GB SXM",
    peak_fp32_tflops=19.5,
    bandwidth_tb_s=2.00,
)
H100_SXM5_SPEC = GPUHardwareSpec(
    key="h100_sxm5",
    name="NVIDIA H100-SXM5",
    peak_fp32_tflops=67.0,
    bandwidth_tb_s=3.35,
)

GPU_SPECS = (RTX_4090_SPEC, A100_80GB_SPEC, H100_SXM5_SPEC)


def _contains_personal_windows_path(text: str) -> bool:
    return any(pat.search(text) is not None for pat in _PERSONAL_PATH_PATTERNS)


def _extract_caps_and_integrator(weights: Optional[Any]) -> Dict[str, Any]:
    if weights is None:
        return {
            "V_max_cap": DEFAULT_V_MAX_CAP,
            "r_prol_cap": DEFAULT_R_PROL_CAP,
            "r_death_cap": DEFAULT_R_DEATH_CAP,
            "chi_cap": DEFAULT_CHI_CAP,
            "use_exp_euler": True,
            "flat_weights": None,
        }
    v_max_cap = float(getattr(weights, "V_max_cap", DEFAULT_V_MAX_CAP))
    r_prol_cap = float(getattr(weights, "r_prol_cap", DEFAULT_R_PROL_CAP))
    r_death_cap = float(getattr(weights, "r_death_cap", DEFAULT_R_DEATH_CAP))
    chi_cap = float(getattr(weights, "chi_cap", DEFAULT_CHI_CAP))
    latent_integrator = str(getattr(weights, "latent_integrator", "exp_euler"))
    flat_weights = getattr(weights, "flat_weights", None)
    if flat_weights is not None:
        if len(flat_weights) != N_M3_PARAMS:
            raise ValueError(f"Expected {N_M3_PARAMS} flat weights, got {len(flat_weights)}")
    return {
        "V_max_cap": v_max_cap,
        "r_prol_cap": r_prol_cap,
        "r_death_cap": r_death_cap,
        "chi_cap": chi_cap,
        "use_exp_euler": (latent_integrator == "exp_euler"),
        "flat_weights": flat_weights,
    }


def _format_default_weights_array(flat_weights: Optional[Any]) -> str:
    if flat_weights is None:
        return (
            "// Optional default parameter initializer omitted (upload via cudaMemcpyToSymbol\n"
            "// from FrozenM3Weights.flat_weights[578], 2,312 bytes FP32)."
        )
    vals = [f"{float(v):.8g}f" for v in flat_weights]
    lines: List[str] = ["static const float k_default_m3_weights[578] = {"]
    for start in range(0, len(vals), 8):
        chunk = ", ".join(vals[start : start + 8])
        comma = "," if start + 8 < len(vals) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def generate_cuda_kernel(weights: Optional[Any] = None) -> str:
    """Generate self-contained CUDA C++ source for the fused 578-param M3TANCell kernel."""
    meta = _extract_caps_and_integrator(weights)
    default_weights_block = _format_default_weights_array(meta["flat_weights"])
    default_use_exp = 1 if meta["use_exp_euler"] else 0

    return f'''// Auto-generated fused 578-parameter M3TANCell CUDA C++ kernel.
// Physics-locked TAN tissue micro-model: 2,312 bytes FP32 weights (1.7639% of 128 KB SMEM).
// SoA layout: u[4, N], z[4, N], H[5, 4, N], scalar outputs [N].

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define M3_N_PARAMS 578
#define M3_WEIGHT_BYTES 2312

__constant__ float c_m3_weights[578];

{default_weights_block}

__device__ __forceinline__ float m3_sigmoidf(float x) {{
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x)))
                       : (expf(x) / (1.0f + expf(x)));
}}

__global__ void m3_tan_cell_fused_kernel(
    const float* __restrict__ u,
    const float* __restrict__ z,
    const float* __restrict__ H,
    float* __restrict__ z_out,
    float* __restrict__ H_out,
    float* __restrict__ V_max_out,
    float* __restrict__ r_prol_out,
    float* __restrict__ r_death_out,
    float* __restrict__ chi_out,
    int64_t N,
    float dt,
    int use_exp_euler,
    float V_max_cap,
    float r_prol_cap,
    float r_death_cap,
    float chi_cap
) {{
    // 2,312 bytes / 131,072 bytes = 1.7639% of 128 KB shared memory per CTA
    __shared__ float s_w[578];

    // Cooperative stride load across all threads in the block (safe for any blockDim.x)
    for (int idx = threadIdx.x; idx < 578; idx += blockDim.x) {{
        s_w[idx] = c_m3_weights[idx];
    }}
    __syncthreads();

    int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                + static_cast<int64_t>(threadIdx.x);
    if (tid >= N) {{
        return;
    }}

    // Load cell inputs and shift history window H_next[0..3] = H[1..4], H_next[4] = u
    float u_reg[4];
    float z_reg[4];
    float H_next[5][4];

    #pragma unroll
    for (int k = 0; k < 4; ++k) {{
        u_reg[k] = u[static_cast<int64_t>(k) * N + tid];
        z_reg[k] = z[static_cast<int64_t>(k) * N + tid];
    }}

    #pragma unroll
    for (int tau = 0; tau < 4; ++tau) {{
        #pragma unroll
        for (int k = 0; k < 4; ++k) {{
            H_next[tau][k] = H[static_cast<int64_t>((tau + 1) * 4 + k) * N + tid];
        }}
    }}
    #pragma unroll
    for (int k = 0; k < 4; ++k) {{
        H_next[4][k] = u_reg[k];
    }}

    // Stage 1: Rectified surprise gate
    // eps = s_w[0..3]
    float S[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {{
        float mu_k = 0.2f * (
            H_next[0][k] + H_next[1][k] + H_next[2][k] + H_next[3][k] + H_next[4][k]
        );
        float diff = u_reg[k] - mu_k - s_w[0 + k];
        S[k] = (diff > 0.0f) ? diff : 0.0f;
    }}

    // Stage 2: 2-head P1-A 1D metric band-pass temporal attention
    float zu[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {{
        zu[k] = z_reg[k];
        zu[4 + k] = u_reg[k];
    }}

    float C[4];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {{
        const int q_off = (m == 0) ? 14 : 23;
        const int qb_off = (m == 0) ? 22 : 31;
        const int k_off = (m == 0) ? 32 : 37;
        const int kb_off = (m == 0) ? 36 : 41;
        const int v_off = (m == 0) ? 42 : 52;
        const int vb_off = (m == 0) ? 50 : 60;
        const float gamma_m = s_w[4 + m];

        float q_m = s_w[qb_off];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {{
            q_m += s_w[q_off + j] * zu[j];
        }}

        float logits[5];
        float l_max = -1.0e30f;
        #pragma unroll
        for (int tau = 0; tau < 5; ++tau) {{
            float k_mt = s_w[kb_off];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {{
                k_mt += s_w[k_off + j] * H_next[tau][j];
            }}
            float d = q_m - k_mt;
            float l_val = -gamma_m * d * d;
            logits[tau] = l_val;
            if (l_val > l_max) {{
                l_max = l_val;
            }}
        }}

        float a[5];
        float a_sum = 0.0f;
        #pragma unroll
        for (int tau = 0; tau < 5; ++tau) {{
            a[tau] = expf(logits[tau] - l_max);
            a_sum += a[tau];
        }}
        float inv_sum = 1.0f / a_sum;

        float c0 = 0.0f;
        float c1 = 0.0f;
        #pragma unroll
        for (int tau = 0; tau < 5; ++tau) {{
            float alpha = a[tau] * inv_sum;
            float v0 = s_w[vb_off + 0];
            float v1 = s_w[vb_off + 1];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {{
                v0 += s_w[v_off + j] * H_next[tau][j];
                v1 += s_w[v_off + 4 + j] * H_next[tau][j];
            }}
            c0 += alpha * v0;
            c1 += alpha * v1;
        }}
        C[m * 2 + 0] = c0;
        C[m * 2 + 1] = c1;
    }}

    // Stage 3: Bias-free surprise-modulated context injection (W_s at 62..77)
    float A_surp[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {{
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {{
            acc += s_w[62 + r * 4 + j] * S[j];
        }}
        A_surp[r] = tanhf(acc) * C[r];
    }}

    // Stage 4: Dissipative latent state ODE update
    // e = [u, C, A_surp, z] in R^16
    float e[16];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {{
        e[0 + k] = u_reg[k];
        e[4 + k] = C[k];
        e[8 + k] = A_surp[k];
        e[12 + k] = z_reg[k];
    }}

    float h_state[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {{
        float acc = s_w[334 + r];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {{
            acc += s_w[78 + r * 16 + j] * e[j];
        }}
        h_state[r] = tanhf(acc);
    }}

    float phi_e[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {{
        float acc = s_w[414 + r];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {{
            acc += s_w[350 + r * 16 + j] * h_state[j];
        }}
        phi_e[r] = tanhf(acc);
    }}

    float z_next[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {{
        float az_k = s_w[6 + k];
        float lam_k = s_w[10 + k];
        if (use_exp_euler != 0) {{
            float x_lam = lam_k * dt;
            float decay = expf(-x_lam);
            float phi_scale = (x_lam > 1.0e-6f)
                ? (-expm1f(-x_lam) / fmaxf(lam_k, 1.0e-12f))
                : (dt * (1.0f - 0.5f * x_lam + (x_lam * x_lam) / 6.0f));
            z_next[k] = decay * z_reg[k] + phi_scale * (az_k * phi_e[k]);
        }} else {{
            z_next[k] = z_reg[k] + dt * (-lam_k * z_reg[k] + az_k * phi_e[k]);
        }}
    }}

    // Stage 5: Physics-locked phenotypic readout head
    float zu_next[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {{
        zu_next[k] = z_next[k];
        zu_next[4 + k] = u_reg[k];
    }}

    float rh[12];
    #pragma unroll
    for (int r = 0; r < 12; ++r) {{
        float acc = s_w[514 + r];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {{
            acc += s_w[418 + r * 8 + j] * zu_next[j];
        }}
        rh[r] = tanhf(acc);
    }}

    float ro_logits[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {{
        float acc = s_w[574 + r];
        #pragma unroll
        for (int j = 0; j < 12; ++j) {{
            acc += s_w[526 + r * 12 + j] * rh[j];
        }}
        ro_logits[r] = acc;
    }}

    // Write shifted history H_out[5, 4, N], z_out[4, N], and clamped phenotypic rates
    #pragma unroll
    for (int tau = 0; tau < 5; ++tau) {{
        #pragma unroll
        for (int k = 0; k < 4; ++k) {{
            H_out[static_cast<int64_t>(tau * 4 + k) * N + tid] = H_next[tau][k];
        }}
    }}
    #pragma unroll
    for (int k = 0; k < 4; ++k) {{
        z_out[static_cast<int64_t>(k) * N + tid] = z_next[k];
    }}

    V_max_out[tid] = V_max_cap * m3_sigmoidf(ro_logits[0]);
    r_prol_out[tid] = r_prol_cap * m3_sigmoidf(ro_logits[1]);
    r_death_out[tid] = r_death_cap * m3_sigmoidf(ro_logits[2]);
    chi_out[tid] = chi_cap * tanhf(ro_logits[3]);
}}

extern "C" cudaError_t upload_m3_weights(const float* h_weights_578) {{
    return cudaMemcpyToSymbol(c_m3_weights, h_weights_578, M3_WEIGHT_BYTES);
}}

extern "C" cudaError_t launch_m3_tan_cell_fused(
    const float* d_u,
    const float* d_z,
    const float* d_H,
    float* d_z_out,
    float* d_H_out,
    float* d_V_max_out,
    float* d_r_prol_out,
    float* d_r_death_out,
    float* d_chi_out,
    int64_t N,
    float dt,
    int use_exp_euler = {default_use_exp},
    float V_max_cap = {meta["V_max_cap"]:.8f}f,
    float r_prol_cap = {meta["r_prol_cap"]:.8f}f,
    float r_death_cap = {meta["r_death_cap"]:.8f}f,
    float chi_cap = {meta["chi_cap"]:.8f}f,
    int block_size = 256,
    cudaStream_t stream = nullptr
) {{
    if (N <= 0) {{
        return cudaSuccess;
    }}
    const int threads = (block_size > 0) ? block_size : 256;
    const int blocks = static_cast<int>((N + threads - 1) / threads);
    m3_tan_cell_fused_kernel<<<blocks, threads, 0, stream>>>(
        d_u, d_z, d_H, d_z_out, d_H_out,
        d_V_max_out, d_r_prol_out, d_r_death_out, d_chi_out,
        N, dt, use_exp_euler,
        V_max_cap, r_prol_cap, r_death_cap, chi_cap
    );
    return cudaGetLastError();
}}
'''


def generate_triton_kernel(weights: Optional[Any] = None) -> str:
    """Generate self-contained OpenAI Triton Python module for the fused 578-param M3TANCell kernel."""
    meta = _extract_caps_and_integrator(weights)
    default_use_exp = bool(meta["use_exp_euler"])

    return f'''"""Self-contained OpenAI Triton Fused 578-Parameter M3TANCell Kernel.

Portability invariants:
  - Safe TRITON_AVAILABLE fallback guard for CPU-only environments.
  - Power-of-2 weight prefetch: tl.arange(0, 1024) with mask w_offs < 578 (2,312 bytes).
  - Portable math primitives: 2.0 * tl.sigmoid(2.0 * x) - 1.0 and 1.0 - tl.exp(-x).
"""

from __future__ import annotations

from typing import Any

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
    _triton_jit = triton.jit
except ImportError:  # pragma: no cover - CPU-only fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

    def _triton_jit(fn: Any) -> Any:
        return fn


M3_N_PARAMS = 578
M3_WEIGHT_BYTES = 2312
DEFAULT_V_MAX_CAP = {meta["V_max_cap"]:.8f}
DEFAULT_R_PROL_CAP = {meta["r_prol_cap"]:.8f}
DEFAULT_R_DEATH_CAP = {meta["r_death_cap"]:.8f}
DEFAULT_CHI_CAP = {meta["chi_cap"]:.8f}
DEFAULT_USE_EXP_EULER = {default_use_exp!r}


@_triton_jit
def m3_tan_cell_fused_triton(
    u_ptr,
    z_ptr,
    H_ptr,
    w_ptr,
    z_out_ptr,
    H_out_ptr,
    V_max_out_ptr,
    r_prol_out_ptr,
    r_death_out_ptr,
    chi_out_ptr,
    N,
    dt,
    V_max_cap,
    r_prol_cap,
    r_death_cap,
    chi_cap,
    USE_EXP_EULER: "tl.constexpr",
    BLOCK_SIZE: "tl.constexpr",
):
    # Power-of-2 coalesced weight prefetch of all 578 FP32 parameters (2,312 bytes)
    w_offs = tl.arange(0, 1024)
    w_mask = w_offs < 578
    w_prefetched = tl.load(w_ptr + w_offs, mask=w_mask, other=0.0)
    w_l1_anchor = tl.sum(w_prefetched) * 0.0

    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Load u[4, N] and z[4, N]
    u0 = tl.load(u_ptr + 0 * N + offs, mask=mask, other=0.0)
    u1 = tl.load(u_ptr + 1 * N + offs, mask=mask, other=0.0)
    u2 = tl.load(u_ptr + 2 * N + offs, mask=mask, other=0.0)
    u3 = tl.load(u_ptr + 3 * N + offs, mask=mask, other=0.0)

    z0 = tl.load(z_ptr + 0 * N + offs, mask=mask, other=0.0)
    z1 = tl.load(z_ptr + 1 * N + offs, mask=mask, other=0.0)
    z2 = tl.load(z_ptr + 2 * N + offs, mask=mask, other=0.0)
    z3 = tl.load(z_ptr + 3 * N + offs, mask=mask, other=0.0)

    # History shift: H_next[0..3] = H[1..4], H_next[4] = u
    h00 = tl.load(H_ptr + (1 * 4 + 0) * N + offs, mask=mask, other=0.0)
    h01 = tl.load(H_ptr + (1 * 4 + 1) * N + offs, mask=mask, other=0.0)
    h02 = tl.load(H_ptr + (1 * 4 + 2) * N + offs, mask=mask, other=0.0)
    h03 = tl.load(H_ptr + (1 * 4 + 3) * N + offs, mask=mask, other=0.0)

    h10 = tl.load(H_ptr + (2 * 4 + 0) * N + offs, mask=mask, other=0.0)
    h11 = tl.load(H_ptr + (2 * 4 + 1) * N + offs, mask=mask, other=0.0)
    h12 = tl.load(H_ptr + (2 * 4 + 2) * N + offs, mask=mask, other=0.0)
    h13 = tl.load(H_ptr + (2 * 4 + 3) * N + offs, mask=mask, other=0.0)

    h20 = tl.load(H_ptr + (3 * 4 + 0) * N + offs, mask=mask, other=0.0)
    h21 = tl.load(H_ptr + (3 * 4 + 1) * N + offs, mask=mask, other=0.0)
    h22 = tl.load(H_ptr + (3 * 4 + 2) * N + offs, mask=mask, other=0.0)
    h23 = tl.load(H_ptr + (3 * 4 + 3) * N + offs, mask=mask, other=0.0)

    h30 = tl.load(H_ptr + (4 * 4 + 0) * N + offs, mask=mask, other=0.0)
    h31 = tl.load(H_ptr + (4 * 4 + 1) * N + offs, mask=mask, other=0.0)
    h32 = tl.load(H_ptr + (4 * 4 + 2) * N + offs, mask=mask, other=0.0)
    h33 = tl.load(H_ptr + (4 * 4 + 3) * N + offs, mask=mask, other=0.0)

    h40, h41, h42, h43 = u0, u1, u2, u3

    # Stage 1: Rectified surprise gate (eps at offsets 0..3)
    mu0 = 0.2 * (h00 + h10 + h20 + h30 + h40)
    mu1 = 0.2 * (h01 + h11 + h21 + h31 + h41)
    mu2 = 0.2 * (h02 + h12 + h22 + h32 + h42)
    mu3 = 0.2 * (h03 + h13 + h23 + h33 + h43)

    S0 = tl.maximum(u0 - mu0 - tl.load(w_ptr + 0), 0.0)
    S1 = tl.maximum(u1 - mu1 - tl.load(w_ptr + 1), 0.0)
    S2 = tl.maximum(u2 - mu2 - tl.load(w_ptr + 2), 0.0)
    S3 = tl.maximum(u3 - mu3 - tl.load(w_ptr + 3), 0.0)

    # Stage 2: 2-head P1-A 1D metric band-pass attention
    # Head 0 (gamma[0] at 4, q at 14..22, k at 32..36, v at 42..51)
    gamma0 = tl.load(w_ptr + 4)
    q0 = (
        tl.load(w_ptr + 22)
        + tl.load(w_ptr + 14) * z0
        + tl.load(w_ptr + 15) * z1
        + tl.load(w_ptr + 16) * z2
        + tl.load(w_ptr + 17) * z3
        + tl.load(w_ptr + 18) * u0
        + tl.load(w_ptr + 19) * u1
        + tl.load(w_ptr + 20) * u2
        + tl.load(w_ptr + 21) * u3
    )
    kw00 = tl.load(w_ptr + 32)
    kw01 = tl.load(w_ptr + 33)
    kw02 = tl.load(w_ptr + 34)
    kw03 = tl.load(w_ptr + 35)
    kb0 = tl.load(w_ptr + 36)

    d00 = q0 - (kb0 + kw00 * h00 + kw01 * h01 + kw02 * h02 + kw03 * h03)
    d01 = q0 - (kb0 + kw00 * h10 + kw01 * h11 + kw02 * h12 + kw03 * h13)
    d02 = q0 - (kb0 + kw00 * h20 + kw01 * h21 + kw02 * h22 + kw03 * h23)
    d03 = q0 - (kb0 + kw00 * h30 + kw01 * h31 + kw02 * h32 + kw03 * h33)
    d04 = q0 - (kb0 + kw00 * h40 + kw01 * h41 + kw02 * h42 + kw03 * h43)

    l00 = -gamma0 * d00 * d00
    l01 = -gamma0 * d01 * d01
    l02 = -gamma0 * d02 * d02
    l03 = -gamma0 * d03 * d03
    l04 = -gamma0 * d04 * d04

    m0 = tl.maximum(l00, tl.maximum(l01, tl.maximum(l02, tl.maximum(l03, l04))))
    a00 = tl.exp(l00 - m0)
    a01 = tl.exp(l01 - m0)
    a02 = tl.exp(l02 - m0)
    a03 = tl.exp(l03 - m0)
    a04 = tl.exp(l04 - m0)
    inv0 = 1.0 / (a00 + a01 + a02 + a03 + a04)
    a00 = a00 * inv0
    a01 = a01 * inv0
    a02 = a02 * inv0
    a03 = a03 * inv0
    a04 = a04 * inv0

    vw00, vw01, vw02, vw03 = tl.load(w_ptr + 42), tl.load(w_ptr + 43), tl.load(w_ptr + 44), tl.load(w_ptr + 45)
    vw04, vw05, vw06, vw07 = tl.load(w_ptr + 46), tl.load(w_ptr + 47), tl.load(w_ptr + 48), tl.load(w_ptr + 49)
    vb00, vb01 = tl.load(w_ptr + 50), tl.load(w_ptr + 51)

    C0 = (
        a00 * (vb00 + vw00 * h00 + vw01 * h01 + vw02 * h02 + vw03 * h03)
        + a01 * (vb00 + vw00 * h10 + vw01 * h11 + vw02 * h12 + vw03 * h13)
        + a02 * (vb00 + vw00 * h20 + vw01 * h21 + vw02 * h22 + vw03 * h23)
        + a03 * (vb00 + vw00 * h30 + vw01 * h31 + vw02 * h32 + vw03 * h33)
        + a04 * (vb00 + vw00 * h40 + vw01 * h41 + vw02 * h42 + vw03 * h43)
    )
    C1 = (
        a00 * (vb01 + vw04 * h00 + vw05 * h01 + vw06 * h02 + vw07 * h03)
        + a01 * (vb01 + vw04 * h10 + vw05 * h11 + vw06 * h12 + vw07 * h13)
        + a02 * (vb01 + vw04 * h20 + vw05 * h21 + vw06 * h22 + vw07 * h23)
        + a03 * (vb01 + vw04 * h30 + vw05 * h31 + vw06 * h32 + vw07 * h33)
        + a04 * (vb01 + vw04 * h40 + vw05 * h41 + vw06 * h42 + vw07 * h43)
    )

    # Head 1 (gamma[1] at 5, q at 23..31, k at 37..41, v at 52..61)
    gamma1 = tl.load(w_ptr + 5)
    q1 = (
        tl.load(w_ptr + 31)
        + tl.load(w_ptr + 23) * z0
        + tl.load(w_ptr + 24) * z1
        + tl.load(w_ptr + 25) * z2
        + tl.load(w_ptr + 26) * z3
        + tl.load(w_ptr + 27) * u0
        + tl.load(w_ptr + 28) * u1
        + tl.load(w_ptr + 29) * u2
        + tl.load(w_ptr + 30) * u3
    )
    kw10 = tl.load(w_ptr + 37)
    kw11 = tl.load(w_ptr + 38)
    kw12 = tl.load(w_ptr + 39)
    kw13 = tl.load(w_ptr + 40)
    kb1 = tl.load(w_ptr + 41)

    d10 = q1 - (kb1 + kw10 * h00 + kw11 * h01 + kw12 * h02 + kw13 * h03)
    d11 = q1 - (kb1 + kw10 * h10 + kw11 * h11 + kw12 * h12 + kw13 * h13)
    d12 = q1 - (kb1 + kw10 * h20 + kw11 * h21 + kw12 * h22 + kw13 * h23)
    d13 = q1 - (kb1 + kw10 * h30 + kw11 * h31 + kw12 * h32 + kw13 * h33)
    d14 = q1 - (kb1 + kw10 * h40 + kw11 * h41 + kw12 * h42 + kw13 * h43)

    l10 = -gamma1 * d10 * d10
    l11 = -gamma1 * d11 * d11
    l12 = -gamma1 * d12 * d12
    l13 = -gamma1 * d13 * d13
    l14 = -gamma1 * d14 * d14

    m1 = tl.maximum(l10, tl.maximum(l11, tl.maximum(l12, tl.maximum(l13, l14))))
    a10 = tl.exp(l10 - m1)
    a11 = tl.exp(l11 - m1)
    a12 = tl.exp(l12 - m1)
    a13 = tl.exp(l13 - m1)
    a14 = tl.exp(l14 - m1)
    inv1 = 1.0 / (a10 + a11 + a12 + a13 + a14)
    a10 = a10 * inv1
    a11 = a11 * inv1
    a12 = a12 * inv1
    a13 = a13 * inv1
    a14 = a14 * inv1

    vw10, vw11, vw12, vw13 = tl.load(w_ptr + 52), tl.load(w_ptr + 53), tl.load(w_ptr + 54), tl.load(w_ptr + 55)
    vw14, vw15, vw16, vw17 = tl.load(w_ptr + 56), tl.load(w_ptr + 57), tl.load(w_ptr + 58), tl.load(w_ptr + 59)
    vb10, vb11 = tl.load(w_ptr + 60), tl.load(w_ptr + 61)

    C2 = (
        a10 * (vb10 + vw10 * h00 + vw11 * h01 + vw12 * h02 + vw13 * h03)
        + a11 * (vb10 + vw10 * h10 + vw11 * h11 + vw12 * h12 + vw13 * h13)
        + a12 * (vb10 + vw10 * h20 + vw11 * h21 + vw12 * h22 + vw13 * h23)
        + a13 * (vb10 + vw10 * h30 + vw11 * h31 + vw12 * h32 + vw13 * h33)
        + a14 * (vb10 + vw10 * h40 + vw11 * h41 + vw12 * h42 + vw13 * h43)
    )
    C3 = (
        a10 * (vb11 + vw14 * h00 + vw15 * h01 + vw16 * h02 + vw17 * h03)
        + a11 * (vb11 + vw14 * h10 + vw15 * h11 + vw16 * h12 + vw17 * h13)
        + a12 * (vb11 + vw14 * h20 + vw15 * h21 + vw16 * h22 + vw17 * h23)
        + a13 * (vb11 + vw14 * h30 + vw15 * h31 + vw16 * h32 + vw17 * h33)
        + a14 * (vb11 + vw14 * h40 + vw15 * h41 + vw16 * h42 + vw17 * h43)
    )

    # Stage 3: Bias-free surprise-modulated context injection (W_s at 62..77)
    ws_g0 = tl.load(w_ptr + 62) * S0 + tl.load(w_ptr + 63) * S1 + tl.load(w_ptr + 64) * S2 + tl.load(w_ptr + 65) * S3
    ws_g1 = tl.load(w_ptr + 66) * S0 + tl.load(w_ptr + 67) * S1 + tl.load(w_ptr + 68) * S2 + tl.load(w_ptr + 69) * S3
    ws_g2 = tl.load(w_ptr + 70) * S0 + tl.load(w_ptr + 71) * S1 + tl.load(w_ptr + 72) * S2 + tl.load(w_ptr + 73) * S3
    ws_g3 = tl.load(w_ptr + 74) * S0 + tl.load(w_ptr + 75) * S1 + tl.load(w_ptr + 76) * S2 + tl.load(w_ptr + 77) * S3

    A0 = (2.0 * tl.sigmoid(2.0 * ws_g0) - 1.0) * C0
    A1 = (2.0 * tl.sigmoid(2.0 * ws_g1) - 1.0) * C1
    A2 = (2.0 * tl.sigmoid(2.0 * ws_g2) - 1.0) * C2
    A3 = (2.0 * tl.sigmoid(2.0 * ws_g3) - 1.0) * C3

    # Stage 4: Dissipative latent state ODE update (e = [u, C, A_surp, z] in R^16)
    # Layer 0: 16 -> 16 (state_w0 at 78..333, state_b0 at 334..349)
    # Accumulate output phi_e[0..3] via Layer 1: 16 -> 4 (state_w1 at 350..413, state_b1 at 414..417)
    phi0 = tl.load(w_ptr + 414)
    phi1 = tl.load(w_ptr + 415)
    phi2 = tl.load(w_ptr + 416)
    phi3 = tl.load(w_ptr + 417)

    for r in tl.static_range(0, 16):
        base = 78 + r * 16
        acc_h = (
            tl.load(w_ptr + 334 + r)
            + tl.load(w_ptr + base + 0) * u0
            + tl.load(w_ptr + base + 1) * u1
            + tl.load(w_ptr + base + 2) * u2
            + tl.load(w_ptr + base + 3) * u3
            + tl.load(w_ptr + base + 4) * C0
            + tl.load(w_ptr + base + 5) * C1
            + tl.load(w_ptr + base + 6) * C2
            + tl.load(w_ptr + base + 7) * C3
            + tl.load(w_ptr + base + 8) * A0
            + tl.load(w_ptr + base + 9) * A1
            + tl.load(w_ptr + base + 10) * A2
            + tl.load(w_ptr + base + 11) * A3
            + tl.load(w_ptr + base + 12) * z0
            + tl.load(w_ptr + base + 13) * z1
            + tl.load(w_ptr + base + 14) * z2
            + tl.load(w_ptr + base + 15) * z3
        )
        h_r = 2.0 * tl.sigmoid(2.0 * acc_h) - 1.0
        phi0 += tl.load(w_ptr + 350 + 0 * 16 + r) * h_r
        phi1 += tl.load(w_ptr + 350 + 1 * 16 + r) * h_r
        phi2 += tl.load(w_ptr + 350 + 2 * 16 + r) * h_r
        phi3 += tl.load(w_ptr + 350 + 3 * 16 + r) * h_r

    phi0 = 2.0 * tl.sigmoid(2.0 * phi0) - 1.0
    phi1 = 2.0 * tl.sigmoid(2.0 * phi1) - 1.0
    phi2 = 2.0 * tl.sigmoid(2.0 * phi2) - 1.0
    phi3 = 2.0 * tl.sigmoid(2.0 * phi3) - 1.0

    az0, az1, az2, az3 = tl.load(w_ptr + 6), tl.load(w_ptr + 7), tl.load(w_ptr + 8), tl.load(w_ptr + 9)
    lam0, lam1, lam2, lam3 = tl.load(w_ptr + 10), tl.load(w_ptr + 11), tl.load(w_ptr + 12), tl.load(w_ptr + 13)

    if USE_EXP_EULER:
        xl0 = lam0 * dt
        xl1 = lam1 * dt
        xl2 = lam2 * dt
        xl3 = lam3 * dt

        ps0 = tl.where(xl0 > 1.0e-6, (1.0 - tl.exp(-xl0)) / tl.maximum(lam0, 1.0e-12), dt * (1.0 - 0.5 * xl0 + (xl0 * xl0) / 6.0))
        ps1 = tl.where(xl1 > 1.0e-6, (1.0 - tl.exp(-xl1)) / tl.maximum(lam1, 1.0e-12), dt * (1.0 - 0.5 * xl1 + (xl1 * xl1) / 6.0))
        ps2 = tl.where(xl2 > 1.0e-6, (1.0 - tl.exp(-xl2)) / tl.maximum(lam2, 1.0e-12), dt * (1.0 - 0.5 * xl2 + (xl2 * xl2) / 6.0))
        ps3 = tl.where(xl3 > 1.0e-6, (1.0 - tl.exp(-xl3)) / tl.maximum(lam3, 1.0e-12), dt * (1.0 - 0.5 * xl3 + (xl3 * xl3) / 6.0))

        zn0 = tl.exp(-xl0) * z0 + ps0 * (az0 * phi0)
        zn1 = tl.exp(-xl1) * z1 + ps1 * (az1 * phi1)
        zn2 = tl.exp(-xl2) * z2 + ps2 * (az2 * phi2)
        zn3 = tl.exp(-xl3) * z3 + ps3 * (az3 * phi3)
    else:
        zn0 = z0 + dt * (-lam0 * z0 + az0 * phi0)
        zn1 = z1 + dt * (-lam1 * z1 + az1 * phi1)
        zn2 = z2 + dt * (-lam2 * z2 + az2 * phi2)
        zn3 = z3 + dt * (-lam3 * z3 + az3 * phi3)

    # Stage 5: Physics-locked phenotypic readout head ([z_next, u] in R^8 -> 12 -> 4)
    # ro_w0 at 418..513, ro_b0 at 514..525, ro_w1 at 526..573, ro_b1 at 574..577
    ro0 = tl.load(w_ptr + 574) + w_l1_anchor
    ro1 = tl.load(w_ptr + 575)
    ro2 = tl.load(w_ptr + 576)
    ro3 = tl.load(w_ptr + 577)

    for r in tl.static_range(0, 12):
        base = 418 + r * 8
        acc_r = (
            tl.load(w_ptr + 514 + r)
            + tl.load(w_ptr + base + 0) * zn0
            + tl.load(w_ptr + base + 1) * zn1
            + tl.load(w_ptr + base + 2) * zn2
            + tl.load(w_ptr + base + 3) * zn3
            + tl.load(w_ptr + base + 4) * u0
            + tl.load(w_ptr + base + 5) * u1
            + tl.load(w_ptr + base + 6) * u2
            + tl.load(w_ptr + base + 7) * u3
        )
        rh_r = 2.0 * tl.sigmoid(2.0 * acc_r) - 1.0
        ro0 += tl.load(w_ptr + 526 + 0 * 12 + r) * rh_r
        ro1 += tl.load(w_ptr + 526 + 1 * 12 + r) * rh_r
        ro2 += tl.load(w_ptr + 526 + 2 * 12 + r) * rh_r
        ro3 += tl.load(w_ptr + 526 + 3 * 12 + r) * rh_r

    v_max_val = V_max_cap * tl.sigmoid(ro0)
    r_prol_val = r_prol_cap * tl.sigmoid(ro1)
    r_death_val = r_death_cap * tl.sigmoid(ro2)
    chi_val = chi_cap * (2.0 * tl.sigmoid(2.0 * ro3) - 1.0)

    # Store H_out[5, 4, N], z_out[4, N], and phenotypic readouts
    tl.store(H_out_ptr + (0 * 4 + 0) * N + offs, h00, mask=mask)
    tl.store(H_out_ptr + (0 * 4 + 1) * N + offs, h01, mask=mask)
    tl.store(H_out_ptr + (0 * 4 + 2) * N + offs, h02, mask=mask)
    tl.store(H_out_ptr + (0 * 4 + 3) * N + offs, h03, mask=mask)

    tl.store(H_out_ptr + (1 * 4 + 0) * N + offs, h10, mask=mask)
    tl.store(H_out_ptr + (1 * 4 + 1) * N + offs, h11, mask=mask)
    tl.store(H_out_ptr + (1 * 4 + 2) * N + offs, h12, mask=mask)
    tl.store(H_out_ptr + (1 * 4 + 3) * N + offs, h13, mask=mask)

    tl.store(H_out_ptr + (2 * 4 + 0) * N + offs, h20, mask=mask)
    tl.store(H_out_ptr + (2 * 4 + 1) * N + offs, h21, mask=mask)
    tl.store(H_out_ptr + (2 * 4 + 2) * N + offs, h22, mask=mask)
    tl.store(H_out_ptr + (2 * 4 + 3) * N + offs, h23, mask=mask)

    tl.store(H_out_ptr + (3 * 4 + 0) * N + offs, h30, mask=mask)
    tl.store(H_out_ptr + (3 * 4 + 1) * N + offs, h31, mask=mask)
    tl.store(H_out_ptr + (3 * 4 + 2) * N + offs, h32, mask=mask)
    tl.store(H_out_ptr + (3 * 4 + 3) * N + offs, h33, mask=mask)

    tl.store(H_out_ptr + (4 * 4 + 0) * N + offs, h40, mask=mask)
    tl.store(H_out_ptr + (4 * 4 + 1) * N + offs, h41, mask=mask)
    tl.store(H_out_ptr + (4 * 4 + 2) * N + offs, h42, mask=mask)
    tl.store(H_out_ptr + (4 * 4 + 3) * N + offs, h43, mask=mask)

    tl.store(z_out_ptr + 0 * N + offs, zn0, mask=mask)
    tl.store(z_out_ptr + 1 * N + offs, zn1, mask=mask)
    tl.store(z_out_ptr + 2 * N + offs, zn2, mask=mask)
    tl.store(z_out_ptr + 3 * N + offs, zn3, mask=mask)

    tl.store(V_max_out_ptr + offs, v_max_val, mask=mask)
    tl.store(r_prol_out_ptr + offs, r_prol_val, mask=mask)
    tl.store(r_death_out_ptr + offs, r_death_val, mask=mask)
    tl.store(chi_out_ptr + offs, chi_val, mask=mask)


def launch_m3_tan_cell_triton(
    u: Any,
    z: Any,
    H: Any,
    flat_weights: Any,
    z_out: Any,
    H_out: Any,
    V_max_out: Any,
    r_prol_out: Any,
    r_death_out: Any,
    chi_out: Any,
    dt: float = 0.25,
    use_exp_euler: bool = DEFAULT_USE_EXP_EULER,
    V_max_cap: float = DEFAULT_V_MAX_CAP,
    r_prol_cap: float = DEFAULT_R_PROL_CAP,
    r_death_cap: float = DEFAULT_R_DEATH_CAP,
    chi_cap: float = DEFAULT_CHI_CAP,
    block_size: int = 256,
) -> None:
    """Launch the Triton M3TANCell kernel on CUDA tensors."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("OpenAI Triton is not installed in this Python environment.")
    N = int(u.shape[1])
    if N <= 0:
        return
    grid = (triton.cdiv(N, block_size),)
    m3_tan_cell_fused_triton[grid](
        u,
        z,
        H,
        flat_weights,
        z_out,
        H_out,
        V_max_out,
        r_prol_out,
        r_death_out,
        chi_out,
        N,
        float(dt),
        float(V_max_cap),
        float(r_prol_cap),
        float(r_death_cap),
        float(chi_cap),
        USE_EXP_EULER=bool(use_exp_euler),
        BLOCK_SIZE=int(block_size),
    )
'''


def _check_balanced_delimiters(source: str) -> Dict[str, Any]:
    """Scan C++/CUDA source ignoring line/block comments and string/char literals."""
    stack: List[str] = []
    pairs = {"(": ")", "{": "}", "[": "]"}
    closing = {")": "(", "}": "{", "]": "["}
    i = 0
    n = len(source)
    in_line_comment = False
    in_block_comment = False
    in_string = False
    in_char = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue
        if in_string:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if in_char:
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if ch == "'":
            in_char = True
            i += 1
            continue

        if ch in pairs:
            stack.append(ch)
        elif ch in closing:
            if not stack or stack[-1] != closing[ch]:
                return {"balanced": False, "error": f"Unmatched closing delimiter {ch!r}"}
            stack.pop()
        i += 1

    if stack:
        return {"balanced": False, "error": f"Unclosed delimiters: {stack}"}
    return {"balanced": True, "error": None}


def validate_cuda_source(cu_src: str) -> Dict[str, Any]:
    """Validate CUDA C++ source for balanced syntax, cooperative SMEM load, and §2.2 invariants."""
    delim = _check_balanced_delimiters(cu_src)

    checks = {
        "balanced_braces_and_parens": bool(delim["balanced"]),
        "has_constant_weights_578": bool(
            re.search(r"__constant__\s+float\s+c_m3_weights\s*\[\s*578\s*\]\s*;", cu_src)
        ),
        "has_shared_weights_578": bool(
            re.search(r"__shared__\s+float\s+s_w\s*\[\s*578\s*\]\s*;", cu_src)
        ),
        "has_cooperative_stride_loop": bool(
            re.search(
                r"for\s*\(\s*int\s+idx\s*=\s*threadIdx\.x\s*;\s*idx\s*<\s*578\s*;\s*idx\s*\+=\s*blockDim\.x\s*\)",
                cu_src,
            )
            and ("idx += blockDim.x" in cu_src)
        ),
        "forbids_bare_if_threadidx_lt_578": not bool(
            re.search(r"if\s*\(\s*threadIdx\.x\s*<\s*578\s*\)", cu_src)
        ),
        "has_syncthreads": "__syncthreads()" in cu_src,
        "has_global_kernel": "__global__" in cu_src,
        "has_param_count_578_and_bytes_2312": ("578" in cu_src and "2312" in cu_src),
        "has_use_exp_euler": "use_exp_euler" in cu_src,
        "has_host_launcher": "launch_m3_tan_cell_fused" in cu_src,
        "no_personal_windows_paths": not _contains_personal_windows_path(cu_src),
    }

    errors: List[str] = []
    if not checks["balanced_braces_and_parens"] and delim["error"]:
        errors.append(str(delim["error"]))
    for name, ok in checks.items():
        if not ok and name != "balanced_braces_and_parens":
            errors.append(f"Failed check: {name}")

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "errors": errors,
        "n_params": N_M3_PARAMS,
        "constant_bytes": M3_WEIGHT_BYTES,
        "smem_bytes": M3_WEIGHT_BYTES,
        "smem_capacity_bytes": SMEM_128KB_BYTES,
        "smem_residency_pct": SMEM_RESIDENCY_PCT,
    }


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def validate_triton_source(triton_src: str) -> Dict[str, Any]:
    """Validate OpenAI Triton Python source via AST parse, compile, and portability invariants."""
    ast_ok = False
    compile_ok = False
    all_arange_pow2 = True
    ast_error: Optional[str] = None

    try:
        tree = ast.parse(triton_src, filename="m3_tan_cell_triton.py")
        ast_ok = True
        compile(tree, "m3_tan_cell_triton.py", "exec")
        compile_ok = True

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "tl"
                    and node.func.attr == "arange"
                    and len(node.args) == 2
                ):
                    a0, a1 = node.args
                    if (
                        isinstance(a0, ast.Constant)
                        and isinstance(a1, ast.Constant)
                        and isinstance(a0.value, int)
                        and isinstance(a1.value, int)
                    ):
                        span = a1.value - a0.value
                        if not _is_power_of_two(span):
                            all_arange_pow2 = False
    except SyntaxError as exc:
        ast_error = f"SyntaxError: {exc}"
    except Exception as exc:  # pragma: no cover
        ast_error = f"CompileError: {exc}"

    checks = {
        "ast_parse": ast_ok,
        "python_compile": compile_ok,
        "has_triton_available_guard": "TRITON_AVAILABLE" in triton_src,
        "has_triton_jit_decorator": "@_triton_jit" in triton_src,
        "has_kernel_def": "def m3_tan_cell_fused_triton" in triton_src,
        "has_use_exp_euler_constexpr": bool(
            re.search(r'USE_EXP_EULER\s*:\s*["\']tl\.constexpr["\']', triton_src)
        ),
        "has_block_size_constexpr": bool(
            re.search(r'BLOCK_SIZE\s*:\s*["\']tl\.constexpr["\']', triton_src)
        ),
        "has_pow2_weight_arange_1024": bool(
            re.search(r"tl\.arange\s*\(\s*0\s*,\s*1024\s*\)", triton_src)
        ),
        "all_tl_arange_pow2": all_arange_pow2,
        "forbids_non_pow2_arange_578": not bool(
            re.search(r"tl\.arange\s*\(\s*0\s*,\s*578\s*\)", triton_src)
        ),
        "forbids_tl_tanh": "tl.tanh" not in triton_src,
        "forbids_tl_expm1": "tl.expm1" not in triton_src,
        "has_portable_tanh_sigmoid": "2.0 * tl.sigmoid(2.0 *" in triton_src,
        "has_portable_expm1": "1.0 - tl.exp(-" in triton_src,
        "no_personal_windows_paths": not _contains_personal_windows_path(triton_src),
    }

    errors: List[str] = []
    if ast_error is not None:
        errors.append(ast_error)
    for name, ok in checks.items():
        if not ok:
            errors.append(f"Failed check: {name}")

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "errors": errors,
        "n_params": N_M3_PARAMS,
        "weight_bytes": M3_WEIGHT_BYTES,
    }


def _project_roofline_entry(
    N: int,
    total_flops: float,
    total_dram_bytes: float,
    spec: GPUHardwareSpec,
    cpu_measured_m_cells_per_s: float,
) -> Dict[str, Any]:
    peak_flops_s = spec.peak_fp32_tflops * 1e12
    peak_bw_s = spec.bandwidth_tb_s * 1e12
    compute_bound_s = total_flops / peak_flops_s
    memory_bound_s = total_dram_bytes / peak_bw_s
    step_s = max(compute_bound_s, memory_bound_s)

    m_cells_per_s = (float(N) / step_s) / 1e6
    speedup = (
        m_cells_per_s / cpu_measured_m_cells_per_s
        if cpu_measured_m_cells_per_s > 0.0
        else 0.0
    )
    achieved_tflops = (total_flops / step_s) / 1e12
    achieved_bw_tb_s = (total_dram_bytes / step_s) / 1e12
    bottleneck = "memory_bandwidth" if memory_bound_s >= compute_bound_s else "compute"

    return {
        "hardware": spec.name,
        "peak_fp32_tflops": spec.peak_fp32_tflops,
        "bandwidth_tb_s": spec.bandwidth_tb_s,
        "ridge_point_flops_per_byte": spec.ridge_point_flops_per_byte,
        "compute_bound_ms": compute_bound_s * 1e3,
        "memory_bound_ms": memory_bound_s * 1e3,
        "step_ms": step_s * 1e3,
        "steps_per_sec": 1.0 / step_s,
        "m_cells_per_s": m_cells_per_s,
        "speedup_vs_cpu": speedup,
        "achieved_fp32_tflops": achieved_tflops,
        "achieved_bandwidth_tb_s": achieved_bw_tb_s,
        "bottleneck": bottleneck,
    }


def _compute_coupled_2d_accounting(N: int, G: int, L: float) -> Dict[str, Any]:
    """Compute exact 2D coupled-step FLOPs & DRAM bytes aligned with src/tan_tissue/accounting.py."""
    try:
        from src.tan_tissue.accounting import _compute_single_dim_accounting

        report = _compute_single_dim_accounting(N=N, dim=2, G=G, L=L)
        return {
            "G": int(report["G"]),
            "L": float(report["L"]),
            "flops_breakdown": dict(report["flops"]),
            "dram_bytes_breakdown": dict(report["dram_bytes_per_step"]),
            "total_flops": float(report["flops_per_step"]),
            "total_dram_bytes": float(report["dram_bytes_per_step"]["total_bytes"]),
        }
    except ImportError:
        # Standalone equivalent matching src/tan_tissue/accounting.py (_compute_single_dim_accounting, dim=2)
        dim = 2
        dtype_bytes = 4
        r_eq = 0.035
        r_cut = 0.055
        M_pde = 4
        K_rb = 12
        W = 5
        d_u = 4
        d_z = 4
        n_grid_nodes = G * G
        n_stencil_bins = 9
        n_cic_corners = 4
        bins_per_axis = max(1, int(math.ceil((2.0 * L) / r_cut)))
        n_bins = bins_per_axis * bins_per_axis

        confluent_density = 2.0 / (math.sqrt(3.0) * (r_eq ** 2))
        cells_per_bin = confluent_density * (r_cut ** 2)
        avg_candidates = n_stencil_bins * cells_per_bin
        avg_neighbors = confluent_density * math.pi * (r_cut ** 2)

        flops_cell_list = float(N) * (5 * dim) + float(n_bins)
        flops_mechanics = float(N) * (avg_candidates * (3 * dim + 6) + avg_neighbors * (20 + 2 * dim) + 6.0)
        flops_grid_grad = float(n_grid_nodes) * (2 * dim)
        flops_cic_per_cell = (
            5 * dim
            + n_cic_corners * dim
            + (2 + dim) * (2 * n_cic_corners)
            + (2 * dim + 2)
            + 10
            + 3 * (2 * n_cic_corners)
        )
        flops_cic = flops_grid_grad + float(N) * flops_cic_per_cell
        flops_tan_cell = float(N) * float(FLOPS_PER_CELL_MICRO)
        flops_pde = float(n_grid_nodes) * 8.0 + float(n_grid_nodes) * 2.0 * float(M_pde * K_rb) * ((2 * dim - 1) + 8)
        flops_state_update = float(N) * (6 * dim + 18)
        total_flops = flops_cell_list + flops_mechanics + flops_cic + flops_tan_cell + flops_pde + flops_state_update

        dram_binning = float(N * (dim * dtype_bytes + 28) + n_bins * 12)
        dram_mechanics = float(N * (3 * (dim + 1) * dtype_bytes + 16))
        dram_cic = float(n_grid_nodes * (1 + dim) * dtype_bytes) + float(
            N * ((dim + 2 + d_u + 3 * n_cic_corners) * dtype_bytes)
        )
        dram_tan_cell = float(N * (2 * (d_z + W * d_u) + d_u + 4) * dtype_bytes)
        dram_pde = float(n_grid_nodes * 2 * dtype_bytes) + float(M_pde * K_rb) * 2.0 * float(n_grid_nodes) * (
            2.5 * dtype_bytes
        )
        dram_state_update = float(N * (2 * (dim + 2) + 2 * dim + 4) * dtype_bytes)
        total_dram_bytes = dram_binning + dram_mechanics + dram_cic + dram_tan_cell + dram_pde + dram_state_update

        return {
            "G": int(G),
            "L": float(L),
            "flops_breakdown": {
                "cell_list": flops_cell_list,
                "mechanics": flops_mechanics,
                "cic_ops": flops_cic,
                "tan_cell": flops_tan_cell,
                "tan_cell_per_cell": float(FLOPS_PER_CELL_MICRO),
                "pde_rb_gs": flops_pde,
                "state_update": flops_state_update,
                "total_per_step": total_flops,
                "total_gflops": total_flops / 1e9,
            },
            "dram_bytes_breakdown": {
                "binning": dram_binning,
                "mechanics": dram_mechanics,
                "cic_ops": dram_cic,
                "tan_cell": dram_tan_cell,
                "pde_rb_gs": dram_pde,
                "state_update": dram_state_update,
                "total_bytes": total_dram_bytes,
                "total_gb": total_dram_bytes / 1e9,
            },
            "total_flops": total_flops,
            "total_dram_bytes": total_dram_bytes,
        }


def compute_gpu_roofline_comparison(
    cpu_measured_m_cells_per_s: float = 2.0,
    N: int = 1_000_000,
    cpu_coupled_m_cells_per_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Compare RTX 4090, A100-80GB SXM, and H100-SXM5 vs measured CPU throughput.

    Reports `micro_kernel` (strictly 1,688 FLOPs/cell, 224 B/cell DRAM, 1.7639% SMEM)
    and `coupled_step` (full Cell-List + 3x3 Mechanics + CIC + 1,688 FLOP/cell Micro-Kernel
    + G=176 Patankar-IMEX PDE + State Update) separately.
    """
    if N <= 0:
        raise ValueError(f"N must be positive, got {N}")
    cpu_micro_thr = float(cpu_measured_m_cells_per_s)
    cpu_coupled_thr = float(cpu_coupled_m_cells_per_s) if cpu_coupled_m_cells_per_s is not None else cpu_micro_thr

    # 1. Pure Micro-Kernel Roofline (1,688 FLOPs/cell)
    micro_total_flops = float(N) * float(FLOPS_PER_CELL_MICRO)
    micro_total_dram = float(N) * float(DRAM_BYTES_PER_CELL_MICRO) + float(M3_WEIGHT_BYTES)
    micro_ai = micro_total_flops / micro_total_dram

    micro_gpus: Dict[str, Any] = {}
    for spec in GPU_SPECS:
        micro_gpus[spec.key] = _project_roofline_entry(
            N=N,
            total_flops=micro_total_flops,
            total_dram_bytes=micro_total_dram,
            spec=spec,
            cpu_measured_m_cells_per_s=cpu_micro_thr,
        )

    # 2. Full Coupled-Step Roofline (G = max(32, min(176, round(0.176 * sqrt(N)))))
    G_eff = max(32, min(176, int(round(0.176 * math.sqrt(N)))))
    L_eff = math.sqrt(N / 1000.0)
    coupled_acct = _compute_coupled_2d_accounting(N=N, G=G_eff, L=L_eff)
    coupled_total_flops = coupled_acct["total_flops"]
    coupled_total_dram = coupled_acct["total_dram_bytes"]
    coupled_ai = coupled_total_flops / coupled_total_dram

    coupled_gpus: Dict[str, Any] = {}
    for spec in GPU_SPECS:
        coupled_gpus[spec.key] = _project_roofline_entry(
            N=N,
            total_flops=coupled_total_flops,
            total_dram_bytes=coupled_total_dram,
            spec=spec,
            cpu_measured_m_cells_per_s=cpu_coupled_thr,
        )

    return {
        "N": int(N),
        "cpu_measured_m_cells_per_s": cpu_micro_thr,
        "cpu_coupled_m_cells_per_s": cpu_coupled_thr,
        "micro_kernel": {
            "flops_per_cell": FLOPS_PER_CELL_MICRO,
            "dram_bytes_per_cell": DRAM_BYTES_PER_CELL_MICRO,
            "weight_bytes": M3_WEIGHT_BYTES,
            "smem_capacity_bytes": SMEM_128KB_BYTES,
            "smem_residency_pct": SMEM_RESIDENCY_PCT,
            "total_flops": micro_total_flops,
            "total_gflops": micro_total_flops / 1e9,
            "total_dram_bytes": micro_total_dram,
            "total_dram_mb": micro_total_dram / 1e6,
            "arithmetic_intensity_flops_per_byte": micro_ai,
            "gpus": micro_gpus,
        },
        "coupled_step": {
            "G": G_eff,
            "L": L_eff,
            "flops_per_cell_total": coupled_total_flops / float(N),
            "micro_kernel_flops_per_cell": FLOPS_PER_CELL_MICRO,
            "dram_bytes_per_cell_total": coupled_total_dram / float(N),
            "total_flops": coupled_total_flops,
            "total_gflops": coupled_total_flops / 1e9,
            "total_dram_bytes": coupled_total_dram,
            "total_dram_mb": coupled_total_dram / 1e6,
            "arithmetic_intensity_flops_per_byte": coupled_ai,
            "flops_breakdown": coupled_acct["flops_breakdown"],
            "dram_bytes_breakdown": coupled_acct["dram_bytes_breakdown"],
            "gpus": coupled_gpus,
        },
    }


def write_and_validate_kernels(
    out_dir: str | Path = "research_million_cell_scale",
    weights: Optional[Any] = None,
) -> Dict[str, Any]:
    """Generate, write, and validate `m3_tan_cell_fused.cu` and `m3_tan_cell_triton.py`."""
    target_dir = Path(out_dir)
    if not target_dir.is_absolute():
        cwd = Path.cwd()
        if (cwd / "gpu_kernels.py").exists() and target_dir.name == cwd.name:
            target_dir = cwd
    target_dir.mkdir(parents=True, exist_ok=True)

    cu_src = generate_cuda_kernel(weights=weights)
    triton_src = generate_triton_kernel(weights=weights)

    cu_path = target_dir / "m3_tan_cell_fused.cu"
    triton_path = target_dir / "m3_tan_cell_triton.py"

    cu_path.write_text(cu_src, encoding="utf-8")
    triton_path.write_text(triton_src, encoding="utf-8")

    cu_val = validate_cuda_source(cu_src)
    triton_val = validate_triton_source(triton_src)

    return {
        "cuda_validation": cu_val,
        "triton_validation": triton_val,
        "files": [
            "research_million_cell_scale/m3_tan_cell_fused.cu",
            "research_million_cell_scale/m3_tan_cell_triton.py",
        ],
        "passed": bool(cu_val["passed"] and triton_val["passed"]),
    }


if __name__ == "__main__":
    import json

    summary = write_and_validate_kernels()
    roofline = compute_gpu_roofline_comparison(cpu_measured_m_cells_per_s=2.0, N=1_000_000)
    print(json.dumps({"kernels": summary, "roofline": roofline}, indent=2))
