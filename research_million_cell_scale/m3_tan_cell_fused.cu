// Auto-generated fused 578-parameter M3TANCell CUDA C++ kernel.
// Physics-locked TAN tissue micro-model: 2,312 bytes FP32 weights (1.7639% of 128 KB SMEM).
// SoA layout: u[4, N], z[4, N], H[5, 4, N], scalar outputs [N].

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define M3_N_PARAMS 578
#define M3_WEIGHT_BYTES 2312

__constant__ float c_m3_weights[578];

static const float k_default_m3_weights[578] = {
    0.040380027f, 0.024054402f, 0.031925987f, 0.023241717f, 2.2197716f, 2.070359f, 0.64192998f, 0.73180485f,
    0.64875376f, 0.71377134f, 0.62046671f, 0.53193784f, 0.64286751f, 0.59489119f, 0.41616923f, -0.2154052f,
    0.14547276f, 0.38271892f, -0.42458248f, -0.24353784f, 0.449963f, -0.22402312f, -0.10175502f, 0.23811108f,
    0.022842554f, -0.13883163f, 0.02710101f, -0.29495129f, -0.36919174f, -0.44772798f, -0.090425074f, -0.51223719f,
    0.16733146f, 0.00030754355f, -0.15580651f, 0.15192768f, 0.33617172f, -0.486417f, 0.062178999f, -0.13163424f,
    0.01867307f, -0.01026172f, -0.025567112f, 0.19865672f, 0.48903614f, 0.06545727f, 0.084152773f, -0.14584324f,
    0.056431819f, 0.051125661f, 0.22585389f, 0.28006926f, 0.3255159f, 0.15311885f, 0.38427758f, -0.038914047f,
    -0.27798659f, 0.42785326f, -0.52087176f, 0.27679756f, 0.54297823f, -0.03030123f, -0.57618588f, 0.50645089f,
    -0.22138067f, 0.031680226f, 0.16113006f, 0.43003455f, 0.64366829f, -0.030419551f, -0.09923251f, -0.46833956f,
    0.27484104f, 0.023187943f, -0.085244544f, 0.026326297f, -0.082673758f, 0.54972559f, 0.22424704f, 0.20467231f,
    -0.30184817f, -0.0016222999f, -0.12334649f, 0.04472106f, -0.014238624f, -0.11181419f, -0.22017658f, 0.19213463f,
    0.2062877f, 0.26629102f, -0.22744988f, 0.31661788f, -0.16537625f, 0.18207605f, 0.14402787f, 0.084463157f,
    -0.32879114f, -0.021621086f, -0.05806838f, -0.064787433f, -0.017160388f, -0.079162836f, -0.049615592f, -0.078410894f,
    0.033809658f, 0.15587579f, -0.33969125f, -0.053411417f, -0.1146113f, 0.14727241f, 0.096038163f, 0.10143037f,
    0.032005023f, -0.1352393f, -0.17875531f, -0.0821459f, -0.32302997f, -0.14855903f, 0.043693509f, 0.070536509f,
    0.18958519f, -0.12868036f, -0.21396805f, -0.070420869f, 0.090822972f, 0.10507599f, 0.21631341f, 0.03218947f,
    -0.29420537f, 0.17542541f, -0.23161672f, -0.098551311f, -0.14936292f, 0.20365781f, -0.11371863f, -0.097730651f,
    -0.37905884f, 0.29748371f, -0.30709705f, -0.42749763f, -0.28367329f, 0.098189667f, 0.048351791f, 0.23696478f,
    -0.054645222f, -0.21429458f, -0.28803703f, -0.011740041f, -0.029575177f, -0.12333287f, 0.15656388f, 0.20186438f,
    -0.083929427f, 0.14843854f, 0.095292442f, -0.16385123f, 0.11574672f, -0.052421f, 0.31740496f, -0.15495689f,
    -0.055708051f, 0.14494014f, -0.0308157f, -0.11967814f, 0.081064567f, 0.12214594f, -0.1879244f, 0.16189571f,
    0.047950465f, -0.057085648f, -0.21820192f, -0.1322414f, -0.1757251f, -0.0092248786f, -0.042756684f, 0.12869412f,
    0.14988992f, -0.037124291f, -0.018643117f, 0.083255805f, 0.28045878f, -0.0035661701f, -0.10917494f, 0.30126908f,
    -0.12635401f, -0.15380059f, 0.12661088f, -0.058213528f, 0.060460441f, 0.1101391f, -0.26068699f, -0.072497971f,
    -0.10721745f, -0.12757277f, -0.27369437f, -0.39302289f, -0.24541417f, -0.02760422f, -0.078385584f, 0.051943142f,
    -0.14521012f, -0.15467218f, 0.14498714f, -0.32154968f, 0.16541107f, 0.24803613f, -0.06951043f, -0.10058138f,
    -0.19533761f, 0.18982875f, 0.29177353f, 0.29982713f, 0.0040157307f, 0.055533987f, 0.06232322f, 0.18340592f,
    -0.19804175f, -0.14149117f, -0.048999764f, 0.2507326f, 0.094282553f, -0.27315202f, 0.089900419f, -0.3620753f,
    -0.20119816f, 0.0022401134f, -0.31441101f, -0.088827573f, -0.1198417f, 0.27374214f, -0.14693771f, -0.091152035f,
    0.099496298f, 0.14767271f, -0.40009132f, -0.38468936f, -0.17648068f, -0.22783203f, -0.080252372f, -0.087979741f,
    -0.29894555f, -0.061400276f, 0.022100946f, -0.25263444f, -0.27522385f, -0.05222483f, -0.059589975f, 0.050778195f,
    -0.12897366f, 0.20146641f, 0.11732261f, -0.055910349f, -0.23868749f, 0.1585027f, 0.17445695f, 0.11372828f,
    -0.38391969f, 0.15607885f, 0.22436386f, 0.16934276f, 0.11731933f, 0.19493675f, 0.19527884f, 0.17990167f,
    0.22255462f, 0.19918865f, 0.063063435f, -0.13519464f, -0.24619941f, -0.22015285f, 0.051547639f, 0.07169354f,
    0.26842839f, -0.046169069f, 0.28249276f, 0.091821216f, 0.16470772f, -0.31026855f, 0.1071992f, 0.02664963f,
    0.28864834f, -0.086081766f, 0.12260991f, -0.02422878f, 0.011337462f, 0.050398763f, -0.21022159f, 0.05084572f,
    0.470902f, -0.16116491f, 0.038524382f, 0.092965975f, 0.17670308f, -0.093010217f, 0.069787316f, 0.1695127f,
    -0.054606289f, -0.15347505f, 0.37235901f, -0.038034782f, 0.26714358f, 0.18819772f, -0.029056851f, 0.15114889f,
    0.42453369f, -0.024737913f, 0.27607295f, 0.081820115f, 0.23264366f, -0.11882999f, 0.012173343f, -0.084528975f,
    0.22458963f, -0.056870103f, 0.015606471f, 0.20785888f, -0.1372302f, -0.17126003f, 0.30560333f, 0.067068398f,
    -0.2249006f, 0.20886345f, 0.053205159f, -0.060142122f, -0.00077358028f, 0.086170852f, -0.1036218f, 0.22654781f,
    0.2106778f, -0.033715092f, -0.27638549f, 0.042083036f, -0.027139505f, 0.022843178f, -0.087840535f, -0.1724032f,
    -0.10074459f, -0.17991357f, -0.059703581f, 0.094588511f, 0.023110017f, -0.10955048f, 0.24204247f, -0.0093013626f,
    -0.14462517f, 0.04509085f, 0.39353773f, 0.31469068f, 0.2447924f, -0.12993091f, 0.11767958f, -0.059606284f,
    -0.031864781f, -0.17920397f, -0.12843914f, -0.17922428f, 0.032903735f, 0.1436408f, -0.20780839f, 0.079121828f,
    0.15134928f, 0.17840028f, 0.0029211242f, 0.19657274f, 0.26501375f, 0.2471536f, 0.0013910776f, 0.0034506782f,
    0.038889922f, -0.23402867f, 0.050459184f, -0.25959042f, 0.006239315f, -0.14926614f, -0.11712385f, -0.13604258f,
    -0.064061023f, -0.22870928f, 0.087902136f, 0.43822274f, 0.14888269f, -0.29757899f, 0.24325466f, 0.19297244f,
    -0.1350102f, -0.14956217f, 0.13896482f, -0.29604831f, -0.080544151f, 0.16687469f, -0.29474139f, 0.10598845f,
    0.055931311f, -0.016917121f, -0.26189867f, 0.011615472f, -0.20223974f, -0.046520028f, 0.11528009f, 0.2323284f,
    0.31886345f, 0.21340099f, 0.2149028f, -0.23324248f, -0.11365334f, 0.32436755f, -0.28169638f, 0.19200557f,
    0.31818753f, -0.31335017f, -0.27582914f, -0.21395032f, -0.30822375f, -0.047190871f, -0.0059615439f, 0.26825896f,
    0.024595154f, -0.093499236f, -0.19862758f, 0.0020798231f, -0.16230002f, -0.082024828f, -0.63321143f, 0.74957156f,
    0.73430389f, -0.014984066f, -0.29347578f, -0.066825971f, -0.15375982f, 0.42906499f, -0.029114544f, 0.013215814f,
    -0.094039179f, 0.052686688f, 0.081137434f, 0.51125062f, 0.12809081f, -0.45306677f, -0.26569194f, 0.52710122f,
    0.48412293f, 0.043858018f, -0.38924754f, -0.27847177f, 0.20298238f, -0.14938192f, -0.19300699f, -0.26703167f,
    -0.27294394f, -0.12741989f, 0.20878169f, 0.47580111f, -0.26914492f, 0.14275031f, -0.54028547f, 0.83378273f,
    0.57547504f, -0.022651644f, -0.29855055f, -0.32999212f, -0.070890337f, 0.33717757f, 0.33924463f, -0.66621816f,
    -0.63212585f, 0.0084851263f, 0.15597996f, -0.12975819f, 0.19331641f, -0.072725415f, 0.67830521f, -0.3507548f,
    -0.34019798f, -0.05925452f, -0.091709495f, -0.14012599f, 0.13787451f, -0.21363214f, -0.37024146f, 0.056340743f,
    0.19552292f, 0.10722923f, -0.11261975f, 0.10113961f, 0.082726181f, -0.24974774f, -0.36624861f, 0.31985024f,
    0.0074106976f, -0.039058674f, -0.14222519f, -0.1146271f, -0.18843731f, 0.078926273f, -0.31834078f, 0.044017211f,
    -0.25823072f, -0.12983227f, 0.045377363f, -0.60145509f, -0.24730419f, 0.489806f, 0.7471149f, -0.39092028f,
    -0.69766468f, 0.011938188f, 0.069542669f, 0.38014707f, -0.20506658f, -0.24727114f, -0.48424274f, 0.89214903f,
    0.83006865f, -0.070395917f, 0.16269648f, 0.25963339f, -0.10035029f, 0.15293783f, 0.31638047f, 0.1522218f,
    -0.28588471f, -0.083400443f, 0.15617785f, 0.024968456f, 0.052510977f, -0.034851525f, -0.0097945817f, 0.46646062f,
    -0.032695796f, -0.43285349f, -0.16817282f, 0.43775928f, -0.085591853f, -0.024189873f, -0.1449157f, -0.10948516f,
    0.14675257f, -0.41709751f, -0.80211455f, -0.059587937f, -0.20899698f, -0.20451032f, -0.4419015f, 0.25672296f,
    0.62161475f, -0.23819779f, -0.30767882f, -0.29984704f, 0.19676505f, -0.66155088f, 0.59684497f, -0.039203942f,
    0.14997651f, 0.012672183f, 0.39205602f, -0.4082098f, -0.20048894f, 0.12015171f, 0.29449263f, -0.063978478f,
    -0.60715926f, 0.2773259f, 0.082631193f, 0.043099988f, -0.0071942601f, -0.11861917f, 0.064474501f, -0.053256691f,
    -0.070876807f, 0.060394928f, -0.080390528f, -0.18092842f, -0.031511776f, 0.017381728f, 1.0508487f, -0.0064740609f,
    -0.3459596f, 0.014561548f
};

__device__ __forceinline__ float m3_sigmoidf(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x)))
                       : (expf(x) / (1.0f + expf(x)));
}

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
) {
    // 2,312 bytes / 131,072 bytes = 1.7639% of 128 KB shared memory per CTA
    __shared__ float s_w[578];

    // Cooperative stride load across all threads in the block (safe for any blockDim.x)
    for (int idx = threadIdx.x; idx < 578; idx += blockDim.x) {
        s_w[idx] = c_m3_weights[idx];
    }
    __syncthreads();

    int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                + static_cast<int64_t>(threadIdx.x);
    if (tid >= N) {
        return;
    }

    // Load cell inputs and shift history window H_next[0..3] = H[1..4], H_next[4] = u
    float u_reg[4];
    float z_reg[4];
    float H_next[5][4];

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        u_reg[k] = u[static_cast<int64_t>(k) * N + tid];
        z_reg[k] = z[static_cast<int64_t>(k) * N + tid];
    }

    #pragma unroll
    for (int tau = 0; tau < 4; ++tau) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            H_next[tau][k] = H[static_cast<int64_t>((tau + 1) * 4 + k) * N + tid];
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        H_next[4][k] = u_reg[k];
    }

    // Stage 1: Rectified surprise gate
    // eps = s_w[0..3]
    float S[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float mu_k = 0.2f * (
            H_next[0][k] + H_next[1][k] + H_next[2][k] + H_next[3][k] + H_next[4][k]
        );
        float diff = u_reg[k] - mu_k - s_w[0 + k];
        S[k] = (diff > 0.0f) ? diff : 0.0f;
    }

    // Stage 2: 2-head P1-A 1D metric band-pass temporal attention
    float zu[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        zu[k] = z_reg[k];
        zu[4 + k] = u_reg[k];
    }

    float C[4];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int q_off = (m == 0) ? 14 : 23;
        const int qb_off = (m == 0) ? 22 : 31;
        const int k_off = (m == 0) ? 32 : 37;
        const int kb_off = (m == 0) ? 36 : 41;
        const int v_off = (m == 0) ? 42 : 52;
        const int vb_off = (m == 0) ? 50 : 60;
        const float gamma_m = s_w[4 + m];

        float q_m = s_w[qb_off];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            q_m += s_w[q_off + j] * zu[j];
        }

        float logits[5];
        float l_max = -1.0e30f;
        #pragma unroll
        for (int tau = 0; tau < 5; ++tau) {
            float k_mt = s_w[kb_off];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                k_mt += s_w[k_off + j] * H_next[tau][j];
            }
            float d = q_m - k_mt;
            float l_val = -gamma_m * d * d;
            logits[tau] = l_val;
            if (l_val > l_max) {
                l_max = l_val;
            }
        }

        float a[5];
        float a_sum = 0.0f;
        #pragma unroll
        for (int tau = 0; tau < 5; ++tau) {
            a[tau] = expf(logits[tau] - l_max);
            a_sum += a[tau];
        }
        float inv_sum = 1.0f / a_sum;

        float c0 = 0.0f;
        float c1 = 0.0f;
        #pragma unroll
        for (int tau = 0; tau < 5; ++tau) {
            float alpha = a[tau] * inv_sum;
            float v0 = s_w[vb_off + 0];
            float v1 = s_w[vb_off + 1];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v0 += s_w[v_off + j] * H_next[tau][j];
                v1 += s_w[v_off + 4 + j] * H_next[tau][j];
            }
            c0 += alpha * v0;
            c1 += alpha * v1;
        }
        C[m * 2 + 0] = c0;
        C[m * 2 + 1] = c1;
    }

    // Stage 3: Bias-free surprise-modulated context injection (W_s at 62..77)
    float A_surp[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc += s_w[62 + r * 4 + j] * S[j];
        }
        A_surp[r] = tanhf(acc) * C[r];
    }

    // Stage 4: Dissipative latent state ODE update
    // e = [u, C, A_surp, z] in R^16
    float e[16];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        e[0 + k] = u_reg[k];
        e[4 + k] = C[k];
        e[8 + k] = A_surp[k];
        e[12 + k] = z_reg[k];
    }

    float h_state[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        float acc = s_w[334 + r];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc += s_w[78 + r * 16 + j] * e[j];
        }
        h_state[r] = tanhf(acc);
    }

    float phi_e[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float acc = s_w[414 + r];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc += s_w[350 + r * 16 + j] * h_state[j];
        }
        phi_e[r] = tanhf(acc);
    }

    float z_next[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float az_k = s_w[6 + k];
        float lam_k = s_w[10 + k];
        if (use_exp_euler != 0) {
            float x_lam = lam_k * dt;
            float decay = expf(-x_lam);
            float phi_scale = (x_lam > 1.0e-6f)
                ? (-expm1f(-x_lam) / fmaxf(lam_k, 1.0e-12f))
                : (dt * (1.0f - 0.5f * x_lam + (x_lam * x_lam) / 6.0f));
            z_next[k] = decay * z_reg[k] + phi_scale * (az_k * phi_e[k]);
        } else {
            z_next[k] = z_reg[k] + dt * (-lam_k * z_reg[k] + az_k * phi_e[k]);
        }
    }

    // Stage 5: Physics-locked phenotypic readout head
    float zu_next[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        zu_next[k] = z_next[k];
        zu_next[4 + k] = u_reg[k];
    }

    float rh[12];
    #pragma unroll
    for (int r = 0; r < 12; ++r) {
        float acc = s_w[514 + r];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc += s_w[418 + r * 8 + j] * zu_next[j];
        }
        rh[r] = tanhf(acc);
    }

    float ro_logits[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float acc = s_w[574 + r];
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            acc += s_w[526 + r * 12 + j] * rh[j];
        }
        ro_logits[r] = acc;
    }

    // Write shifted history H_out[5, 4, N], z_out[4, N], and clamped phenotypic rates
    #pragma unroll
    for (int tau = 0; tau < 5; ++tau) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            H_out[static_cast<int64_t>(tau * 4 + k) * N + tid] = H_next[tau][k];
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        z_out[static_cast<int64_t>(k) * N + tid] = z_next[k];
    }

    V_max_out[tid] = V_max_cap * m3_sigmoidf(ro_logits[0]);
    r_prol_out[tid] = r_prol_cap * m3_sigmoidf(ro_logits[1]);
    r_death_out[tid] = r_death_cap * m3_sigmoidf(ro_logits[2]);
    chi_out[tid] = chi_cap * tanhf(ro_logits[3]);
}

extern "C" cudaError_t upload_m3_weights(const float* h_weights_578) {
    return cudaMemcpyToSymbol(c_m3_weights, h_weights_578, M3_WEIGHT_BYTES);
}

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
    int use_exp_euler = 1,
    float V_max_cap = 0.00400000f,
    float r_prol_cap = 0.60000000f,
    float r_death_cap = 0.80000000f,
    float chi_cap = 0.15000000f,
    int block_size = 256,
    cudaStream_t stream = nullptr
) {
    if (N <= 0) {
        return cudaSuccess;
    }
    const int threads = (block_size > 0) ? block_size : 256;
    const int blocks = static_cast<int>((N + threads - 1) / threads);
    m3_tan_cell_fused_kernel<<<blocks, threads, 0, stream>>>(
        d_u, d_z, d_H, d_z_out, d_H_out,
        d_V_max_out, d_r_prol_out, d_r_death_out, d_chi_out,
        N, dt, use_exp_euler,
        V_max_cap, r_prol_cap, r_death_cap, chi_cap
    );
    return cudaGetLastError();
}
