extern "C" {

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
#else
    int s = c;
    s += (int)(signed char)(a & 0xFF) * (int)(signed char)(b & 0xFF);
    s += (int)(signed char)((a >> 8) & 0xFF) * (int)(signed char)((b >> 8) & 0xFF);
    s += (int)(signed char)((a >> 16) & 0xFF) * (int)(signed char)((b >> 16) & 0xFF);
    s += (int)(signed char)((a >> 24) & 0xFF) * (int)(signed char)((b >> 24) & 0xFF);
    return s;
#endif
}

__device__ __forceinline__ int dp4a_u32_s32(unsigned int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    int res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
#else
    int s = c;
    s += (int)(a & 0xFFu) * (int)(signed char)(b & 0xFF);
    s += (int)((a >> 8) & 0xFFu) * (int)(signed char)((b >> 8) & 0xFF);
    s += (int)((a >> 16) & 0xFFu) * (int)(signed char)((b >> 16) & 0xFF);
    s += (int)((a >> 24) & 0xFFu) * (int)(signed char)((b >> 24) & 0xFF);
    return s;
#endif
}

__device__ __forceinline__ unsigned int read_u32_2b(const unsigned char* p) {
    const unsigned short* p16 = (const unsigned short*)p;
    return (unsigned int)p16[0] | ((unsigned int)p16[1] << 16);
}

struct __align__(8) BlockQ8_1 {
    float d;
    float s;
    int qs[8];
};

__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ unsigned short read_u16(const unsigned char* p) {
    return (unsigned short)p[0] | ((unsigned short)p[1] << 8);
}

__device__ __forceinline__ unsigned int read_u32(const unsigned char* p) {
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8)
         | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}

__device__ __constant__ signed char KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __constant__ unsigned int IQ3S_GRID[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u
};

__device__ __forceinline__ int apply_iq3s_signs(unsigned int grid_val, unsigned int s4) {
    int b0 = (int)(grid_val & 0xFFu);        if (s4 & 1u) b0 = -b0;
    int b1 = (int)((grid_val >> 8) & 0xFFu); if (s4 & 2u) b1 = -b1;
    int b2 = (int)((grid_val >> 16) & 0xFFu);if (s4 & 4u) b2 = -b2;
    int b3 = (int)((grid_val >> 24) & 0xFFu);if (s4 & 8u) b3 = -b3;
    return (int)(((unsigned int)(unsigned char)(signed char)b0)
               | (((unsigned int)(unsigned char)(signed char)b1) << 8)
               | (((unsigned int)(unsigned char)(signed char)b2) << 16)
               | (((unsigned int)(unsigned char)(signed char)b3) << 24));
}

__device__ __forceinline__ int pack_iq4nl_4(unsigned int nibs) {
    unsigned int b0 = (unsigned char)KVALUES_IQ4NL[nibs & 0xFu];
    unsigned int b1 = (unsigned char)KVALUES_IQ4NL[(nibs >> 8) & 0xFu];
    unsigned int b2 = (unsigned char)KVALUES_IQ4NL[(nibs >> 16) & 0xFu];
    unsigned int b3 = (unsigned char)KVALUES_IQ4NL[(nibs >> 24) & 0xFu];
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ void get_scale_min_k4(int j, const unsigned char* q, unsigned char* sc, unsigned char* mn) {
    if (j < 4) {
        *sc = q[j] & 63;
        *mn = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *mn = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float apply_act(float g, unsigned int mode) {
    if (mode == 0u) {
        const float c = 0.7978845608028654f;
        return 0.5f * g * (1.0f + tanhf(c * (g + 0.044715f * g * g * g)));
    }
    return g / (1.0f + expf(-g));
}

// Vectorized coalesced warp-level dot product between `xrow[K]` and `wrow[row_bytes]`.
// Supports F32 (qtype==0), F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K.
__device__ __forceinline__ float dot_quant_warp(
    const float* __restrict__ xrow,
    const unsigned char* __restrict__ wrow,
    unsigned int K,
    unsigned int qtype,
    unsigned int tid
) {
    float sum = 0.0f;

    if (qtype == 2u) {
        // Q4_0: 4 lanes per 32-weight block (8 blocks/iter), 2x u16 aligned loads + 2x float4 loads
        unsigned int nb = K / 32u;
        unsigned int grp = tid >> 2;
        unsigned int lane4 = (tid & 3u) * 4u;
        for (unsigned int b = grp; b < nb; b += 8u) {
            const unsigned char* blk = wrow + (size_t)b * 18u;
            float d = f16_to_f32(*(const unsigned short*)blk);
            unsigned short u0 = *(const unsigned short*)(blk + 2u + lane4);
            unsigned short u1 = *(const unsigned short*)(blk + 4u + lane4);
            unsigned int q4 = (unsigned int)u0 | ((unsigned int)u1 << 16);
            const float* xb = xrow + b * 32u;
            float4 xlo = *(const float4*)(xb + lane4);
            float4 xhi = *(const float4*)(xb + 16u + lane4);
            float bsum = 0.0f;
            bsum = fmaf(xlo.x, (float)((int)((q4      ) & 0xFu) - 8), bsum);
            bsum = fmaf(xlo.y, (float)((int)((q4 >>  8) & 0xFu) - 8), bsum);
            bsum = fmaf(xlo.z, (float)((int)((q4 >> 16) & 0xFu) - 8), bsum);
            bsum = fmaf(xlo.w, (float)((int)((q4 >> 24) & 0xFu) - 8), bsum);
            bsum = fmaf(xhi.x, (float)((int)((q4 >>  4) & 0xFu) - 8), bsum);
            bsum = fmaf(xhi.y, (float)((int)((q4 >> 12) & 0xFu) - 8), bsum);
            bsum = fmaf(xhi.z, (float)((int)((q4 >> 20) & 0xFu) - 8), bsum);
            bsum = fmaf(xhi.w, (float)((int)((q4 >> 28) & 0xFu) - 8), bsum);
            sum = fmaf(bsum, d, sum);
        }
    } else if (qtype == 8u) {
        // Q8_0: 8 lanes per 32-weight block (4 blocks/iter), 2x u16 aligned loads + float4, zero shuffles!
        unsigned int nb = K / 32u;
        unsigned int grp = tid >> 3;
        unsigned int lane4 = (tid & 7u) * 4u;
        for (unsigned int b = grp; b < nb; b += 4u) {
            const unsigned char* blk = wrow + (size_t)b * 34u;
            float d = f16_to_f32(*(const unsigned short*)blk);
            unsigned short u0 = *(const unsigned short*)(blk + 2u + lane4);
            unsigned short u1 = *(const unsigned short*)(blk + 4u + lane4);
            float4 xv = *(const float4*)(xrow + b * 32u + lane4);
            float q0 = (float)(signed char)(u0 & 0xFFu);
            float q1 = (float)(signed char)(u0 >> 8);
            float q2 = (float)(signed char)(u1 & 0xFFu);
            float q3 = (float)(signed char)(u1 >> 8);
            float bsum = fmaf(xv.x, q0, fmaf(xv.y, q1, fmaf(xv.z, q2, xv.w * q3)));
            sum = fmaf(bsum, d, sum);
        }
    } else if (qtype == 0u) {
        // F32: float4 vectorized when K % 4 == 0 and pointers are 16-byte aligned
        const float* wp = (const float*)wrow;
        if ((K & 3u) == 0u && (((size_t)xrow & 15u) == 0u) && (((size_t)wp & 15u) == 0u)) {
            unsigned int k4 = K >> 2;
            const float4* xp4 = (const float4*)xrow;
            const float4* wp4 = (const float4*)wp;
            for (unsigned int i = tid; i < k4; i += 32u) {
                float4 xv = xp4[i];
                float4 wv = wp4[i];
                sum = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, sum))));
            }
        } else {
            for (unsigned int k = tid; k < K; k += 32u) {
                sum = fmaf(xrow[k], wp[k], sum);
            }
        }
    } else if (qtype == 1u) {
        const unsigned short* wp = (const unsigned short*)wrow;
        for (unsigned int k = tid; k < K; k += 32u) {
            sum = fmaf(xrow[k], f16_to_f32(wp[k]), sum);
        }
    } else if (qtype == 30u) {
        const unsigned short* wp = (const unsigned short*)wrow;
        for (unsigned int k = tid; k < K; k += 32u) {
            sum = fmaf(xrow[k], bf16_to_f32(wp[k]), sum);
        }
    } else if (qtype == 3u) {
        unsigned int nb = K / 32u;
        unsigned int half = tid >> 4;
        unsigned int l16 = tid & 15u;
        for (unsigned int b = half; b < nb; b += 2u) {
            const unsigned char* blk = wrow + (size_t)b * 20u;
            float d = f16_to_f32(read_u16(blk));
            float m = f16_to_f32(read_u16(blk + 2u));
            unsigned char q = blk[4u + l16];
            const float* xb = xrow + b * 32u;
            sum = fmaf(xb[l16], (float)(q & 0xFu) * d + m, sum);
            sum = fmaf(xb[l16 + 16u], (float)(q >> 4) * d + m, sum);
        }
    } else if (qtype == 6u) {
        unsigned int nb = K / 32u;
        unsigned int half = tid >> 4;
        unsigned int l16 = tid & 15u;
        for (unsigned int b = half; b < nb; b += 2u) {
            const unsigned char* blk = wrow + (size_t)b * 22u;
            float d = f16_to_f32(read_u16(blk));
            unsigned int qh = read_u32(blk + 2u);
            unsigned char q = blk[6u + l16];
            const float* xb = xrow + b * 32u;
            unsigned int xh0 = ((qh >> l16) & 1u) << 4;
            unsigned int xh1 = ((qh >> (l16 + 16u)) & 1u) << 4;
            float bsum = fmaf(
                xb[l16],
                (float)((int)((q & 0xFu) | xh0) - 16),
                xb[l16 + 16u] * (float)((int)((q >> 4) | xh1) - 16)
            );
            sum = fmaf(bsum, d, sum);
        }
    } else if (qtype == 7u) {
        unsigned int nb = K / 32u;
        unsigned int half = tid >> 4;
        unsigned int l16 = tid & 15u;
        for (unsigned int b = half; b < nb; b += 2u) {
            const unsigned char* blk = wrow + (size_t)b * 24u;
            float d = f16_to_f32(read_u16(blk));
            float m = f16_to_f32(read_u16(blk + 2u));
            unsigned int qh = read_u32(blk + 4u);
            unsigned char q = blk[8u + l16];
            const float* xb = xrow + b * 32u;
            unsigned int xh0 = ((qh >> l16) & 1u) << 4;
            unsigned int xh1 = ((qh >> (l16 + 16u)) & 1u) << 4;
            sum = fmaf(xb[l16], (float)((q & 0xFu) | xh0) * d + m, sum);
            sum = fmaf(xb[l16 + 16u], (float)((q >> 4) | xh1) * d + m, sum);
        }
    } else if (qtype == 12u) {
        unsigned int nb = K / 256u;
        for (unsigned int b = 0u; b < nb; ++b) {
            const unsigned char* blk = wrow + (size_t)b * 144u;
            float d = f16_to_f32(read_u16(blk));
            float dmin = f16_to_f32(read_u16(blk + 2u));
            const unsigned char* scales = blk + 4u;
            const unsigned char* qs = blk + 16u;
            const float* xb = xrow + b * 256u;
            for (int g = 0; g < 4; ++g) {
                unsigned char sc1, m1, sc2, m2;
                get_scale_min_k4(g * 2, scales, &sc1, &m1);
                get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
                float d1 = d * sc1, min1 = dmin * m1;
                float d2 = d * sc2, min2 = dmin * m2;
                unsigned char q = qs[g * 32 + tid];
                int j = g * 64;
                sum = fmaf(xb[j + tid], d1 * (q & 0xFu) - min1, sum);
                sum = fmaf(xb[j + 32 + tid], d2 * (q >> 4) - min2, sum);
            }
        }
    } else if (qtype == 13u) {
        unsigned int nb = K / 256u;
        for (unsigned int b = 0u; b < nb; ++b) {
            const unsigned char* blk = wrow + (size_t)b * 176u;
            float d = f16_to_f32(read_u16(blk));
            float dmin = f16_to_f32(read_u16(blk + 2u));
            const unsigned char* scales = blk + 4u;
            const unsigned char* qh = blk + 16u;
            const unsigned char* qs = blk + 48u;
            const float* xb = xrow + b * 256u;
            unsigned char qhb = qh[tid];
            unsigned char u1 = 1u, u2 = 2u;
            for (int g = 0; g < 4; ++g) {
                unsigned char sc1, m1, sc2, m2;
                get_scale_min_k4(g * 2, scales, &sc1, &m1);
                get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
                float d1 = d * sc1, min1 = dmin * m1;
                float d2 = d * sc2, min2 = dmin * m2;
                unsigned char q = qs[g * 32 + tid];
                unsigned char h1 = (qhb & u1) ? 16u : 0u;
                unsigned char h2 = (qhb & u2) ? 16u : 0u;
                int j = g * 64;
                sum = fmaf(xb[j + tid], d1 * ((q & 0xFu) + h1) - min1, sum);
                sum = fmaf(xb[j + 32 + tid], d2 * ((q >> 4) + h2) - min2, sum);
                u1 <<= 2; u2 <<= 2;
            }
        }
    } else if (qtype == 14u) {
        unsigned int nb = K / 256u;
        int is = (int)(tid >> 4);
        for (unsigned int b = 0u; b < nb; ++b) {
            const unsigned char* blk = wrow + (size_t)b * 210u;
            const unsigned char* ql = blk;
            const unsigned char* qh = blk + 128u;
            const signed char* sc = (const signed char*)(blk + 192u);
            float d = f16_to_f32(read_u16(blk + 208u));
            const float* xb = xrow + b * 256u;
            for (int n = 0; n < 256; n += 128) {
                unsigned char qhb = qh[tid];
                unsigned char ql0 = ql[tid];
                unsigned char ql1 = ql[tid + 32u];
                int q1 = (int)((ql0 & 0xFu) | ((qhb & 3u) << 4)) - 32;
                int q2 = (int)((ql1 & 0xFu) | (((qhb >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql0 >> 4) | (((qhb >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql1 >> 4) | (((qhb >> 6) & 3u) << 4)) - 32;
                sum = fmaf(xb[n + tid],       d * sc[is]     * q1, sum);
                sum = fmaf(xb[n + tid + 32u], d * sc[is + 2] * q2, sum);
                sum = fmaf(xb[n + tid + 64u], d * sc[is + 4] * q3, sum);
                sum = fmaf(xb[n + tid + 96u], d * sc[is + 6] * q4, sum);
                ql += 64; qh += 32; sc += 8;
            }
        }
    } else if (qtype == 11u) {
        // Q3_K: 256 weights / 110 bytes (hmask[32], qs[64], scales[12], f16 d[2])
        unsigned int nb = K / 256u;
        const unsigned int kmask1 = 0x03030303u;
        const unsigned int kmask2 = 0x0F0F0F0Fu;
        for (unsigned int b = 0u; b < nb; ++b) {
            const unsigned char* blk = wrow + (size_t)b * 110u;
            const unsigned char* hmask = blk;
            const unsigned char* qs = blk + 32u;
            const unsigned char* sc_raw = blk + 96u;
            float d = f16_to_f32(read_u16(blk + 108u));
            unsigned int a0 = read_u32(sc_raw);
            unsigned int a1 = read_u32(sc_raw + 4u);
            unsigned int tmp = read_u32(sc_raw + 8u);
            unsigned int sw[4];
            sw[0] = (a0 & kmask2) | ((tmp & kmask1) << 4);
            sw[1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
            sw[2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            sw[3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            const unsigned char* sc_bytes = (const unsigned char*)sw;
            const float* xb = xrow + b * 256u;
            unsigned char hm = hmask[tid];
            unsigned int sub = tid >> 4; // 0 or 1
            for (unsigned int half = 0u; half < 2u; ++half) {
                unsigned char qb = qs[half * 32u + tid];
                for (unsigned int g = 0u; g < 4u; ++g) {
                    unsigned char m = (unsigned char)(1u << (half * 4u + g));
                    int qv = (int)((qb >> (g * 2u)) & 3u) - ((hm & m) ? 0 : 4);
                    int sc = (int)sc_bytes[half * 8u + g * 2u + sub] - 32;
                    sum = fmaf(xb[half * 128u + g * 32u + tid], d * (float)(sc * qv), sum);
                }
            }
        }
    } else if (qtype == 20u) {
        // IQ4_NL: 32 weights / 18 bytes (f16 d[2], qs[16])
        unsigned int nb = K / 32u;
        unsigned int grp = tid >> 2;
        unsigned int lane4 = (tid & 3u) * 4u;
        for (unsigned int b = grp; b < nb; b += 8u) {
            const unsigned char* blk = wrow + (size_t)b * 18u;
            float d = f16_to_f32(*(const unsigned short*)blk);
            unsigned int q4 = read_u32_2b(blk + 2u + lane4);
            const float* xb = xrow + b * 32u;
            float4 xlo = *(const float4*)(xb + lane4);
            float4 xhi = *(const float4*)(xb + 16u + lane4);
            float bsum = 0.0f;
            bsum = fmaf(xlo.x, (float)KVALUES_IQ4NL[(q4      ) & 0xFu], bsum);
            bsum = fmaf(xlo.y, (float)KVALUES_IQ4NL[(q4 >>  8) & 0xFu], bsum);
            bsum = fmaf(xlo.z, (float)KVALUES_IQ4NL[(q4 >> 16) & 0xFu], bsum);
            bsum = fmaf(xlo.w, (float)KVALUES_IQ4NL[(q4 >> 24) & 0xFu], bsum);
            bsum = fmaf(xhi.x, (float)KVALUES_IQ4NL[(q4 >>  4) & 0xFu], bsum);
            bsum = fmaf(xhi.y, (float)KVALUES_IQ4NL[(q4 >> 12) & 0xFu], bsum);
            bsum = fmaf(xhi.z, (float)KVALUES_IQ4NL[(q4 >> 20) & 0xFu], bsum);
            bsum = fmaf(xhi.w, (float)KVALUES_IQ4NL[(q4 >> 28) & 0xFu], bsum);
            sum = fmaf(bsum, d, sum);
        }
    } else if (qtype == 23u) {
        // IQ4_XS: 256 weights / 136 bytes (f16 d[2], u16 scales_h, u8 scales_l[4], qs[128])
        unsigned int nb = K / 256u;
        unsigned int ib = tid >> 2;
        unsigned int lane4 = (tid & 3u) * 4u;
        for (unsigned int b = 0u; b < nb; ++b) {
            const unsigned char* blk = wrow + (size_t)b * 136u;
            float d = f16_to_f32(read_u16(blk));
            unsigned short sh = read_u16(blk + 2u);
            unsigned char sl = blk[4u + (ib >> 1)];
            int ls = (int)((sl >> (4u * (ib & 1u))) & 0xFu) | (((int)((sh >> (2u * ib)) & 3u)) << 4);
            float dl = d * (float)(ls - 32);
            unsigned int q4 = read_u32_2b(blk + 8u + ib * 16u + lane4);
            const float* xb = xrow + b * 256u + ib * 32u;
            float4 xlo = *(const float4*)(xb + lane4);
            float4 xhi = *(const float4*)(xb + 16u + lane4);
            float bsum = 0.0f;
            bsum = fmaf(xlo.x, (float)KVALUES_IQ4NL[(q4      ) & 0xFu], bsum);
            bsum = fmaf(xlo.y, (float)KVALUES_IQ4NL[(q4 >>  8) & 0xFu], bsum);
            bsum = fmaf(xlo.z, (float)KVALUES_IQ4NL[(q4 >> 16) & 0xFu], bsum);
            bsum = fmaf(xlo.w, (float)KVALUES_IQ4NL[(q4 >> 24) & 0xFu], bsum);
            bsum = fmaf(xhi.x, (float)KVALUES_IQ4NL[(q4 >>  4) & 0xFu], bsum);
            bsum = fmaf(xhi.y, (float)KVALUES_IQ4NL[(q4 >> 12) & 0xFu], bsum);
            bsum = fmaf(xhi.z, (float)KVALUES_IQ4NL[(q4 >> 20) & 0xFu], bsum);
            bsum = fmaf(xhi.w, (float)KVALUES_IQ4NL[(q4 >> 28) & 0xFu], bsum);
            sum = fmaf(bsum, dl, sum);
        }
    } else if (qtype == 10u) {
        // Q2_K: 256 weights / 84 bytes (scales[16], qs[64], f16 d[2], f16 dmin[2])
        unsigned int nb = K / 256u;
        unsigned int sub = tid >> 4;
        for (unsigned int b = 0u; b < nb; ++b) {
            const unsigned char* blk = wrow + (size_t)b * 84u;
            const unsigned char* scales = blk;
            const unsigned char* qs = blk + 16u;
            float d = f16_to_f32(read_u16(blk + 80u));
            float dmin = f16_to_f32(read_u16(blk + 82u));
            const float* xb = xrow + b * 256u;
            for (unsigned int half = 0u; half < 2u; ++half) {
                unsigned char qb = qs[half * 32u + tid];
                for (unsigned int g = 0u; g < 4u; ++g) {
                    unsigned char sc = scales[half * 8u + g * 2u + sub];
                    float dl = d * (float)(sc & 0xFu);
                    float ml = dmin * (float)(sc >> 4);
                    int qv = (int)((qb >> (g * 2u)) & 3u);
                    sum = fmaf(xb[half * 128u + g * 32u + tid], dl * (float)qv - ml, sum);
                }
            }
        }
    } else if (qtype == 21u) {
        // IQ3_S: 256 weights / 110 bytes (f16 d[2], qs[64], qh[8], signs[32], scales[4])
        unsigned int nb = K / 256u;
        unsigned int ib32 = tid >> 2;
        unsigned int l = tid & 3u;
        for (unsigned int b = 0u; b < nb; ++b) {
            const unsigned char* blk = wrow + (size_t)b * 110u;
            float d = f16_to_f32(read_u16(blk));
            const unsigned char* qs = blk + 2u;
            const unsigned char* qh = blk + 66u;
            const unsigned char* signs = blk + 74u;
            const unsigned char* scales = blk + 106u;
            unsigned char sc_byte = scales[ib32 >> 1];
            int sc4 = (ib32 & 1u) ? (int)(sc_byte >> 4) : (int)(sc_byte & 0xFu);
            float db = d * (float)(1 + 2 * sc4);
            unsigned int qhb = qh[ib32];
            unsigned int g1 = IQ3S_GRID[qs[ib32 * 8u + 2u * l] | ((qhb << (8u - 2u * l)) & 256u)];
            unsigned int g2 = IQ3S_GRID[qs[ib32 * 8u + 2u * l + 1u] | ((qhb << (7u - 2u * l)) & 256u)];
            unsigned char sb = signs[ib32 * 4u + l];
            const float* xb = xrow + b * 256u + ib32 * 32u + l * 8u;
            float bsum = 0.0f;
            #pragma unroll
            for (unsigned int j = 0u; j < 4u; ++j) {
                float w1 = (float)((g1 >> (j * 8u)) & 0xFFu) * ((sb & (1u << j)) ? -1.0f : 1.0f);
                float w2 = (float)((g2 >> (j * 8u)) & 0xFFu) * ((sb & (1u << (j + 4u))) ? -1.0f : 1.0f);
                bsum = fmaf(xb[j], w1, bsum);
                bsum = fmaf(xb[j + 4u], w2, bsum);
            }
            sum = fmaf(bsum, db, sum);
        }
    }

    return warp_sum(sum);
}

// Compute TWO dot products sharing the same `xrow` load (halves X traffic & loop overhead!).
__device__ __forceinline__ void dot_quant_warp_pair(
    const float* __restrict__ xrow,
    const unsigned char* __restrict__ wrow0,
    const unsigned char* __restrict__ wrow1,
    unsigned int K,
    unsigned int qtype,
    unsigned int tid,
    float* out0,
    float* out1
) {
    if (qtype == 2u) {
        unsigned int nb = K / 32u;
        unsigned int grp = tid >> 2;
        unsigned int lane4 = (tid & 3u) * 4u;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (unsigned int b = grp; b < nb; b += 8u) {
            const float* xb = xrow + b * 32u;
            float4 xlo = *(const float4*)(xb + lane4);
            float4 xhi = *(const float4*)(xb + 16u + lane4);

            const unsigned char* blk0 = wrow0 + (size_t)b * 18u;
            float d0 = f16_to_f32(*(const unsigned short*)blk0);
            unsigned int q0 = (unsigned int)(*(const unsigned short*)(blk0 + 2u + lane4))
                            | ((unsigned int)(*(const unsigned short*)(blk0 + 4u + lane4)) << 16);
            float b0 = 0.0f;
            b0 = fmaf(xlo.x, (float)((int)((q0      ) & 0xFu) - 8), b0);
            b0 = fmaf(xlo.y, (float)((int)((q0 >>  8) & 0xFu) - 8), b0);
            b0 = fmaf(xlo.z, (float)((int)((q0 >> 16) & 0xFu) - 8), b0);
            b0 = fmaf(xlo.w, (float)((int)((q0 >> 24) & 0xFu) - 8), b0);
            b0 = fmaf(xhi.x, (float)((int)((q0 >>  4) & 0xFu) - 8), b0);
            b0 = fmaf(xhi.y, (float)((int)((q0 >> 12) & 0xFu) - 8), b0);
            b0 = fmaf(xhi.z, (float)((int)((q0 >> 20) & 0xFu) - 8), b0);
            b0 = fmaf(xhi.w, (float)((int)((q0 >> 28) & 0xFu) - 8), b0);
            sum0 = fmaf(b0, d0, sum0);

            const unsigned char* blk1 = wrow1 + (size_t)b * 18u;
            float d1 = f16_to_f32(*(const unsigned short*)blk1);
            unsigned int q1 = (unsigned int)(*(const unsigned short*)(blk1 + 2u + lane4))
                            | ((unsigned int)(*(const unsigned short*)(blk1 + 4u + lane4)) << 16);
            float b1 = 0.0f;
            b1 = fmaf(xlo.x, (float)((int)((q1      ) & 0xFu) - 8), b1);
            b1 = fmaf(xlo.y, (float)((int)((q1 >>  8) & 0xFu) - 8), b1);
            b1 = fmaf(xlo.z, (float)((int)((q1 >> 16) & 0xFu) - 8), b1);
            b1 = fmaf(xlo.w, (float)((int)((q1 >> 24) & 0xFu) - 8), b1);
            b1 = fmaf(xhi.x, (float)((int)((q1 >>  4) & 0xFu) - 8), b1);
            b1 = fmaf(xhi.y, (float)((int)((q1 >> 12) & 0xFu) - 8), b1);
            b1 = fmaf(xhi.z, (float)((int)((q1 >> 20) & 0xFu) - 8), b1);
            b1 = fmaf(xhi.w, (float)((int)((q1 >> 28) & 0xFu) - 8), b1);
            sum1 = fmaf(b1, d1, sum1);
        }
        *out0 = warp_sum(sum0);
        *out1 = warp_sum(sum1);
        return;
    }
    if (qtype == 8u) {
        unsigned int nb = K / 32u;
        unsigned int grp = tid >> 3;
        unsigned int lane4 = (tid & 7u) * 4u;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (unsigned int b = grp; b < nb; b += 4u) {
            float4 xv = *(const float4*)(xrow + b * 32u + lane4);

            const unsigned char* blk0 = wrow0 + (size_t)b * 34u;
            float d0 = f16_to_f32(*(const unsigned short*)blk0);
            unsigned short a0 = *(const unsigned short*)(blk0 + 2u + lane4);
            unsigned short a1 = *(const unsigned short*)(blk0 + 4u + lane4);
            float b0 = fmaf(xv.x, (float)(signed char)(a0 & 0xFFu),
                       fmaf(xv.y, (float)(signed char)(a0 >> 8),
                       fmaf(xv.z, (float)(signed char)(a1 & 0xFFu),
                            xv.w * (float)(signed char)(a1 >> 8))));
            sum0 = fmaf(b0, d0, sum0);

            const unsigned char* blk1 = wrow1 + (size_t)b * 34u;
            float d1 = f16_to_f32(*(const unsigned short*)blk1);
            unsigned short c0 = *(const unsigned short*)(blk1 + 2u + lane4);
            unsigned short c1 = *(const unsigned short*)(blk1 + 4u + lane4);
            float b1 = fmaf(xv.x, (float)(signed char)(c0 & 0xFFu),
                       fmaf(xv.y, (float)(signed char)(c0 >> 8),
                       fmaf(xv.z, (float)(signed char)(c1 & 0xFFu),
                            xv.w * (float)(signed char)(c1 >> 8))));
            sum1 = fmaf(b1, d1, sum1);
        }
        *out0 = warp_sum(sum0);
        *out1 = warp_sum(sum1);
        return;
    }
    if (qtype == 0u && (K & 3u) == 0u
        && (((size_t)xrow & 15u) == 0u)
        && (((size_t)wrow0 & 15u) == 0u)
        && (((size_t)wrow1 & 15u) == 0u)) {
        unsigned int k4 = K >> 2;
        const float4* xp4 = (const float4*)xrow;
        const float4* w0p4 = (const float4*)wrow0;
        const float4* w1p4 = (const float4*)wrow1;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (unsigned int i = tid; i < k4; i += 32u) {
            float4 xv = xp4[i];
            float4 w0 = w0p4[i];
            float4 w1 = w1p4[i];
            sum0 = fmaf(xv.x, w0.x, fmaf(xv.y, w0.y, fmaf(xv.z, w0.z, fmaf(xv.w, w0.w, sum0))));
            sum1 = fmaf(xv.x, w1.x, fmaf(xv.y, w1.y, fmaf(xv.z, w1.z, fmaf(xv.w, w1.w, sum1))));
        }
        *out0 = warp_sum(sum0);
        *out1 = warp_sum(sum1);
        return;
    }
    *out0 = dot_quant_warp(xrow, wrow0, K, qtype, tid);
    *out1 = dot_quant_warp(xrow, wrow1, K, qtype, tid);
}

__global__ void matmul_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    __shared__ float tileA[16][16];
    __shared__ float tileB[16][16];
    unsigned int row = blockIdx.y * 16u + threadIdx.y;
    unsigned int col = blockIdx.x * 16u + threadIdx.x;
    float acc = 0.0f;
    unsigned int tiles = (K + 15u) / 16u;
    for (unsigned int t = 0u; t < tiles; ++t) {
        unsigned int kA = t * 16u + threadIdx.x;
        tileA[threadIdx.y][threadIdx.x] = (row < M && kA < K) ? A[row * K + kA] : 0.0f;
        unsigned int b_row = blockIdx.x * 16u + threadIdx.y;
        unsigned int kB = t * 16u + threadIdx.x;
        tileB[threadIdx.y][threadIdx.x] = (b_row < N && kB < K) ? B[b_row * K + kB] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(tileA[threadIdx.y][k], tileB[threadIdx.x][k], acc);
        }
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

__global__ void matvec_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= N) return;
    unsigned int tid = threadIdx.x;
    const float* wrow = W + (size_t)row * K;
    float sum = 0.0f;
    if ((K & 3u) == 0u && (((size_t)X & 15u) == 0u) && (((size_t)wrow & 15u) == 0u)) {
        unsigned int k4 = K >> 2;
        const float4* xp4 = (const float4*)X;
        const float4* wp4 = (const float4*)wrow;
        for (unsigned int i = tid; i < k4; i += 32u) {
            float4 xv = xp4[i];
            float4 wv = wp4[i];
            sum = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, sum))));
        }
    } else {
        for (unsigned int k = tid; k < K; k += 32u) {
            sum = fmaf(X[k], wrow[k], sum);
        }
    }
    sum = warp_sum(sum);
    if (tid == 0u) Y[row] = sum;
}

__global__ void matvec_quant(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int K,
    unsigned int qtype, unsigned int row_bytes
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    unsigned int m_idx = blockIdx.y;
    if (row >= N || m_idx >= M) return;

    unsigned int tid = threadIdx.x;
    const float* xrow = X + (size_t)m_idx * K;
    const unsigned char* wrow = W + (size_t)row * row_bytes;
    float sum = dot_quant_warp(xrow, wrow, K, qtype, tid);
    if (tid == 0u) Y[(size_t)m_idx * N + row] = sum;
}

// 2-row-per-warp single-token GEMV for Q4_0 / Q8_0 (halves X traffic and loop overhead).
__global__ void matvec_quant_2row(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K,
    unsigned int qtype, unsigned int row_bytes
) {
    unsigned int row0 = (blockIdx.x * 4u + threadIdx.y) * 2u;
    if (row0 >= N) return;
    unsigned int tid = threadIdx.x;
    const unsigned char* w0 = W + (size_t)row0 * row_bytes;
    if (row0 + 1u < N) {
        const unsigned char* w1 = w0 + (size_t)row_bytes;
        float s0, s1;
        dot_quant_warp_pair(X, w0, w1, K, qtype, tid, &s0, &s1);
        if (tid == 0u) {
            Y[row0] = s0;
            Y[row0 + 1u] = s1;
        }
    } else {
        float s0 = dot_quant_warp(X, w0, K, qtype, tid);
        if (tid == 0u) Y[row0] = s0;
    }
}

// ============================================================================
// 128-bit Coalesced SMEM-Staged Exact-F32 GEMV / MLP / MoE Kernels
// ============================================================================

__device__ __forceinline__ void load_tile_coalesced(
    const unsigned char* __restrict__ src,
    uint4* __restrict__ dst_smem,
    unsigned int nbytes,
    unsigned int tid
) {
    if ((((size_t)src & 15u) == 0u) && ((nbytes & 15u) == 0u)) {
        const uint4* s4 = (const uint4*)src;
        unsigned int n4 = nbytes >> 4;
        for (unsigned int i = tid; i < n4; i += 32u) {
            dst_smem[i] = __ldg(s4 + i);
        }
    } else if ((((size_t)src & 3u) == 0u) && ((nbytes & 3u) == 0u)) {
        const unsigned int* s32 = (const unsigned int*)src;
        unsigned int* d32 = (unsigned int*)dst_smem;
        unsigned int n32 = nbytes >> 2;
        for (unsigned int i = tid; i < n32; i += 32u) {
            d32[i] = __ldg(s32 + i);
        }
    } else {
        const unsigned short* s16 = (const unsigned short*)src;
        unsigned short* d16 = (unsigned short*)dst_smem;
        unsigned int n16 = nbytes >> 1;
        for (unsigned int i = tid; i < n16; i += 32u) {
            d16[i] = __ldg(s16 + i);
        }
    }
    __syncwarp();
}

__device__ __forceinline__ float dot_q4_0_smem_block(
    const unsigned char* blk,
    const float* __restrict__ xb
) {
    float d = f16_to_f32(*(const unsigned short*)blk);
    const unsigned short* qs16 = (const unsigned short*)(blk + 2u);
    const float4* x4 = (const float4*)xb;
    float bsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned short p0 = qs16[2 * j];
        unsigned short p1 = qs16[2 * j + 1];
        float4 xlo = __ldg(x4 + j);
        float4 xhi = __ldg(x4 + j + 4);
        bsum = fmaf(xlo.x, (float)((int)(p0 & 0xFu) - 8), bsum);
        bsum = fmaf(xhi.x, (float)((int)((p0 >> 4) & 0xFu) - 8), bsum);
        bsum = fmaf(xlo.y, (float)((int)((p0 >> 8) & 0xFu) - 8), bsum);
        bsum = fmaf(xhi.y, (float)((int)(p0 >> 12) - 8), bsum);
        bsum = fmaf(xlo.z, (float)((int)(p1 & 0xFu) - 8), bsum);
        bsum = fmaf(xhi.z, (float)((int)((p1 >> 4) & 0xFu) - 8), bsum);
        bsum = fmaf(xlo.w, (float)((int)((p1 >> 8) & 0xFu) - 8), bsum);
        bsum = fmaf(xhi.w, (float)((int)(p1 >> 12) - 8), bsum);
    }
    return bsum * d;
}

__device__ __forceinline__ float dot_q8_0_smem_block(
    const unsigned char* blk,
    const float* __restrict__ xb
) {
    float d = f16_to_f32(*(const unsigned short*)blk);
    const unsigned short* qs16 = (const unsigned short*)(blk + 2u);
    const float4* x4 = (const float4*)xb;
    float bsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned short p0 = qs16[2 * j];
        unsigned short p1 = qs16[2 * j + 1];
        float4 xv = __ldg(x4 + j);
        bsum = fmaf(xv.x, (float)(signed char)(p0 & 0xFFu), bsum);
        bsum = fmaf(xv.y, (float)(signed char)(p0 >> 8), bsum);
        bsum = fmaf(xv.z, (float)(signed char)(p1 & 0xFFu), bsum);
        bsum = fmaf(xv.w, (float)(signed char)(p1 >> 8), bsum);
    }
    return bsum * d;
}

// Coalesced 128-bit SMEM-staged exact-f32 Q4_0 GEMV (4 independent warps/CTA, zero __syncthreads).
__global__ void matvec_q4_0_smem(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K, unsigned int row_bytes
) {
    __shared__ uint4 sm_w[4][36]; // 4 warps * 576 bytes = 2304 bytes

    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    if (row >= N) return;
    unsigned int nb = K >> 5;
    const unsigned char* wrow = W + (size_t)row * row_bytes;
    float sum = 0.0f;

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        load_tile_coalesced(wrow + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            sum += dot_q4_0_smem_block(blk, X + (size_t)(b0 + tid) * 32u);
        }
        __syncwarp();
    }

    sum = warp_sum(sum);
    if (tid == 0u) Y[row] = sum;
}

// Coalesced 128-bit SMEM-staged exact-f32 Q8_0 GEMV (4 independent warps/CTA, zero __syncthreads).
__global__ void matvec_q8_0_smem(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K, unsigned int row_bytes
) {
    __shared__ uint4 sm_w[4][68]; // 4 warps * 1088 bytes = 4352 bytes

    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    if (row >= N) return;
    unsigned int nb = K >> 5;
    const unsigned char* wrow = W + (size_t)row * row_bytes;
    float sum = 0.0f;

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        load_tile_coalesced(wrow + (size_t)b0 * 34u, sm_w[wid], nblk * 34u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 34u;
            sum += dot_q8_0_smem_block(blk, X + (size_t)(b0 + tid) * 32u);
        }
        __syncwarp();
    }

    sum = warp_sum(sum);
    if (tid == 0u) Y[row] = sum;
}

// Tiled weight-reusing Q4_0 GEMM for any M >= 2: processes 8 tokens per blockIdx.y tile (8x less VRAM traffic!).
__global__ void matvec_q4_0_smem_batch(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int K, unsigned int row_bytes
) {
    __shared__ uint4 sm_w[4][36];
    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    unsigned int m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    unsigned int m_cnt = (M - m0 < 8u) ? (M - m0) : 8u;
    unsigned int nb = K >> 5;
    const unsigned char* wrow = W + (size_t)row * row_bytes;
    float sum[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) sum[t] = 0.0f;

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        load_tile_coalesced(wrow + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            size_t xoff = (size_t)(b0 + tid) * 32u;
            for (unsigned int t = 0u; t < m_cnt; ++t) {
                sum[t] += dot_q4_0_smem_block(blk, X + (size_t)(m0 + t) * K + xoff);
            }
        }
        __syncwarp();
    }
    for (unsigned int t = 0u; t < m_cnt; ++t) {
        float s = warp_sum(sum[t]);
        if (tid == 0u) Y[(size_t)(m0 + t) * N + row] = s;
    }
}

// Tiled weight-reusing Q8_0 GEMM for any M >= 2: processes 8 tokens per blockIdx.y tile (8x less VRAM traffic!).
__global__ void matvec_q8_0_smem_batch(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int K, unsigned int row_bytes
) {
    __shared__ uint4 sm_w[4][68];
    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    unsigned int m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    unsigned int m_cnt = (M - m0 < 8u) ? (M - m0) : 8u;
    unsigned int nb = K >> 5;
    const unsigned char* wrow = W + (size_t)row * row_bytes;
    float sum[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) sum[t] = 0.0f;

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        load_tile_coalesced(wrow + (size_t)b0 * 34u, sm_w[wid], nblk * 34u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 34u;
            size_t xoff = (size_t)(b0 + tid) * 32u;
            for (unsigned int t = 0u; t < m_cnt; ++t) {
                sum[t] += dot_q8_0_smem_block(blk, X + (size_t)(m0 + t) * K + xoff);
            }
        }
        __syncwarp();
    }
    for (unsigned int t = 0u; t < m_cnt; ++t) {
        float s = warp_sum(sum[t]);
        if (tid == 0u) Y[(size_t)(m0 + t) * N + row] = s;
    }
}

// Tiled weight-reusing fused MLP gate+up+GeGLU for Q4_0 (any M >= 2, 8 tokens per tile!).
__global__ void mlp_gate_up_geglu_q4_0_smem_batch(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    float* __restrict__ Out,
    unsigned int M, unsigned int N, unsigned int K, unsigned int row_bytes, unsigned int mode
) {
    __shared__ uint4 sm_w[4][36];
    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    unsigned int m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    unsigned int m_cnt = (M - m0 < 8u) ? (M - m0) : 8u;
    unsigned int nb = K >> 5;
    const unsigned char* wg = W_gate + (size_t)row * row_bytes;
    const unsigned char* wu = W_up   + (size_t)row * row_bytes;
    float g_sum[8], u_sum[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) { g_sum[t] = 0.0f; u_sum[t] = 0.0f; }

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        size_t xoff = (size_t)(b0 + tid) * 32u;
        load_tile_coalesced(wg + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            for (unsigned int t = 0u; t < m_cnt; ++t) {
                g_sum[t] += dot_q4_0_smem_block(blk, X + (size_t)(m0 + t) * K + xoff);
            }
        }
        __syncwarp();
        load_tile_coalesced(wu + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            for (unsigned int t = 0u; t < m_cnt; ++t) {
                u_sum[t] += dot_q4_0_smem_block(blk, X + (size_t)(m0 + t) * K + xoff);
            }
        }
        __syncwarp();
    }
    for (unsigned int t = 0u; t < m_cnt; ++t) {
        float gs = warp_sum(g_sum[t]);
        float us = warp_sum(u_sum[t]);
        if (tid == 0u) Out[(size_t)(m0 + t) * N + row] = apply_act(gs, mode) * us;
    }
}

// 128-bit coalesced uint4 BF16 GEMV (8 BF16 elements per thread per load).
__global__ void matvec_bf16_vec(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= N) return;
    unsigned int tid = threadIdx.x;
    unsigned int k8 = K >> 3;
    const uint4* w4 = (const uint4*)(W + (size_t)row * K * 2u);
    const float4* x4 = (const float4*)X;
    float sum = 0.0f;
    for (unsigned int j = tid; j < k8; j += 32u) {
        uint4 wv = __ldg(w4 + j);
        float4 xa = __ldg(x4 + j * 2u);
        float4 xb = __ldg(x4 + j * 2u + 1u);
        sum = fmaf(xa.x, bf16_to_f32((unsigned short)(wv.x & 0xFFFFu)), sum);
        sum = fmaf(xa.y, bf16_to_f32((unsigned short)(wv.x >> 16)),      sum);
        sum = fmaf(xa.z, bf16_to_f32((unsigned short)(wv.y & 0xFFFFu)), sum);
        sum = fmaf(xa.w, bf16_to_f32((unsigned short)(wv.y >> 16)),      sum);
        sum = fmaf(xb.x, bf16_to_f32((unsigned short)(wv.z & 0xFFFFu)), sum);
        sum = fmaf(xb.y, bf16_to_f32((unsigned short)(wv.z >> 16)),      sum);
        sum = fmaf(xb.z, bf16_to_f32((unsigned short)(wv.w & 0xFFFFu)), sum);
        sum = fmaf(xb.w, bf16_to_f32((unsigned short)(wv.w >> 16)),      sum);
    }
    sum = warp_sum(sum);
    if (tid == 0u) Y[row] = sum;
}

// 128-bit coalesced uint4 F16 GEMV (8 F16 elements per thread per load).
__global__ void matvec_f16_vec(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= N) return;
    unsigned int tid = threadIdx.x;
    unsigned int k8 = K >> 3;
    const uint4* w4 = (const uint4*)(W + (size_t)row * K * 2u);
    const float4* x4 = (const float4*)X;
    float sum = 0.0f;
    for (unsigned int j = tid; j < k8; j += 32u) {
        uint4 wv = __ldg(w4 + j);
        float4 xa = __ldg(x4 + j * 2u);
        float4 xb = __ldg(x4 + j * 2u + 1u);
        sum = fmaf(xa.x, f16_to_f32((unsigned short)(wv.x & 0xFFFFu)), sum);
        sum = fmaf(xa.y, f16_to_f32((unsigned short)(wv.x >> 16)),      sum);
        sum = fmaf(xa.z, f16_to_f32((unsigned short)(wv.y & 0xFFFFu)), sum);
        sum = fmaf(xa.w, f16_to_f32((unsigned short)(wv.y >> 16)),      sum);
        sum = fmaf(xb.x, f16_to_f32((unsigned short)(wv.z & 0xFFFFu)), sum);
        sum = fmaf(xb.y, f16_to_f32((unsigned short)(wv.z >> 16)),      sum);
        sum = fmaf(xb.z, f16_to_f32((unsigned short)(wv.w & 0xFFFFu)), sum);
        sum = fmaf(xb.w, f16_to_f32((unsigned short)(wv.w >> 16)),      sum);
    }
    sum = warp_sum(sum);
    if (tid == 0u) Y[row] = sum;
}

// ============================================================================
// Q8_1 Activation Quantization + Multi-Row dp4a GEMV / MLP / MoE Kernels
// ============================================================================

__global__ void quantize_q8_1_f32(
    const float* __restrict__ X,
    BlockQ8_1* __restrict__ Y,
    unsigned int nb
) {
    unsigned int b = blockIdx.x * 4u + threadIdx.y;
    if (b >= nb) return;
    unsigned int tid = threadIdx.x;
    float v = X[(size_t)b * 32u + tid];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int sumi = q;
    for (int off = 16; off > 0; off >>= 1) {
        sumi += __shfl_down_sync(0xFFFFFFFFu, sumi, off);
    }
    unsigned int qb = (unsigned int)(q & 0xFF);
    unsigned int base = tid & ~3u;
    unsigned int q0 = __shfl_sync(0xFFFFFFFFu, qb, base);
    unsigned int q1 = __shfl_sync(0xFFFFFFFFu, qb, base + 1u);
    unsigned int q2 = __shfl_sync(0xFFFFFFFFu, qb, base + 2u);
    unsigned int q3 = __shfl_sync(0xFFFFFFFFu, qb, base + 3u);
    if ((tid & 3u) == 0u) {
        Y[b].qs[tid >> 2] = (int)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (tid == 0u) {
        Y[b].d = d;
        Y[b].s = d * (float)sumi;
    }
}

// Compute 1-row warp dot product against Q8_1 activations using hardware dp4a.
__device__ __forceinline__ float dot_q8_1_dp4a_1(
    const BlockQ8_1* __restrict__ xq,
    const unsigned char* __restrict__ wrow,
    unsigned int K,
    unsigned int qtype,
    unsigned int tid
) {
    float sum = 0.0f;
    if (qtype == 2u) {
        unsigned int nb = K >> 5;
        unsigned int grp = tid >> 2;
        unsigned int lane4 = tid & 3u;
        for (unsigned int b = grp; b < nb; b += 8u) {
            int qx_lo = xq[b].qs[lane4];
            int qx_hi = xq[b].qs[lane4 + 4u];
            float dx = xq[b].d;
            float sx2 = -2.0f * xq[b].s;
            const unsigned char* blk = wrow + (size_t)b * 18u;
            float dw = f16_to_f32(*(const unsigned short*)blk);
            unsigned int v = read_u32_2b(blk + 2u + lane4 * 4u);
            int sumi = dp4a_u32_s32(v & 0x0F0F0F0Fu, qx_lo, 0);
            sumi = dp4a_u32_s32((v >> 4) & 0x0F0F0F0Fu, qx_hi, sumi);
            sum = fmaf(dw, fmaf(dx, (float)sumi, sx2), sum);
        }
    } else if (qtype == 8u) {
        unsigned int nb = K >> 5;
        unsigned int grp = tid >> 3;
        unsigned int lane8 = tid & 7u;
        for (unsigned int b = grp; b < nb; b += 4u) {
            int qx = xq[b].qs[lane8];
            float dx = xq[b].d;
            const unsigned char* blk = wrow + (size_t)b * 34u;
            float dw = f16_to_f32(*(const unsigned short*)blk);
            int vw = (int)read_u32_2b(blk + 2u + lane8 * 4u);
            int sumi = dp4a_s32(vw, qx, 0);
            sum = fmaf(dw * dx, (float)sumi, sum);
        }
    } else if (qtype == 12u) {
        unsigned int nb = K >> 8;
        unsigned int g = tid >> 3;
        unsigned int l8 = tid & 7u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb1 = b * 8u + g * 2u;
            int qx1 = xq[xb1].qs[l8];
            float dx1 = xq[xb1].d;
            float sx1 = xq[xb1].s * 0.125f;
            int qx2 = xq[xb1 + 1u].qs[l8];
            float dx2 = xq[xb1 + 1u].d;
            float sx2 = xq[xb1 + 1u].s * 0.125f;
            const unsigned char* blk = wrow + (size_t)b * 144u;
            float d = f16_to_f32(read_u16(blk));
            float dmin = f16_to_f32(read_u16(blk + 2u));
            unsigned char sc1, m1, sc2, m2;
            get_scale_min_k4((int)(g * 2u), blk + 4u, &sc1, &m1);
            get_scale_min_k4((int)(g * 2u + 1u), blk + 4u, &sc2, &m2);
            unsigned int v = read_u32_2b(blk + 16u + g * 32u + l8 * 4u);
            int s1 = dp4a_u32_s32(v & 0x0F0F0F0Fu, qx1, 0);
            int s2 = dp4a_u32_s32((v >> 4) & 0x0F0F0F0Fu, qx2, 0);
            sum += d * ((float)sc1 * dx1 * (float)s1 + (float)sc2 * dx2 * (float)s2)
                 - dmin * ((float)m1 * sx1 + (float)m2 * sx2);
        }
    } else if (qtype == 13u) {
        unsigned int nb = K >> 8;
        unsigned int g = tid >> 3;
        unsigned int l8 = tid & 7u;
        unsigned int sh1 = g * 2u;
        unsigned int sh2 = g * 2u + 1u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb1 = b * 8u + g * 2u;
            int qx1 = xq[xb1].qs[l8];
            float dx1 = xq[xb1].d;
            float sx1 = xq[xb1].s * 0.125f;
            int qx2 = xq[xb1 + 1u].qs[l8];
            float dx2 = xq[xb1 + 1u].d;
            float sx2 = xq[xb1 + 1u].s * 0.125f;
            const unsigned char* blk = wrow + (size_t)b * 176u;
            float d = f16_to_f32(read_u16(blk));
            float dmin = f16_to_f32(read_u16(blk + 2u));
            unsigned char sc1, m1, sc2, m2;
            get_scale_min_k4((int)(g * 2u), blk + 4u, &sc1, &m1);
            get_scale_min_k4((int)(g * 2u + 1u), blk + 4u, &sc2, &m2);
            unsigned int qh4 = read_u32_2b(blk + 16u + l8 * 4u);
            unsigned int v = read_u32_2b(blk + 48u + g * 32u + l8 * 4u);
            unsigned int h1 = ((qh4 >> sh1) & 0x01010101u) << 4;
            unsigned int h2 = ((qh4 >> sh2) & 0x01010101u) << 4;
            int s1 = dp4a_u32_s32((v & 0x0F0F0F0Fu) | h1, qx1, 0);
            int s2 = dp4a_u32_s32(((v >> 4) & 0x0F0F0F0Fu) | h2, qx2, 0);
            sum += d * ((float)sc1 * dx1 * (float)s1 + (float)sc2 * dx2 * (float)s2)
                 - dmin * ((float)m1 * sx1 + (float)m2 * sx2);
        }
    } else if (qtype == 14u) {
        unsigned int nb = K >> 8;
        unsigned int h = tid >> 4;
        unsigned int q_pair = (tid >> 3) & 1u;
        unsigned int l8 = tid & 7u;
        unsigned int is = l8 >> 2;
        unsigned int qh_sh_a = q_pair * 2u;
        unsigned int qh_sh_b = 4u + q_pair * 2u;
        unsigned int sc_off_a = h * 8u + q_pair * 2u + is;
        unsigned int sc_off_b = sc_off_a + 4u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int blk_a = b * 8u + h * 4u + q_pair;
            unsigned int blk_b = blk_a + 2u;
            int qxa = xq[blk_a].qs[l8];
            float dxa = xq[blk_a].d;
            int sum_qxa = 32 * dp4a_s32(0x01010101, qxa, 0);
            int qxb = xq[blk_b].qs[l8];
            float dxb = xq[blk_b].d;
            int sum_qxb = 32 * dp4a_s32(0x01010101, qxb, 0);
            const unsigned char* blk = wrow + (size_t)b * 210u;
            unsigned int ql4 = read_u32_2b(blk + h * 64u + q_pair * 32u + l8 * 4u);
            unsigned int qh4 = read_u32_2b(blk + 128u + h * 32u + l8 * 4u);
            const signed char* sc = (const signed char*)(blk + 192u);
            float d = f16_to_f32(read_u16(blk + 208u));
            unsigned int va = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_a) & 0x03030303u) << 4);
            unsigned int vb = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_b) & 0x03030303u) << 4);
            int sa = dp4a_u32_s32(va, qxa, 0) - sum_qxa;
            int sb = dp4a_u32_s32(vb, qxb, 0) - sum_qxb;
            sum += d * ((float)sc[sc_off_a] * dxa * (float)sa
                      + (float)sc[sc_off_b] * dxb * (float)sb);
        }
    } else if (qtype == 20u) {
        unsigned int nb = K >> 5;
        unsigned int grp = tid >> 2;
        unsigned int lane4 = tid & 3u;
        for (unsigned int b = grp; b < nb; b += 8u) {
            int qx_lo = xq[b].qs[lane4];
            int qx_hi = xq[b].qs[lane4 + 4u];
            float dx = xq[b].d;
            const unsigned char* blk = wrow + (size_t)b * 18u;
            float dw = f16_to_f32(*(const unsigned short*)blk);
            unsigned int v = read_u32_2b(blk + 2u + lane4 * 4u);
            int sumi = dp4a_s32(pack_iq4nl_4(v), qx_lo, 0);
            sumi = dp4a_s32(pack_iq4nl_4(v >> 4), qx_hi, sumi);
            sum = fmaf(dw * dx, (float)sumi, sum);
        }
    } else if (qtype == 23u) {
        unsigned int nb = K >> 8;
        unsigned int ib = tid >> 2;
        unsigned int lane4 = tid & 3u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb = b * 8u + ib;
            int qx_lo = xq[xb].qs[lane4];
            int qx_hi = xq[xb].qs[lane4 + 4u];
            float dx = xq[xb].d;
            const unsigned char* blk = wrow + (size_t)b * 136u;
            float d = f16_to_f32(read_u16(blk));
            unsigned short sh = read_u16(blk + 2u);
            unsigned char sl = blk[4u + (ib >> 1)];
            int ls = (int)((sl >> (4u * (ib & 1u))) & 0xFu) | (((int)((sh >> (2u * ib)) & 3u)) << 4);
            unsigned int v = read_u32_2b(blk + 8u + ib * 16u + lane4 * 4u);
            int sumi = dp4a_s32(pack_iq4nl_4(v), qx_lo, 0);
            sumi = dp4a_s32(pack_iq4nl_4(v >> 4), qx_hi, sumi);
            sum = fmaf(d * (float)(ls - 32) * dx, (float)sumi, sum);
        }
    } else if (qtype == 11u) {
        unsigned int nb = K >> 8;
        const unsigned int kmask1 = 0x03030303u;
        const unsigned int kmask2 = 0x0F0F0F0Fu;
        unsigned int half = tid >> 4;
        unsigned int g = (tid >> 2) & 3u;
        unsigned int l4 = tid & 3u; // 0..3 -> 8 elements (two 4-byte groups: l4*4 and 16+l4*4)
        unsigned int shift = g * 2u;
        unsigned int mbit = 1u << (half * 4u + g);
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb = b * 8u + half * 4u + g;
            int qx0 = xq[xb].qs[l4];
            int qx1 = xq[xb].qs[l4 + 4u];
            float dx = xq[xb].d;
            const unsigned char* blk = wrow + (size_t)b * 110u;
            const unsigned char* hmask = blk;
            const unsigned char* qs = blk + 32u + half * 32u;
            const unsigned char* sc_raw = blk + 96u;
            float d = f16_to_f32(read_u16(blk + 108u));
            unsigned int a0 = read_u32(sc_raw);
            unsigned int a1 = read_u32(sc_raw + 4u);
            unsigned int tmp = read_u32(sc_raw + 8u);
            unsigned int sw[4];
            sw[0] = (a0 & kmask2) | ((tmp & kmask1) << 4);
            sw[1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
            sw[2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            sw[3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            const unsigned char* sc_bytes = (const unsigned char*)sw;
            int sc0 = (int)sc_bytes[half * 8u + g * 2u] - 32;
            int sc1 = (int)sc_bytes[half * 8u + g * 2u + 1u] - 32;
            unsigned int w0 = 0u, w1 = 0u;
            #pragma unroll
            for (unsigned int j = 0u; j < 4u; ++j) {
                unsigned int idx0 = l4 * 4u + j;
                unsigned int idx1 = 16u + idx0;
                int qv0 = (int)((qs[idx0] >> shift) & 3u) - ((hmask[idx0] & mbit) ? 0 : 4);
                int qv1 = (int)((qs[idx1] >> shift) & 3u) - ((hmask[idx1] & mbit) ? 0 : 4);
                w0 |= ((unsigned int)(unsigned char)(signed char)qv0) << (j * 8u);
                w1 |= ((unsigned int)(unsigned char)(signed char)qv1) << (j * 8u);
            }
            int s0 = dp4a_s32((int)w0, qx0, 0);
            int s1 = dp4a_s32((int)w1, qx1, 0);
            sum = fmaf(d * dx, (float)(sc0 * s0 + sc1 * s1), sum);
        }
    } else if (qtype == 10u) {
        unsigned int nb = K >> 8;
        unsigned int half = tid >> 4;
        unsigned int g = (tid >> 2) & 3u;
        unsigned int l4 = tid & 3u;
        unsigned int shift = g * 2u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb = b * 8u + half * 4u + g;
            int qx0 = xq[xb].qs[l4];
            int qx1 = xq[xb].qs[l4 + 4u];
            float dx = xq[xb].d;
            int sum_x0 = dp4a_s32(0x01010101, qx0, 0);
            int sum_x1 = dp4a_s32(0x01010101, qx1, 0);
            const unsigned char* blk = wrow + (size_t)b * 84u;
            const unsigned char* scales = blk;
            const unsigned char* qs = blk + 16u + half * 32u;
            float d = f16_to_f32(read_u16(blk + 80u));
            float dmin = f16_to_f32(read_u16(blk + 82u));
            unsigned char sc0 = scales[half * 8u + g * 2u];
            unsigned char sc1 = scales[half * 8u + g * 2u + 1u];
            unsigned int w0 = (read_u32_2b(qs + l4 * 4u) >> shift) & 0x03030303u;
            unsigned int w1 = (read_u32_2b(qs + 16u + l4 * 4u) >> shift) & 0x03030303u;
            int p0 = dp4a_u32_s32(w0, qx0, 0);
            int p1 = dp4a_u32_s32(w1, qx1, 0);
            sum += dx * (d * (float)((sc0 & 0xFu) * p0 + (sc1 & 0xFu) * p1)
                       - dmin * (float)((sc0 >> 4) * sum_x0 + (sc1 >> 4) * sum_x1));
        }
    } else if (qtype == 21u) {
        unsigned int nb = K >> 8;
        unsigned int ib32 = tid >> 2;
        unsigned int l = tid & 3u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb = b * 8u + ib32;
            int qx0 = xq[xb].qs[2u * l];
            int qx1 = xq[xb].qs[2u * l + 1u];
            float dx = xq[xb].d;
            const unsigned char* blk = wrow + (size_t)b * 110u;
            float d = f16_to_f32(read_u16(blk));
            const unsigned char* qs = blk + 2u;
            const unsigned char* qh = blk + 66u;
            const unsigned char* signs = blk + 74u;
            const unsigned char* scales = blk + 106u;
            unsigned char sc_byte = scales[ib32 >> 1];
            int sc4 = (ib32 & 1u) ? (int)(sc_byte >> 4) : (int)(sc_byte & 0xFu);
            unsigned int qhb = qh[ib32];
            unsigned int g1 = IQ3S_GRID[qs[ib32 * 8u + 2u * l] | ((qhb << (8u - 2u * l)) & 256u)];
            unsigned int g2 = IQ3S_GRID[qs[ib32 * 8u + 2u * l + 1u] | ((qhb << (7u - 2u * l)) & 256u)];
            unsigned int sb = signs[ib32 * 4u + l];
            int sumi = dp4a_s32(apply_iq3s_signs(g1, sb & 0xFu), qx0, 0);
            sumi = dp4a_s32(apply_iq3s_signs(g2, sb >> 4), qx1, sumi);
            sum = fmaf(d * (float)(1 + 2 * sc4) * dx, (float)sumi, sum);
        }
    }
    return warp_sum(sum);
}

// Compute 4-row warp dot product sharing Q8_1 activation loads (4x less X traffic + 4x ILP).
__device__ __forceinline__ void dot_q8_1_dp4a_4(
    const BlockQ8_1* __restrict__ xq,
    const unsigned char* __restrict__ w0,
    const unsigned char* __restrict__ w1,
    const unsigned char* __restrict__ w2,
    const unsigned char* __restrict__ w3,
    unsigned int K,
    unsigned int qtype,
    unsigned int tid,
    float* out0, float* out1, float* out2, float* out3
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const unsigned char* ws[4] = { w0, w1, w2, w3 };
    if (qtype == 2u) {
        unsigned int nb = K >> 5;
        unsigned int grp = tid >> 2;
        unsigned int lane4 = tid & 3u;
        for (unsigned int b = grp; b < nb; b += 8u) {
            int qx_lo = xq[b].qs[lane4];
            int qx_hi = xq[b].qs[lane4 + 4u];
            float dx = xq[b].d;
            float sx2 = -2.0f * xq[b].s;
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 18u;
                float dw = f16_to_f32(*(const unsigned short*)blk);
                unsigned int v = read_u32_2b(blk + 2u + lane4 * 4u);
                int sumi = dp4a_u32_s32(v & 0x0F0F0F0Fu, qx_lo, 0);
                sumi = dp4a_u32_s32((v >> 4) & 0x0F0F0F0Fu, qx_hi, sumi);
                vals[r] = dw * fmaf(dx, (float)sumi, sx2);
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 8u) {
        unsigned int nb = K >> 5;
        unsigned int grp = tid >> 3;
        unsigned int lane8 = tid & 7u;
        for (unsigned int b = grp; b < nb; b += 4u) {
            int qx = xq[b].qs[lane8];
            float dx = xq[b].d;
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 34u;
                float dw = f16_to_f32(*(const unsigned short*)blk);
                int vw = (int)read_u32_2b(blk + 2u + lane8 * 4u);
                int sumi = dp4a_s32(vw, qx, 0);
                vals[r] = dw * dx * (float)sumi;
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 12u) {
        unsigned int nb = K >> 8;
        unsigned int g = tid >> 3;
        unsigned int l8 = tid & 7u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb1 = b * 8u + g * 2u;
            int qx1 = xq[xb1].qs[l8];
            float dx1 = xq[xb1].d;
            float sx1 = xq[xb1].s * 0.125f;
            int qx2 = xq[xb1 + 1u].qs[l8];
            float dx2 = xq[xb1 + 1u].d;
            float sx2 = xq[xb1 + 1u].s * 0.125f;
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 144u;
                float d = f16_to_f32(read_u16(blk));
                float dmin = f16_to_f32(read_u16(blk + 2u));
                unsigned char sc1, m1, sc2, m2;
                get_scale_min_k4((int)(g * 2u), blk + 4u, &sc1, &m1);
                get_scale_min_k4((int)(g * 2u + 1u), blk + 4u, &sc2, &m2);
                unsigned int v = read_u32_2b(blk + 16u + g * 32u + l8 * 4u);
                int p1 = dp4a_u32_s32(v & 0x0F0F0F0Fu, qx1, 0);
                int p2 = dp4a_u32_s32((v >> 4) & 0x0F0F0F0Fu, qx2, 0);
                vals[r] = d * ((float)sc1 * dx1 * (float)p1 + (float)sc2 * dx2 * (float)p2)
                        - dmin * ((float)m1 * sx1 + (float)m2 * sx2);
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 13u) {
        unsigned int nb = K >> 8;
        unsigned int g = tid >> 3;
        unsigned int l8 = tid & 7u;
        unsigned int sh1 = g * 2u;
        unsigned int sh2 = g * 2u + 1u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb1 = b * 8u + g * 2u;
            int qx1 = xq[xb1].qs[l8];
            float dx1 = xq[xb1].d;
            float sx1 = xq[xb1].s * 0.125f;
            int qx2 = xq[xb1 + 1u].qs[l8];
            float dx2 = xq[xb1 + 1u].d;
            float sx2 = xq[xb1 + 1u].s * 0.125f;
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 176u;
                float d = f16_to_f32(read_u16(blk));
                float dmin = f16_to_f32(read_u16(blk + 2u));
                unsigned char sc1, m1, sc2, m2;
                get_scale_min_k4((int)(g * 2u), blk + 4u, &sc1, &m1);
                get_scale_min_k4((int)(g * 2u + 1u), blk + 4u, &sc2, &m2);
                unsigned int qh4 = read_u32_2b(blk + 16u + l8 * 4u);
                unsigned int v = read_u32_2b(blk + 48u + g * 32u + l8 * 4u);
                unsigned int h1 = ((qh4 >> sh1) & 0x01010101u) << 4;
                unsigned int h2 = ((qh4 >> sh2) & 0x01010101u) << 4;
                int p1 = dp4a_u32_s32((v & 0x0F0F0F0Fu) | h1, qx1, 0);
                int p2 = dp4a_u32_s32(((v >> 4) & 0x0F0F0F0Fu) | h2, qx2, 0);
                vals[r] = d * ((float)sc1 * dx1 * (float)p1 + (float)sc2 * dx2 * (float)p2)
                        - dmin * ((float)m1 * sx1 + (float)m2 * sx2);
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 14u) {
        unsigned int nb = K >> 8;
        unsigned int h = tid >> 4;
        unsigned int q_pair = (tid >> 3) & 1u;
        unsigned int l8 = tid & 7u;
        unsigned int is = l8 >> 2;
        unsigned int qh_sh_a = q_pair * 2u;
        unsigned int qh_sh_b = 4u + q_pair * 2u;
        unsigned int sc_off_a = h * 8u + q_pair * 2u + is;
        unsigned int sc_off_b = sc_off_a + 4u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int blk_a = b * 8u + h * 4u + q_pair;
            unsigned int blk_b = blk_a + 2u;
            int qxa = xq[blk_a].qs[l8];
            float dxa = xq[blk_a].d;
            int sum_qxa = 32 * dp4a_s32(0x01010101, qxa, 0);
            int qxb = xq[blk_b].qs[l8];
            float dxb = xq[blk_b].d;
            int sum_qxb = 32 * dp4a_s32(0x01010101, qxb, 0);
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 210u;
                unsigned int ql4 = read_u32_2b(blk + h * 64u + q_pair * 32u + l8 * 4u);
                unsigned int qh4 = read_u32_2b(blk + 128u + h * 32u + l8 * 4u);
                const signed char* sc = (const signed char*)(blk + 192u);
                float d = f16_to_f32(read_u16(blk + 208u));
                unsigned int va = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_a) & 0x03030303u) << 4);
                unsigned int vb = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_b) & 0x03030303u) << 4);
                int sa = dp4a_u32_s32(va, qxa, 0) - sum_qxa;
                int sb = dp4a_u32_s32(vb, qxb, 0) - sum_qxb;
                vals[r] = d * ((float)sc[sc_off_a] * dxa * (float)sa
                             + (float)sc[sc_off_b] * dxb * (float)sb);
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 20u) {
        unsigned int nb = K >> 5;
        unsigned int grp = tid >> 2;
        unsigned int lane4 = tid & 3u;
        for (unsigned int b = grp; b < nb; b += 8u) {
            int qx_lo = xq[b].qs[lane4];
            int qx_hi = xq[b].qs[lane4 + 4u];
            float dx = xq[b].d;
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 18u;
                float dw = f16_to_f32(*(const unsigned short*)blk);
                unsigned int v = read_u32_2b(blk + 2u + lane4 * 4u);
                int sumi = dp4a_s32(pack_iq4nl_4(v), qx_lo, 0);
                sumi = dp4a_s32(pack_iq4nl_4(v >> 4), qx_hi, sumi);
                vals[r] = dw * dx * (float)sumi;
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 23u) {
        unsigned int nb = K >> 8;
        unsigned int ib = tid >> 2;
        unsigned int lane4 = tid & 3u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb = b * 8u + ib;
            int qx_lo = xq[xb].qs[lane4];
            int qx_hi = xq[xb].qs[lane4 + 4u];
            float dx = xq[xb].d;
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 136u;
                float d = f16_to_f32(read_u16(blk));
                unsigned short sh = read_u16(blk + 2u);
                unsigned char sl = blk[4u + (ib >> 1)];
                int ls = (int)((sl >> (4u * (ib & 1u))) & 0xFu) | (((int)((sh >> (2u * ib)) & 3u)) << 4);
                unsigned int v = read_u32_2b(blk + 8u + ib * 16u + lane4 * 4u);
                int sumi = dp4a_s32(pack_iq4nl_4(v), qx_lo, 0);
                sumi = dp4a_s32(pack_iq4nl_4(v >> 4), qx_hi, sumi);
                vals[r] = d * (float)(ls - 32) * dx * (float)sumi;
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 11u) {
        unsigned int nb = K >> 8;
        const unsigned int kmask1 = 0x03030303u;
        const unsigned int kmask2 = 0x0F0F0F0Fu;
        unsigned int half = tid >> 4;
        unsigned int g = (tid >> 2) & 3u;
        unsigned int l4 = tid & 3u;
        unsigned int shift = g * 2u;
        unsigned int mbit = 1u << (half * 4u + g);
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb = b * 8u + half * 4u + g;
            int qx0 = xq[xb].qs[l4];
            int qx1 = xq[xb].qs[l4 + 4u];
            float dx = xq[xb].d;
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 110u;
                const unsigned char* hmask = blk;
                const unsigned char* qs = blk + 32u + half * 32u;
                const unsigned char* sc_raw = blk + 96u;
                float d = f16_to_f32(read_u16(blk + 108u));
                unsigned int a0 = read_u32(sc_raw);
                unsigned int a1 = read_u32(sc_raw + 4u);
                unsigned int tmp = read_u32(sc_raw + 8u);
                unsigned int sw[4];
                sw[0] = (a0 & kmask2) | ((tmp & kmask1) << 4);
                sw[1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
                sw[2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                sw[3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                const unsigned char* sc_bytes = (const unsigned char*)sw;
                int sc0 = (int)sc_bytes[half * 8u + g * 2u] - 32;
                int sc1 = (int)sc_bytes[half * 8u + g * 2u + 1u] - 32;
                unsigned int w0 = 0u, w1 = 0u;
                #pragma unroll
                for (unsigned int j = 0u; j < 4u; ++j) {
                    unsigned int idx0 = l4 * 4u + j;
                    unsigned int idx1 = 16u + idx0;
                    int qv0 = (int)((qs[idx0] >> shift) & 3u) - ((hmask[idx0] & mbit) ? 0 : 4);
                    int qv1 = (int)((qs[idx1] >> shift) & 3u) - ((hmask[idx1] & mbit) ? 0 : 4);
                    w0 |= ((unsigned int)(unsigned char)(signed char)qv0) << (j * 8u);
                    w1 |= ((unsigned int)(unsigned char)(signed char)qv1) << (j * 8u);
                }
                int p0 = dp4a_s32((int)w0, qx0, 0);
                int p1 = dp4a_s32((int)w1, qx1, 0);
                vals[r] = d * dx * (float)(sc0 * p0 + sc1 * p1);
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 10u) {
        unsigned int nb = K >> 8;
        unsigned int half = tid >> 4;
        unsigned int g = (tid >> 2) & 3u;
        unsigned int l4 = tid & 3u;
        unsigned int shift = g * 2u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb = b * 8u + half * 4u + g;
            int qx0 = xq[xb].qs[l4];
            int qx1 = xq[xb].qs[l4 + 4u];
            float dx = xq[xb].d;
            int sum_x0 = dp4a_s32(0x01010101, qx0, 0);
            int sum_x1 = dp4a_s32(0x01010101, qx1, 0);
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 84u;
                const unsigned char* scales = blk;
                const unsigned char* qs = blk + 16u + half * 32u;
                float d = f16_to_f32(read_u16(blk + 80u));
                float dmin = f16_to_f32(read_u16(blk + 82u));
                unsigned char sc0 = scales[half * 8u + g * 2u];
                unsigned char sc1 = scales[half * 8u + g * 2u + 1u];
                unsigned int w0 = (read_u32_2b(qs + l4 * 4u) >> shift) & 0x03030303u;
                unsigned int w1 = (read_u32_2b(qs + 16u + l4 * 4u) >> shift) & 0x03030303u;
                int p0 = dp4a_u32_s32(w0, qx0, 0);
                int p1 = dp4a_u32_s32(w1, qx1, 0);
                vals[r] = dx * (d * (float)((sc0 & 0xFu) * p0 + (sc1 & 0xFu) * p1)
                              - dmin * (float)((sc0 >> 4) * sum_x0 + (sc1 >> 4) * sum_x1));
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    } else if (qtype == 21u) {
        unsigned int nb = K >> 8;
        unsigned int ib32 = tid >> 2;
        unsigned int l = tid & 3u;
        for (unsigned int b = 0u; b < nb; ++b) {
            unsigned int xb = b * 8u + ib32;
            int qx0 = xq[xb].qs[2u * l];
            int qx1 = xq[xb].qs[2u * l + 1u];
            float dx = xq[xb].d;
            float vals[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned char* blk = ws[r] + (size_t)b * 110u;
                float d = f16_to_f32(read_u16(blk));
                const unsigned char* qs = blk + 2u;
                const unsigned char* qh = blk + 66u;
                const unsigned char* signs = blk + 74u;
                const unsigned char* scales = blk + 106u;
                unsigned char sc_byte = scales[ib32 >> 1];
                int sc4 = (ib32 & 1u) ? (int)(sc_byte >> 4) : (int)(sc_byte & 0xFu);
                unsigned int qhb = qh[ib32];
                unsigned int g1 = IQ3S_GRID[qs[ib32 * 8u + 2u * l] | ((qhb << (8u - 2u * l)) & 256u)];
                unsigned int g2 = IQ3S_GRID[qs[ib32 * 8u + 2u * l + 1u] | ((qhb << (7u - 2u * l)) & 256u)];
                unsigned int sb = signs[ib32 * 4u + l];
                int sumi = dp4a_s32(apply_iq3s_signs(g1, sb & 0xFu), qx0, 0);
                sumi = dp4a_s32(apply_iq3s_signs(g2, sb >> 4), qx1, sumi);
                vals[r] = d * (float)(1 + 2 * sc4) * dx * (float)sumi;
            }
            s0 += vals[0]; s1 += vals[1]; s2 += vals[2]; s3 += vals[3];
        }
    }
    *out0 = warp_sum(s0);
    *out1 = warp_sum(s1);
    *out2 = warp_sum(s2);
    *out3 = warp_sum(s3);
}

__global__ void matvec_q8_1_dp4a_1row(
    const BlockQ8_1* __restrict__ Xq,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K, unsigned int qtype, unsigned int row_bytes
) {
    unsigned int row = blockIdx.x * 2u + threadIdx.y;
    if (row >= N) return;
    unsigned int tid = threadIdx.x;
    float s = dot_q8_1_dp4a_1(Xq, W + (size_t)row * row_bytes, K, qtype, tid);
    if (tid == 0u) Y[row] = s;
}

__global__ void matvec_q8_1_dp4a_4row(
    const BlockQ8_1* __restrict__ Xq,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int N, unsigned int K, unsigned int qtype, unsigned int row_bytes
) {
    unsigned int row0 = (blockIdx.x * 2u + threadIdx.y) * 4u;
    if (row0 >= N) return;
    unsigned int tid = threadIdx.x;
    const unsigned char* w0 = W + (size_t)row0 * row_bytes;
    const unsigned char* w1 = (row0 + 1u < N) ? (w0 + (size_t)row_bytes) : w0;
    const unsigned char* w2 = (row0 + 2u < N) ? (w1 + (size_t)row_bytes) : w0;
    const unsigned char* w3 = (row0 + 3u < N) ? (w2 + (size_t)row_bytes) : w0;
    float s0, s1, s2, s3;
    dot_q8_1_dp4a_4(Xq, w0, w1, w2, w3, K, qtype, tid, &s0, &s1, &s2, &s3);
    if (tid == 0u) {
        Y[row0] = s0;
        if (row0 + 1u < N) Y[row0 + 1u] = s1;
        if (row0 + 2u < N) Y[row0 + 2u] = s2;
        if (row0 + 3u < N) Y[row0 + 3u] = s3;
    }
}

// Fused MLP gate+up+GeGLU/SwiGLU using Q8_1 + dp4a (2 output rows = 4 weight rows per warp).
__global__ void mlp_gate_up_geglu_dp4a(
    const BlockQ8_1* __restrict__ Xq,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    float* __restrict__ Out,
    unsigned int N, unsigned int K, unsigned int qtype, unsigned int row_bytes, unsigned int mode
) {
    unsigned int row0 = (blockIdx.x * 2u + threadIdx.y) * 2u;
    if (row0 >= N) return;
    unsigned int tid = threadIdx.x;
    const unsigned char* wg0 = W_gate + (size_t)row0 * row_bytes;
    const unsigned char* wu0 = W_up   + (size_t)row0 * row_bytes;
    const unsigned char* wg1 = (row0 + 1u < N) ? (wg0 + (size_t)row_bytes) : wg0;
    const unsigned char* wu1 = (row0 + 1u < N) ? (wu0 + (size_t)row_bytes) : wu0;
    float g0, u0, g1, u1;
    dot_q8_1_dp4a_4(Xq, wg0, wu0, wg1, wu1, K, qtype, tid, &g0, &u0, &g1, &u1);
    if (tid == 0u) {
        Out[row0] = apply_act(g0, mode) * u0;
        if (row0 + 1u < N) Out[row0 + 1u] = apply_act(g1, mode) * u1;
    }
}

// Batched Q8_1 + dp4a GEMM for prefill (M >= 2):
// Grid: (ceil(N / 8), ceil(M / 4), 1), Block: (32, 2, 1).
__global__ void matmul_q8_1_dp4a_batch(
    const BlockQ8_1* __restrict__ Xq,
    const unsigned char* __restrict__ W,
    float* __restrict__ Y,
    unsigned int M, unsigned int N, unsigned int K, unsigned int qtype, unsigned int row_bytes
) {
    unsigned int row0 = (blockIdx.x * 2u + threadIdx.y) * 4u;
    if (row0 >= N) return;
    unsigned int t0 = blockIdx.y * 4u;
    if (t0 >= M) return;
    unsigned int tid = threadIdx.x;
    unsigned int nb = K >> 5;
    const unsigned char* w0 = W + (size_t)row0 * row_bytes;
    const unsigned char* w1 = (row0 + 1u < N) ? (w0 + (size_t)row_bytes) : w0;
    const unsigned char* w2 = (row0 + 2u < N) ? (w1 + (size_t)row_bytes) : w0;
    const unsigned char* w3 = (row0 + 3u < N) ? (w2 + (size_t)row_bytes) : w0;
    unsigned int t_end = (t0 + 4u < M) ? (t0 + 4u) : M;
    for (unsigned int t = t0; t < t_end; t++) {
        const BlockQ8_1* xq_t = Xq + (size_t)t * nb;
        float s0, s1, s2, s3;
        dot_q8_1_dp4a_4(xq_t, w0, w1, w2, w3, K, qtype, tid, &s0, &s1, &s2, &s3);
        if (tid == 0u) {
            float* yt = Y + (size_t)t * N;
            yt[row0] = s0;
            if (row0 + 1u < N) yt[row0 + 1u] = s1;
            if (row0 + 2u < N) yt[row0 + 2u] = s2;
            if (row0 + 3u < N) yt[row0 + 3u] = s3;
        }
    }
}

// Batched fused MLP gate+up+GeGLU/SwiGLU using Q8_1 + dp4a for prefill (M >= 2):
// Grid: (ceil(N / 4), ceil(M / 4), 1), Block: (32, 2, 1).
__global__ void mlp_gate_up_geglu_dp4a_batch(
    const BlockQ8_1* __restrict__ Xq,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    float* __restrict__ Out,
    unsigned int M, unsigned int N, unsigned int K, unsigned int qtype, unsigned int row_bytes, unsigned int mode
) {
    unsigned int row0 = (blockIdx.x * 2u + threadIdx.y) * 2u;
    if (row0 >= N) return;
    unsigned int t0 = blockIdx.y * 4u;
    if (t0 >= M) return;
    unsigned int tid = threadIdx.x;
    unsigned int nb = K >> 5;
    const unsigned char* wg0 = W_gate + (size_t)row0 * row_bytes;
    const unsigned char* wu0 = W_up   + (size_t)row0 * row_bytes;
    const unsigned char* wg1 = (row0 + 1u < N) ? (wg0 + (size_t)row_bytes) : wg0;
    const unsigned char* wu1 = (row0 + 1u < N) ? (wu0 + (size_t)row_bytes) : wu0;
    unsigned int t_end = (t0 + 4u < M) ? (t0 + 4u) : M;
    for (unsigned int t = t0; t < t_end; t++) {
        const BlockQ8_1* xq_t = Xq + (size_t)t * nb;
        float g0, u0, g1, u1;
        dot_q8_1_dp4a_4(xq_t, wg0, wu0, wg1, wu1, K, qtype, tid, &g0, &u0, &g1, &u1);
        if (tid == 0u) {
            float* ot = Out + (size_t)t * N;
            ot[row0] = apply_act(g0, mode) * u0;
            if (row0 + 1u < N) ot[row0 + 1u] = apply_act(g1, mode) * u1;
        }
    }
}

// Fused MoE gate+up+GeGLU using Q8_1 + dp4a for seq_len == 1 (2 rows = 4 weight rows per warp).
__global__ void moe_gate_up_geglu_dp4a(
    const BlockQ8_1* __restrict__ Xq,
    const unsigned char* __restrict__ W_gu,
    const unsigned int* __restrict__ exp_ids,
    float* __restrict__ Out_act,
    unsigned int top_k,
    unsigned int moe_inter,
    unsigned int hidden,
    unsigned int qtype,
    unsigned int row_bytes,
    unsigned long long expert_stride,
    unsigned int mode
) {
    unsigned int r0 = (blockIdx.x * 2u + threadIdx.y) * 2u;
    unsigned int k_idx = blockIdx.y;
    if (r0 >= moe_inter || k_idx >= top_k) return;
    unsigned int tid = threadIdx.x;
    unsigned int exp_id = exp_ids[k_idx];
    const unsigned char* w_exp = W_gu + (size_t)exp_id * (size_t)expert_stride;
    const unsigned char* wg0 = w_exp + (size_t)r0 * row_bytes;
    const unsigned char* wu0 = w_exp + (size_t)(r0 + moe_inter) * row_bytes;
    const unsigned char* wg1 = (r0 + 1u < moe_inter) ? (wg0 + (size_t)row_bytes) : wg0;
    const unsigned char* wu1 = (r0 + 1u < moe_inter) ? (wu0 + (size_t)row_bytes) : wu0;
    float g0, u0, g1, u1;
    dot_q8_1_dp4a_4(Xq, wg0, wu0, wg1, wu1, hidden, qtype, tid, &g0, &u0, &g1, &u1);
    if (tid == 0u) {
        Out_act[(size_t)k_idx * moe_inter + r0] = apply_act(g0, mode) * u0;
        if (r0 + 1u < moe_inter) {
            Out_act[(size_t)k_idx * moe_inter + r0 + 1u] = apply_act(g1, mode) * u1;
        }
    }
}

// Fused MoE down-projection + weighted reduction using Q8_1 + dp4a for seq_len == 1 (4 rows per warp).
__global__ void moe_down_reduce_dp4a(
    const BlockQ8_1* __restrict__ Act_q,
    const unsigned char* __restrict__ W_dn,
    const unsigned int* __restrict__ exp_ids,
    const float* __restrict__ exp_weights,
    float* __restrict__ Out,
    unsigned int top_k,
    unsigned int hidden,
    unsigned int moe_inter,
    unsigned int qtype,
    unsigned int row_bytes,
    unsigned long long expert_stride
) {
    unsigned int row0 = (blockIdx.x * 2u + threadIdx.y) * 4u;
    if (row0 >= hidden) return;
    unsigned int tid = threadIdx.x;
    unsigned int nb_inter = moe_inter >> 5;
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (unsigned int k_idx = 0u; k_idx < top_k; ++k_idx) {
        unsigned int exp_id = exp_ids[k_idx];
        const BlockQ8_1* aq = Act_q + (size_t)k_idx * nb_inter;
        const unsigned char* w0 = W_dn + (size_t)exp_id * (size_t)expert_stride + (size_t)row0 * row_bytes;
        const unsigned char* w1 = (row0 + 1u < hidden) ? (w0 + (size_t)row_bytes) : w0;
        const unsigned char* w2 = (row0 + 2u < hidden) ? (w1 + (size_t)row_bytes) : w0;
        const unsigned char* w3 = (row0 + 3u < hidden) ? (w2 + (size_t)row_bytes) : w0;
        float s0, s1, s2, s3;
        dot_q8_1_dp4a_4(aq, w0, w1, w2, w3, moe_inter, qtype, tid, &s0, &s1, &s2, &s3);
        if (tid == 0u) {
            float wt = exp_weights[k_idx];
            tot0 = fmaf(s0, wt, tot0);
            tot1 = fmaf(s1, wt, tot1);
            tot2 = fmaf(s2, wt, tot2);
            tot3 = fmaf(s3, wt, tot3);
        }
    }
    if (tid == 0u) {
        Out[row0] = tot0;
        if (row0 + 1u < hidden) Out[row0 + 1u] = tot1;
        if (row0 + 2u < hidden) Out[row0 + 2u] = tot2;
        if (row0 + 3u < hidden) Out[row0 + 3u] = tot3;
    }
}

// Coalesced 128-bit SMEM-staged exact-f32 fused MLP gate+up+GeGLU for Q4_0 (m == 1, zero __syncthreads).
__global__ void mlp_gate_up_geglu_q4_0_smem(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    float* __restrict__ Out,
    unsigned int N, unsigned int K, unsigned int row_bytes, unsigned int mode
) {
    __shared__ uint4 sm_w[4][36];

    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    if (row >= N) return;
    unsigned int nb = K >> 5;
    const unsigned char* wg = W_gate + (size_t)row * row_bytes;
    const unsigned char* wu = W_up   + (size_t)row * row_bytes;
    float g_sum = 0.0f, u_sum = 0.0f;

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        const float* xb = X + (size_t)(b0 + tid) * 32u;
        load_tile_coalesced(wg + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            g_sum += dot_q4_0_smem_block(blk, xb);
        }
        __syncwarp();
        load_tile_coalesced(wu + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            u_sum += dot_q4_0_smem_block(blk, xb);
        }
        __syncwarp();
    }

    g_sum = warp_sum(g_sum);
    u_sum = warp_sum(u_sum);
    if (tid == 0u) Out[row] = apply_act(g_sum, mode) * u_sum;
}

// Coalesced 128-bit SMEM-staged exact-f32 MoE gate+up+GeGLU for Q4_0 (zero __syncthreads).
__global__ void moe_gate_up_geglu_q4_0_smem(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W_gu,
    const unsigned int* __restrict__ exp_ids,
    float* __restrict__ Out_act,
    unsigned int seq_len,
    unsigned int top_k,
    unsigned int moe_inter,
    unsigned int hidden,
    unsigned int qtype,
    unsigned int row_bytes,
    unsigned long long expert_stride,
    unsigned int mode
) {
    (void)qtype;
    __shared__ uint4 sm_w[4][36];

    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int r = blockIdx.x * 4u + wid;
    unsigned int k_idx = blockIdx.y;
    unsigned int t = blockIdx.z;
    if (r >= moe_inter || k_idx >= top_k || t >= seq_len) return;

    unsigned int exp_id = exp_ids[(size_t)t * top_k + k_idx];
    const float* x_tok = X + (size_t)t * hidden;
    const unsigned char* w_exp = W_gu + (size_t)exp_id * (size_t)expert_stride;
    const unsigned char* wg = w_exp + (size_t)r * row_bytes;
    const unsigned char* wu = w_exp + (size_t)(r + moe_inter) * row_bytes;
    unsigned int nb = hidden >> 5;
    float g_sum = 0.0f, u_sum = 0.0f;

    for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
        unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
        const float* xb = x_tok + (size_t)(b0 + tid) * 32u;
        load_tile_coalesced(wg + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            g_sum += dot_q4_0_smem_block(blk, xb);
        }
        __syncwarp();
        load_tile_coalesced(wu + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
        if (tid < nblk) {
            const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
            u_sum += dot_q4_0_smem_block(blk, xb);
        }
        __syncwarp();
    }

    g_sum = warp_sum(g_sum);
    u_sum = warp_sum(u_sum);
    if (tid == 0u) {
        Out_act[((size_t)t * top_k + k_idx) * moe_inter + r] = apply_act(g_sum, mode) * u_sum;
    }
}

// Coalesced 128-bit SMEM-staged exact-f32 MoE down-projection + weighted reduction for Q4_0 (zero __syncthreads).
__global__ void moe_down_reduce_q4_0_smem(
    const float* __restrict__ Act,
    const unsigned char* __restrict__ W_dn,
    const unsigned int* __restrict__ exp_ids,
    const float* __restrict__ exp_weights,
    float* __restrict__ Out,
    unsigned int seq_len,
    unsigned int top_k,
    unsigned int hidden,
    unsigned int moe_inter,
    unsigned int qtype,
    unsigned int row_bytes,
    unsigned long long expert_stride
) {
    (void)qtype;
    __shared__ uint4 sm_w[4][36];

    unsigned int tid = threadIdx.x;
    unsigned int wid = threadIdx.y;
    unsigned int row = blockIdx.x * 4u + wid;
    unsigned int t = blockIdx.y;
    if (row >= hidden || t >= seq_len) return;

    unsigned int nb = moe_inter >> 5;
    float total = 0.0f;

    for (unsigned int k_idx = 0u; k_idx < top_k; ++k_idx) {
        unsigned int exp_id = exp_ids[(size_t)t * top_k + k_idx];
        const float* act_row = Act + ((size_t)t * top_k + k_idx) * moe_inter;
        const unsigned char* wrow = W_dn + (size_t)exp_id * (size_t)expert_stride + (size_t)row * row_bytes;
        float sum = 0.0f;

        for (unsigned int b0 = 0u; b0 < nb; b0 += 32u) {
            unsigned int nblk = (nb - b0 < 32u) ? (nb - b0) : 32u;
            load_tile_coalesced(wrow + (size_t)b0 * 18u, sm_w[wid], nblk * 18u, tid);
            if (tid < nblk) {
                const unsigned char* blk = ((const unsigned char*)sm_w[wid]) + tid * 18u;
                sum += dot_q4_0_smem_block(blk, act_row + (size_t)(b0 + tid) * 32u);
            }
            __syncwarp();
        }

        sum = warp_sum(sum);
        if (tid == 0u) {
            total = fmaf(sum, exp_weights[(size_t)t * top_k + k_idx], total);
        }
    }

    if (tid == 0u) {
        Out[(size_t)t * hidden + row] = total;
    }
}

// Fused dense MLP gate + up + GeGLU/SwiGLU in 1 launch (reads X once, zero intermediate VRAM).
__global__ void mlp_gate_up_geglu(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    float* __restrict__ Out,
    unsigned int M, unsigned int N, unsigned int K,
    unsigned int qtype, unsigned int row_bytes, unsigned int mode
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    unsigned int m_idx = blockIdx.y;
    if (row >= N || m_idx >= M) return;

    unsigned int tid = threadIdx.x;
    const float* xrow = X + (size_t)m_idx * K;
    const unsigned char* wg = W_gate + (size_t)row * row_bytes;
    const unsigned char* wu = W_up + (size_t)row * row_bytes;
    float g, u;
    dot_quant_warp_pair(xrow, wg, wu, K, qtype, tid, &g, &u);
    if (tid == 0u) {
        Out[(size_t)m_idx * N + row] = apply_act(g, mode) * u;
    }
}

// Batched fused MoE gate+up+GeGLU for all tokens `seq_len` and all `top_k` selected experts.
__global__ void moe_gate_up_geglu_quant(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W_gu,
    const unsigned int* __restrict__ exp_ids,
    float* __restrict__ Out_act,
    unsigned int seq_len,
    unsigned int top_k,
    unsigned int moe_inter,
    unsigned int hidden,
    unsigned int qtype,
    unsigned int row_bytes,
    unsigned long long expert_stride,
    unsigned int mode
) {
    unsigned int r = blockIdx.x * 4u + threadIdx.y;
    unsigned int k_idx = blockIdx.y;
    unsigned int t = blockIdx.z;
    if (r >= moe_inter || k_idx >= top_k || t >= seq_len) return;

    unsigned int tid = threadIdx.x;
    unsigned int exp_id = exp_ids[(size_t)t * top_k + k_idx];
    const float* x_tok = X + (size_t)t * hidden;
    const unsigned char* w_exp = W_gu + (size_t)exp_id * (size_t)expert_stride;
    float g, u;
    dot_quant_warp_pair(
        x_tok,
        w_exp + (size_t)r * row_bytes,
        w_exp + (size_t)(r + moe_inter) * row_bytes,
        hidden,
        qtype,
        tid,
        &g,
        &u
    );
    if (tid == 0u) {
        Out_act[((size_t)t * top_k + k_idx) * moe_inter + r] = apply_act(g, mode) * u;
    }
}

// Batched fused MoE down-projection + weighted sum across all `top_k` selected experts.
__global__ void moe_down_reduce_quant(
    const float* __restrict__ Act,
    const unsigned char* __restrict__ W_dn,
    const unsigned int* __restrict__ exp_ids,
    const float* __restrict__ exp_weights,
    float* __restrict__ Out,
    unsigned int seq_len,
    unsigned int top_k,
    unsigned int hidden,
    unsigned int moe_inter,
    unsigned int qtype,
    unsigned int row_bytes,
    unsigned long long expert_stride
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    unsigned int t = blockIdx.y;
    if (row >= hidden || t >= seq_len) return;

    unsigned int tid = threadIdx.x;
    float total = 0.0f;
    for (unsigned int k_idx = 0u; k_idx < top_k; ++k_idx) {
        unsigned int exp_id = exp_ids[(size_t)t * top_k + k_idx];
        const unsigned char* wrow = W_dn + (size_t)exp_id * (size_t)expert_stride + (size_t)row * row_bytes;
        const float* xrow = Act + ((size_t)t * top_k + k_idx) * moe_inter;
        float val = dot_quant_warp(xrow, wrow, moe_inter, qtype, tid);
        if (tid == 0u) {
            total = fmaf(val, exp_weights[(size_t)t * top_k + k_idx], total);
        }
    }
    if (tid == 0u) {
        Out[(size_t)t * hidden + row] = total;
    }
}

// Safe for in-place (X == Y): 4-warp (128-thread) vectorized float4 RMSNorm.
__global__ void rmsnorm_f32(
    const float* X,
    const float* __restrict__ W,
    float* Y,
    unsigned int rows, unsigned int D, float eps, unsigned int with_scale
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5;
    const float* xrow = X + (size_t)row * D;
    float* yrow = Y + (size_t)row * D;
    bool aligned4 = ((D & 3u) == 0u)
        && (((size_t)xrow & 15u) == 0u)
        && (((size_t)yrow & 15u) == 0u)
        && (!with_scale || (((size_t)W & 15u) == 0u));

    float ss = 0.0f;
    if (aligned4) {
        unsigned int d4 = D >> 2;
        const float4* x4 = (const float4*)xrow;
        for (unsigned int i = tid; i < d4; i += 128u) {
            float4 v = x4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    } else {
        for (unsigned int i = tid; i < D; i += 128u) {
            float v = xrow[i];
            ss = fmaf(v, v, ss);
        }
    }
    ss = warp_sum(ss);
    __shared__ float sm_ss[4];
    if (lane == 0u) sm_ss[wid] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3];
        sm_ss[0] = rsqrtf(total / (float)D + eps);
    }
    __syncthreads();
    float inv = sm_ss[0];

    if (aligned4) {
        unsigned int d4 = D >> 2;
        const float4* x4 = (const float4*)xrow;
        float4* y4 = (float4*)yrow;
        if (with_scale) {
            const float4* w4 = (const float4*)W;
            for (unsigned int i = tid; i < d4; i += 128u) {
                float4 v = x4[i];
                float4 wv = w4[i];
                y4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y,
                                    v.z * inv * wv.z, v.w * inv * wv.w);
            }
        } else {
            for (unsigned int i = tid; i < d4; i += 128u) {
                float4 v = x4[i];
                y4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            }
        }
    } else {
        for (unsigned int i = tid; i < D; i += 128u) {
            float v = xrow[i] * inv;
            if (with_scale) v *= W[i];
            yrow[i] = v;
        }
    }
}

// Fused `H[i] = (H[i] + rmsnorm(X, W)[i]) * out_scale` in 1 launch (4-warp float4 vectorized).
__global__ void rmsnorm_residual_add_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ H,
    unsigned int rows, unsigned int D, float eps, unsigned int with_scale, float out_scale
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5;
    const float* xrow = X + (size_t)row * D;
    float* hrow = H + (size_t)row * D;
    bool aligned4 = ((D & 3u) == 0u)
        && (((size_t)xrow & 15u) == 0u)
        && (((size_t)hrow & 15u) == 0u)
        && (!with_scale || (((size_t)W & 15u) == 0u));

    float ss = 0.0f;
    if (aligned4) {
        unsigned int d4 = D >> 2;
        const float4* x4 = (const float4*)xrow;
        for (unsigned int i = tid; i < d4; i += 128u) {
            float4 v = x4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    } else {
        for (unsigned int i = tid; i < D; i += 128u) {
            float v = xrow[i];
            ss = fmaf(v, v, ss);
        }
    }
    ss = warp_sum(ss);
    __shared__ float sm_ss[4];
    if (lane == 0u) sm_ss[wid] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3];
        sm_ss[0] = rsqrtf(total / (float)D + eps);
    }
    __syncthreads();
    float inv = sm_ss[0];

    if (aligned4) {
        unsigned int d4 = D >> 2;
        const float4* x4 = (const float4*)xrow;
        float4* h4 = (float4*)hrow;
        if (with_scale) {
            const float4* w4 = (const float4*)W;
            for (unsigned int i = tid; i < d4; i += 128u) {
                float4 v = x4[i];
                float4 wv = w4[i];
                float4 hv = h4[i];
                h4[i] = make_float4(
                    (hv.x + v.x * inv * wv.x) * out_scale,
                    (hv.y + v.y * inv * wv.y) * out_scale,
                    (hv.z + v.z * inv * wv.z) * out_scale,
                    (hv.w + v.w * inv * wv.w) * out_scale
                );
            }
        } else {
            for (unsigned int i = tid; i < d4; i += 128u) {
                float4 v = x4[i];
                float4 hv = h4[i];
                h4[i] = make_float4(
                    (hv.x + v.x * inv) * out_scale,
                    (hv.y + v.y * inv) * out_scale,
                    (hv.z + v.z * inv) * out_scale,
                    (hv.w + v.w * inv) * out_scale
                );
            }
        }
    } else {
        for (unsigned int i = tid; i < D; i += 128u) {
            float v = xrow[i] * inv;
            if (with_scale) v *= W[i];
            hrow[i] = (hrow[i] + v) * out_scale;
        }
    }
}

// Fused per-head RMSNorm + optional RoPE + optional direct write to KV cache at position (F32 or F16).
// Safe for in-place (X == Out when write_at_pos == 0 && out_is_f16 == 0).
__global__ void rmsnorm_rope_kv_f32(
    const float* X,
    const float* __restrict__ W,
    const float* __restrict__ inv_freq,
    void* Out,
    unsigned int seq_len,
    unsigned int past_len,
    const unsigned int* __restrict__ d_pos,
    unsigned int num_heads,
    unsigned int head_dim,
    float eps,
    unsigned int with_scale,
    unsigned int write_at_pos,
    unsigned int out_is_f16,
    unsigned int kv_ring_cap
) {
    unsigned int blk = blockIdx.x;
    if (blk >= seq_len * num_heads) return;
    unsigned int t = blk / num_heads;
    unsigned int h = blk % num_heads;
    unsigned int tid = threadIdx.x;
    unsigned int base_pos = (d_pos != nullptr) ? *d_pos : past_len;
    unsigned int pos = base_pos + t;

    const float* xrow = X + ((size_t)t * num_heads + h) * head_dim;
    unsigned int dst_t = write_at_pos ? ((kv_ring_cap > 0u) ? (pos % kv_ring_cap) : pos) : t;
    size_t dst_off = ((size_t)dst_t * num_heads + h) * head_dim;

    float inv = 1.0f;
    if (with_scale != 2u) {
        float ss = 0.0f;
        for (unsigned int i = tid; i < head_dim; i += 32u) {
            float v = xrow[i];
            ss = fmaf(v, v, ss);
        }
        ss = warp_sum(ss);
        ss = __shfl_sync(0xFFFFFFFFu, ss, 0);
        inv = rsqrtf(ss / (float)head_dim + eps);
    }

    unsigned int do_scale = (with_scale == 1u);
    if (out_is_f16) {
        unsigned short* orow16 = (unsigned short*)Out + dst_off;
        if (inv_freq != nullptr) {
            unsigned int half = head_dim >> 1;
            for (unsigned int i = tid; i < half; i += 32u) {
                float v1 = xrow[i] * inv;
                float v2 = xrow[half + i] * inv;
                if (do_scale) {
                    v1 *= W[i];
                    v2 *= W[half + i];
                }
                float angle = (float)pos * inv_freq[i];
                float s, c;
                sincosf(angle, &s, &c);
                orow16[i]        = f32_to_f16(fmaf(v1, c, -v2 * s));
                orow16[half + i] = f32_to_f16(fmaf(v2, c,  v1 * s));
            }
        } else {
            for (unsigned int i = tid; i < head_dim; i += 32u) {
                float v = xrow[i] * inv;
                if (do_scale) v *= W[i];
                orow16[i] = f32_to_f16(v);
            }
        }
    } else {
        float* orow = (float*)Out + dst_off;
        if (inv_freq != nullptr) {
            unsigned int half = head_dim >> 1;
            for (unsigned int i = tid; i < half; i += 32u) {
                float v1 = xrow[i] * inv;
                float v2 = xrow[half + i] * inv;
                if (do_scale) {
                    v1 *= W[i];
                    v2 *= W[half + i];
                }
                float angle = (float)pos * inv_freq[i];
                float s, c;
                sincosf(angle, &s, &c);
                orow[i]        = fmaf(v1, c, -v2 * s);
                orow[half + i] = fmaf(v2, c,  v1 * s);
            }
        } else {
            for (unsigned int i = tid; i < head_dim; i += 32u) {
                float v = xrow[i] * inv;
                if (do_scale) v *= W[i];
                orow[i] = v;
            }
        }
    }
}

__global__ void geglu_f32(
    const float* G,
    const float* __restrict__ U,
    float* O,
    unsigned int len, unsigned int mode
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;
    O[idx] = apply_act(G[idx], mode) * U[idx];
}

__global__ void rope_inplace_f32(
    float* __restrict__ X,
    const float* __restrict__ inv_freq,
    unsigned int seq_len,
    unsigned int past_len,
    unsigned int num_heads,
    unsigned int head_dim
) {
    unsigned int half = head_dim >> 1;
    unsigned int total = seq_len * num_heads * half;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int i = idx % half;
    unsigned int th = idx / half;
    unsigned int h = th % num_heads;
    unsigned int t = th / num_heads;

    float angle = (float)(past_len + t) * inv_freq[i];
    float s, c;
    sincosf(angle, &s, &c);
    size_t base = ((size_t)t * num_heads + h) * head_dim;
    float x1 = X[base + i];
    float x2 = X[base + half + i];
    X[base + i]        = fmaf(x1, c, -x2 * s);
    X[base + half + i] = fmaf(x2, c,  x1 * s);
}

// 4-warp FlashDecoding split-KV GQA attention (supports head_dim <= 512, F32 or F16 KV, causal, sliding, vision-bidir).
__global__ void gqa_attn_f32(
    const float* __restrict__ Q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const int* __restrict__ vis_bids,
    float* __restrict__ O,
    unsigned int seq_len,
    unsigned int past_len,
    unsigned int total_kv,
    const unsigned int* __restrict__ d_pos,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int sliding_window,
    unsigned int has_vis_bidir,
    unsigned int kv_is_f16,
    unsigned int kv_ring_cap
) {
    unsigned int qi = blockIdx.x;
    unsigned int h  = blockIdx.y;
    if (qi >= seq_len || h >= num_heads) return;

    if (d_pos != nullptr) {
        past_len = *d_pos;
        total_kv = past_len + seq_len;
    }

    unsigned int tid = threadIdx.x;
    unsigned int w   = threadIdx.y; // 0..3
    unsigned int kv_groups = num_heads / num_kv_heads;
    unsigned int kvh = h / kv_groups;
    unsigned int q_pos = past_len + qi;

    const float* q_vec = Q + ((size_t)qi * num_heads + h) * head_dim;
    float q_reg[16];
    float o_reg[16];
    for (unsigned int i = 0u; i < 16u; ++i) o_reg[i] = 0.0f;
    unsigned int n_elems = (head_dim + 31u) / 32u;
    for (unsigned int i = 0u; i < n_elems; ++i) {
        unsigned int d = tid + i * 32u;
        q_reg[i] = (d < head_dim) ? q_vec[d] : 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    const float* K_f32 = (const float*)K_cache;
    const float* V_f32 = (const float*)V_cache;
    const unsigned short* K_f16 = (const unsigned short*)K_cache;
    const unsigned short* V_f16 = (const unsigned short*)V_cache;
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][512];

    if (has_vis_bidir) {
        int qb = vis_bids[qi];
        for (unsigned int ki = w; ki < total_kv; ki += 4u) {
            bool causal = (ki <= q_pos);
            bool same_block = (qb >= 0 && ki >= past_len && qb == vis_bids[ki - past_len]);
            unsigned int dist = (q_pos >= ki) ? (q_pos - ki) : (ki - q_pos);
            bool in_win = (sliding_window == 0u) || (dist < sliding_window);
            if (!((causal || same_block) && in_win)) continue;

            unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
            size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * head_dim;
            float dot = 0.0f;
            if (kv_is_f16) {
                const unsigned short* k_vec = K_f16 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) dot = fmaf(q_reg[i], f16_to_f32(k_vec[d]), dot);
                }
            } else {
                const float* k_vec = K_f32 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) dot = fmaf(q_reg[i], k_vec[d], dot);
                }
            }
            dot = warp_sum(dot);
            float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

            float new_m = fmaxf(m_max, s);
            float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
            float exp_s   = expf(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            if (kv_is_f16) {
                const unsigned short* v_vec = V_f16 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) o_reg[i] = fmaf(exp_s, f16_to_f32(v_vec[d]), o_reg[i] * exp_old);
                }
            } else {
                const float* v_vec = V_f32 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) o_reg[i] = fmaf(exp_s, v_vec[d], o_reg[i] * exp_old);
                }
            }
        }
    } else {
        unsigned int ki_end = (q_pos + 1u < total_kv) ? (q_pos + 1u) : total_kv;
        unsigned int ki_start = (sliding_window > 0u && q_pos + 1u > sliding_window)
                              ? (q_pos + 1u - sliding_window) : 0u;
        if (kv_is_f16 && ((head_dim & 7u) == 0u)) {
            unsigned int n_vec = (head_dim / 8u + 31u) / 32u;
            for (unsigned int v = 0u; v < n_vec; ++v) {
                unsigned int d0 = (tid + v * 32u) * 8u;
                if (d0 < head_dim) {
                    const float4* q4 = (const float4*)(q_vec + d0);
                    float4 qa = q4[0];
                    float4 qb = q4[1];
                    q_reg[v * 8u + 0u] = qa.x; q_reg[v * 8u + 1u] = qa.y;
                    q_reg[v * 8u + 2u] = qa.z; q_reg[v * 8u + 3u] = qa.w;
                    q_reg[v * 8u + 4u] = qb.x; q_reg[v * 8u + 5u] = qb.y;
                    q_reg[v * 8u + 6u] = qb.z; q_reg[v * 8u + 7u] = qb.w;
                }
            }
            for (unsigned int ki = ki_start + w; ki < ki_end; ki += 4u) {
                unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
                size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * head_dim;
                const uint4* k_v4 = (const uint4*)(K_f16 + kv_off);
                float dot = 0.0f;
                for (unsigned int v = 0u; v < n_vec; ++v) {
                    unsigned int vec_idx = tid + v * 32u;
                    if (vec_idx * 8u < head_dim) {
                        uint4 kv = k_v4[vec_idx];
                        dot = fmaf(q_reg[v * 8u + 0u], f16_to_f32((unsigned short)(kv.x & 0xFFFFu)), dot);
                        dot = fmaf(q_reg[v * 8u + 1u], f16_to_f32((unsigned short)(kv.x >> 16)),      dot);
                        dot = fmaf(q_reg[v * 8u + 2u], f16_to_f32((unsigned short)(kv.y & 0xFFFFu)), dot);
                        dot = fmaf(q_reg[v * 8u + 3u], f16_to_f32((unsigned short)(kv.y >> 16)),      dot);
                        dot = fmaf(q_reg[v * 8u + 4u], f16_to_f32((unsigned short)(kv.z & 0xFFFFu)), dot);
                        dot = fmaf(q_reg[v * 8u + 5u], f16_to_f32((unsigned short)(kv.z >> 16)),      dot);
                        dot = fmaf(q_reg[v * 8u + 6u], f16_to_f32((unsigned short)(kv.w & 0xFFFFu)), dot);
                        dot = fmaf(q_reg[v * 8u + 7u], f16_to_f32((unsigned short)(kv.w >> 16)),      dot);
                    }
                }
                dot = warp_sum(dot);
                float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

                float new_m = fmaxf(m_max, s);
                float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
                float exp_s   = expf(s - new_m);
                l_sum = l_sum * exp_old + exp_s;
                m_max = new_m;

                const uint4* v_v4 = (const uint4*)(V_f16 + kv_off);
                for (unsigned int v = 0u; v < n_vec; ++v) {
                    unsigned int vec_idx = tid + v * 32u;
                    if (vec_idx * 8u < head_dim) {
                        uint4 vv = v_v4[vec_idx];
                        o_reg[v * 8u + 0u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.x & 0xFFFFu)), o_reg[v * 8u + 0u] * exp_old);
                        o_reg[v * 8u + 1u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.x >> 16)),      o_reg[v * 8u + 1u] * exp_old);
                        o_reg[v * 8u + 2u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.y & 0xFFFFu)), o_reg[v * 8u + 2u] * exp_old);
                        o_reg[v * 8u + 3u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.y >> 16)),      o_reg[v * 8u + 3u] * exp_old);
                        o_reg[v * 8u + 4u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.z & 0xFFFFu)), o_reg[v * 8u + 4u] * exp_old);
                        o_reg[v * 8u + 5u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.z >> 16)),      o_reg[v * 8u + 5u] * exp_old);
                        o_reg[v * 8u + 6u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.w & 0xFFFFu)), o_reg[v * 8u + 6u] * exp_old);
                        o_reg[v * 8u + 7u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.w >> 16)),      o_reg[v * 8u + 7u] * exp_old);
                    }
                }
            }
            if (tid == 0u) {
                sm_m[w] = m_max;
                sm_l[w] = l_sum;
            }
            for (unsigned int v = 0u; v < n_vec; ++v) {
                unsigned int d0 = (tid + v * 32u) * 8u;
                if (d0 < head_dim) {
                    for (unsigned int j = 0u; j < 8u; ++j) {
                        sm_o[w][d0 + j] = o_reg[v * 8u + j];
                    }
                }
            }
            __syncthreads();
            if (w == 0u) {
                float g_m = -1e30f;
                for (unsigned int j = 0u; j < 4u; ++j) {
                    if (sm_l[j] > 0.0f) g_m = fmaxf(g_m, sm_m[j]);
                }
                float a0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - g_m) : 0.0f;
                float a1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - g_m) : 0.0f;
                float a2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - g_m) : 0.0f;
                float a3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - g_m) : 0.0f;
                float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
                float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
                float* o_vec = O + ((size_t)qi * num_heads + h) * head_dim;
                for (unsigned int d = tid; d < head_dim; d += 32u) {
                    float acc = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                              + a2 * sm_o[2][d] + a3 * sm_o[3][d];
                    o_vec[d] = acc * inv_l;
                }
            }
            return;
        }
        if (kv_is_f16) {
            for (unsigned int ki = ki_start + w; ki < ki_end; ki += 4u) {
                unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
            size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * head_dim;
                const unsigned short* k_vec = K_f16 + kv_off;
                float dot = 0.0f;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) dot = fmaf(q_reg[i], f16_to_f32(k_vec[d]), dot);
                }
                dot = warp_sum(dot);
                float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

                float new_m = fmaxf(m_max, s);
                float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
                float exp_s   = expf(s - new_m);
                l_sum = l_sum * exp_old + exp_s;
                m_max = new_m;

                const unsigned short* v_vec = V_f16 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) o_reg[i] = fmaf(exp_s, f16_to_f32(v_vec[d]), o_reg[i] * exp_old);
                }
            }
        } else {
            for (unsigned int ki = ki_start + w; ki < ki_end; ki += 4u) {
                unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
            size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * head_dim;
                const float* k_vec = K_f32 + kv_off;
                float dot = 0.0f;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) dot = fmaf(q_reg[i], k_vec[d], dot);
                }
                dot = warp_sum(dot);
                float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

                float new_m = fmaxf(m_max, s);
                float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
                float exp_s   = expf(s - new_m);
                l_sum = l_sum * exp_old + exp_s;
                m_max = new_m;

                const float* v_vec = V_f32 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) o_reg[i] = fmaf(exp_s, v_vec[d], o_reg[i] * exp_old);
                }
            }
        }
    }

    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    for (unsigned int i = 0u; i < n_elems; ++i) {
        unsigned int d = tid + i * 32u;
        if (d < head_dim) sm_o[w][d] = o_reg[i];
    }
    __syncthreads();

    if (w == 0u) {
        float g_m = -1e30f;
        for (unsigned int j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = fmaxf(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        float* o_vec = O + ((size_t)qi * num_heads + h) * head_dim;
        for (unsigned int i = 0u; i < n_elems; ++i) {
            unsigned int d = tid + i * 32u;
            if (d < head_dim) {
                float acc = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                          + a2 * sm_o[2][d] + a3 * sm_o[3][d];
                o_vec[d] = acc * inv_l;
            }
        }
    }
}

// FlashDecoding Split-KV Stage 1 for single-token decode: grid=(num_splits, num_heads, 1), block=(32, 4, 1).
// Uses 128-bit uint4 vectorized loads (8x F16 per load) when kv_is_f16 && (head_dim % 8 == 0).
__global__ void gqa_attn_split_f32(
    const float* __restrict__ Q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    float* __restrict__ split_out,
    unsigned int past_len,
    unsigned int total_kv,
    const unsigned int* __restrict__ d_pos,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int sliding_window,
    unsigned int kv_is_f16,
    unsigned int kv_ring_cap,
    unsigned int num_splits
) {
    unsigned int sp = blockIdx.x;
    unsigned int h  = blockIdx.y;
    if (sp >= num_splits || h >= num_heads) return;

    if (d_pos != nullptr) {
        past_len = *d_pos;
        total_kv = past_len + 1u;
    }

    unsigned int tid = threadIdx.x;
    unsigned int w   = threadIdx.y;
    unsigned int q_pos = past_len;
    unsigned int ki_end = (q_pos + 1u < total_kv) ? (q_pos + 1u) : total_kv;
    unsigned int ki_start = (sliding_window > 0u && q_pos + 1u > sliding_window)
                          ? (q_pos + 1u - sliding_window) : 0u;
    unsigned int kv_len = (ki_end > ki_start) ? (ki_end - ki_start) : 0u;
    unsigned int chunk = (kv_len + num_splits - 1u) / num_splits;
    unsigned int s_start = ki_start + sp * chunk;
    unsigned int s_end = s_start + chunk;
    if (s_end > ki_end) s_end = ki_end;

    size_t out_stride = (size_t)(2u + head_dim);
    float* sp_dst = split_out + ((size_t)h * num_splits + sp) * out_stride;

    if (s_start >= s_end) {
        if (w == 0u && tid == 0u) {
            sp_dst[0] = -1e30f;
            sp_dst[1] = 0.0f;
        }
        return;
    }

    unsigned int kv_groups = num_heads / num_kv_heads;
    unsigned int kvh = h / kv_groups;
    const float* q_vec = Q + (size_t)h * head_dim;

    float q_reg[16];
    float o_reg[16];
    for (unsigned int i = 0u; i < 16u; ++i) o_reg[i] = 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][512];

    if (kv_is_f16 && ((head_dim & 7u) == 0u)) {
        const unsigned short* K_f16 = (const unsigned short*)K_cache;
        const unsigned short* V_f16 = (const unsigned short*)V_cache;
        unsigned int n_vec = (head_dim / 8u + 31u) / 32u;
        for (unsigned int v = 0u; v < n_vec; ++v) {
            unsigned int d0 = (tid + v * 32u) * 8u;
            if (d0 < head_dim) {
                const float4* q4 = (const float4*)(q_vec + d0);
                float4 qa = q4[0];
                float4 qb = q4[1];
                q_reg[v * 8u + 0u] = qa.x; q_reg[v * 8u + 1u] = qa.y;
                q_reg[v * 8u + 2u] = qa.z; q_reg[v * 8u + 3u] = qa.w;
                q_reg[v * 8u + 4u] = qb.x; q_reg[v * 8u + 5u] = qb.y;
                q_reg[v * 8u + 6u] = qb.z; q_reg[v * 8u + 7u] = qb.w;
            }
        }
        for (unsigned int ki = s_start + w; ki < s_end; ki += 4u) {
            unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
            size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * head_dim;
            const uint4* k_v4 = (const uint4*)(K_f16 + kv_off);
            float dot = 0.0f;
            for (unsigned int v = 0u; v < n_vec; ++v) {
                unsigned int vec_idx = tid + v * 32u;
                if (vec_idx * 8u < head_dim) {
                    uint4 kv = k_v4[vec_idx];
                    dot = fmaf(q_reg[v * 8u + 0u], f16_to_f32((unsigned short)(kv.x & 0xFFFFu)), dot);
                    dot = fmaf(q_reg[v * 8u + 1u], f16_to_f32((unsigned short)(kv.x >> 16)),      dot);
                    dot = fmaf(q_reg[v * 8u + 2u], f16_to_f32((unsigned short)(kv.y & 0xFFFFu)), dot);
                    dot = fmaf(q_reg[v * 8u + 3u], f16_to_f32((unsigned short)(kv.y >> 16)),      dot);
                    dot = fmaf(q_reg[v * 8u + 4u], f16_to_f32((unsigned short)(kv.z & 0xFFFFu)), dot);
                    dot = fmaf(q_reg[v * 8u + 5u], f16_to_f32((unsigned short)(kv.z >> 16)),      dot);
                    dot = fmaf(q_reg[v * 8u + 6u], f16_to_f32((unsigned short)(kv.w & 0xFFFFu)), dot);
                    dot = fmaf(q_reg[v * 8u + 7u], f16_to_f32((unsigned short)(kv.w >> 16)),      dot);
                }
            }
            dot = warp_sum(dot);
            float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

            float new_m = fmaxf(m_max, s);
            float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
            float exp_s   = expf(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            const uint4* v_v4 = (const uint4*)(V_f16 + kv_off);
            for (unsigned int v = 0u; v < n_vec; ++v) {
                unsigned int vec_idx = tid + v * 32u;
                if (vec_idx * 8u < head_dim) {
                    uint4 vv = v_v4[vec_idx];
                    o_reg[v * 8u + 0u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.x & 0xFFFFu)), o_reg[v * 8u + 0u] * exp_old);
                    o_reg[v * 8u + 1u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.x >> 16)),      o_reg[v * 8u + 1u] * exp_old);
                    o_reg[v * 8u + 2u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.y & 0xFFFFu)), o_reg[v * 8u + 2u] * exp_old);
                    o_reg[v * 8u + 3u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.y >> 16)),      o_reg[v * 8u + 3u] * exp_old);
                    o_reg[v * 8u + 4u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.z & 0xFFFFu)), o_reg[v * 8u + 4u] * exp_old);
                    o_reg[v * 8u + 5u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.z >> 16)),      o_reg[v * 8u + 5u] * exp_old);
                    o_reg[v * 8u + 6u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.w & 0xFFFFu)), o_reg[v * 8u + 6u] * exp_old);
                    o_reg[v * 8u + 7u] = fmaf(exp_s, f16_to_f32((unsigned short)(vv.w >> 16)),      o_reg[v * 8u + 7u] * exp_old);
                }
            }
        }
        for (unsigned int v = 0u; v < n_vec; ++v) {
            unsigned int d0 = (tid + v * 32u) * 8u;
            if (d0 < head_dim) {
                for (unsigned int j = 0u; j < 8u; ++j) {
                    sm_o[w][d0 + j] = o_reg[v * 8u + j];
                }
            }
        }
    } else {
        unsigned int n_elems = (head_dim + 31u) / 32u;
        for (unsigned int i = 0u; i < n_elems; ++i) {
            unsigned int d = tid + i * 32u;
            q_reg[i] = (d < head_dim) ? q_vec[d] : 0.0f;
        }
        const float* K_f32 = (const float*)K_cache;
        const float* V_f32 = (const float*)V_cache;
        const unsigned short* K_f16 = (const unsigned short*)K_cache;
        const unsigned short* V_f16 = (const unsigned short*)V_cache;
        for (unsigned int ki = s_start + w; ki < s_end; ki += 4u) {
            unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
            size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * head_dim;
            float dot = 0.0f;
            if (kv_is_f16) {
                const unsigned short* k_vec = K_f16 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) dot = fmaf(q_reg[i], f16_to_f32(k_vec[d]), dot);
                }
            } else {
                const float* k_vec = K_f32 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) dot = fmaf(q_reg[i], k_vec[d], dot);
                }
            }
            dot = warp_sum(dot);
            float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

            float new_m = fmaxf(m_max, s);
            float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
            float exp_s   = expf(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            if (kv_is_f16) {
                const unsigned short* v_vec = V_f16 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) o_reg[i] = fmaf(exp_s, f16_to_f32(v_vec[d]), o_reg[i] * exp_old);
                }
            } else {
                const float* v_vec = V_f32 + kv_off;
                for (unsigned int i = 0u; i < n_elems; ++i) {
                    unsigned int d = tid + i * 32u;
                    if (d < head_dim) o_reg[i] = fmaf(exp_s, v_vec[d], o_reg[i] * exp_old);
                }
            }
        }
        for (unsigned int i = 0u; i < n_elems; ++i) {
            unsigned int d = tid + i * 32u;
            if (d < head_dim) sm_o[w][d] = o_reg[i];
        }
    }

    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    __syncthreads();

    if (w == 0u) {
        float g_m = -1e30f;
        for (unsigned int j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = fmaxf(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        if (tid == 0u) {
            sp_dst[0] = g_m;
            sp_dst[1] = g_l;
        }
        for (unsigned int d = tid; d < head_dim; d += 32u) {
            sp_dst[2u + d] = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                           + a2 * sm_o[2][d] + a3 * sm_o[3][d];
        }
    }
}

// FlashDecoding Split-KV Stage 2 reduction: grid=(num_heads, 1, 1), block=(128, 1, 1).
__global__ void gqa_attn_reduce_f32(
    const float* __restrict__ split_out,
    float* __restrict__ O,
    unsigned int num_heads,
    unsigned int head_dim,
    unsigned int num_splits
) {
    unsigned int h = blockIdx.x;
    if (h >= num_heads) return;
    unsigned int tid = threadIdx.x;

    size_t stride = (size_t)(2u + head_dim);
    const float* base = split_out + (size_t)h * num_splits * stride;

    __shared__ float sm_alpha[64];
    __shared__ float sm_inv_l;

    if (tid == 0u) {
        float g_m = -1e30f;
        for (unsigned int sp = 0u; sp < num_splits; ++sp) {
            const float* p = base + (size_t)sp * stride;
            if (p[1] > 0.0f) g_m = fmaxf(g_m, p[0]);
        }
        float g_l = 0.0f;
        for (unsigned int sp = 0u; sp < num_splits; ++sp) {
            const float* p = base + (size_t)sp * stride;
            float sl = p[1];
            float a = (sl > 0.0f) ? expf(p[0] - g_m) : 0.0f;
            sm_alpha[sp] = a;
            g_l += sl * a;
        }
        sm_inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    }
    __syncthreads();

    float inv_l = sm_inv_l;
    float* o_vec = O + (size_t)h * head_dim;
    for (unsigned int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int sp = 0u; sp < num_splits; ++sp) {
            float a = sm_alpha[sp];
            if (a != 0.0f) {
                acc = fmaf(a, base[(size_t)sp * stride + 2u + d], acc);
            }
        }
        o_vec[d] = acc * inv_l;
    }
}

__global__ void residual_add_f32(
    float* dst, const float* a, const float* b, unsigned int len
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) dst[idx] = a[idx] + b[idx];
}

__global__ void scale_inplace_f32(float* x, float scale, unsigned int len) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) x[idx] *= scale;
}

__global__ void ple_combine_f32(
    const float* normed, const float* token_ple, float* out, unsigned int len, float scale
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) out[idx] = (normed[idx] + token_ple[idx]) * scale;
}

__global__ void ple_gate_act_mul_f32(
    const float* gate,
    const float* __restrict__ all_ple,
    float* out,
    unsigned int seq_len,
    unsigned int num_layers,
    unsigned int layer_idx,
    unsigned int ple_dim,
    unsigned int mode
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * ple_dim) return;
    unsigned int t = idx / ple_dim;
    unsigned int d = idx % ple_dim;
    float p = all_ple[((size_t)t * num_layers + layer_idx) * ple_dim + d];
    out[idx] = apply_act(gate[idx], mode) * p;
}

__global__ void moe_router_scale_f32(
    const float* x,
    const float* __restrict__ router_scale,
    float* out,
    unsigned int seq_len,
    unsigned int hidden,
    float root_inv
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * hidden) return;
    unsigned int d = idx % hidden;
    out[idx] = x[idx] * router_scale[d] * root_inv;
}

// On-GPU MoE softmax + deterministic top-K expert selection + renormalization + per_expert_scale.
__global__ void moe_topk_softmax_f32(
    const float* __restrict__ scores,
    const float* __restrict__ per_expert_scale,
    unsigned int* __restrict__ out_ids,
    float* __restrict__ out_wts,
    unsigned int seq_len,
    unsigned int num_experts,
    unsigned int top_k
) {
    unsigned int t = blockIdx.x;
    if (t >= seq_len) return;
    unsigned int tid = threadIdx.x;
    const float* srow = scores + (size_t)t * num_experts;

    __shared__ float sm_p[512];

    // 1. Warp max
    float local_max = -1e30f;
    for (unsigned int e = tid; e < num_experts; e += 32u) {
        local_max = fmaxf(local_max, srow[e]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    }
    float max_val = __shfl_sync(0xFFFFFFFFu, local_max, 0);

    // 2. Exp + warp sum
    float local_sum = 0.0f;
    for (unsigned int e = tid; e < num_experts; e += 32u) {
        float ev = expf(srow[e] - max_val);
        sm_p[e] = ev;
        local_sum += ev;
    }
    float sum_val = __shfl_sync(0xFFFFFFFFu, warp_sum(local_sum), 0);
    float inv_sum = (sum_val > 0.0f) ? (1.0f / sum_val) : 0.0f;
    for (unsigned int e = tid; e < num_experts; e += 32u) {
        sm_p[e] *= inv_sum;
    }
    __syncwarp();

    // 3. Deterministic top-K selection (tie-breaks toward smaller expert index)
    unsigned int sel_ids[16];
    float sel_p[16];
    float w_sum = 0.0f;

    for (unsigned int k = 0u; k < top_k; ++k) {
        float best_v = -1.0f;
        unsigned int best_i = 0xFFFFFFFFu;
        for (unsigned int e = tid; e < num_experts; e += 32u) {
            float v = sm_p[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            unsigned int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (tid == 0u) {
            if (best_i >= num_experts) {
                best_i = 0u;
                best_v = 0.0f;
            }
            sel_ids[k] = best_i;
            sel_p[k] = best_v;
            w_sum += best_v;
            sm_p[best_i] = -2.0f;
        }
        __syncwarp();
    }

    if (tid == 0u) {
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        for (unsigned int k = 0u; k < top_k; ++k) {
            unsigned int id = sel_ids[k];
            float sc = (per_expert_scale != nullptr) ? per_expert_scale[id] : 1.0f;
            out_ids[(size_t)t * top_k + k] = id;
            out_wts[(size_t)t * top_k + k] = (sel_p[k] * inv_w) * sc;
        }
    }
}

__global__ void softcap_inplace_f32(float* logits, unsigned int len, float cap) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        logits[idx] = tanhf(logits[idx] / cap) * cap;
    }
}

__global__ void argmax_stage1_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    unsigned int* __restrict__ out_idxs,
    unsigned int len
) {
    unsigned int tid = threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;
    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0xFFFFFFFFu;

    for (unsigned int i = blockIdx.x * blockDim.x + tid; i < len; i += stride) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        unsigned int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sm_v[8];
    __shared__ unsigned int sm_i[8];
    unsigned int warp_id = tid >> 5;
    unsigned int lane_id = tid & 31u;
    if (lane_id == 0u) {
        sm_v[warp_id] = best_v;
        sm_i[warp_id] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = sm_v[0];
        unsigned int bi = sm_i[0];
        for (unsigned int w = 1u; w < 8u; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                bv = sm_v[w];
                bi = sm_i[w];
            }
        }
        out_vals[blockIdx.x] = bv;
        out_idxs[blockIdx.x] = bi;
    }
}

__global__ void argmax_stage2_f32(
    const float* __restrict__ in_vals,
    const unsigned int* __restrict__ in_idxs,
    unsigned int* __restrict__ out_idx,
    unsigned int n_blocks
) {
    unsigned int tid = threadIdx.x;
    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0xFFFFFFFFu;
    for (unsigned int i = tid; i < n_blocks; i += blockDim.x) {
        float v = in_vals[i];
        unsigned int idx = in_idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        unsigned int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sm_v[4];
    __shared__ unsigned int sm_i[4];
    unsigned int warp_id = tid >> 5;
    unsigned int lane_id = tid & 31u;
    if (lane_id == 0u) {
        sm_v[warp_id] = best_v;
        sm_i[warp_id] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = sm_v[0];
        unsigned int bi = sm_i[0];
        for (unsigned int w = 1u; w < 4u; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                bv = sm_v[w];
                bi = sm_i[w];
            }
        }
        out_idx[0] = (bi == 0xFFFFFFFFu) ? 0u : bi;
    }
}

__global__ void concat_two_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ Out,
    unsigned int seq_len,
    unsigned int dim
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * dim) return;
    unsigned int t = idx / dim;
    unsigned int d = idx % dim;
    size_t obase = (size_t)t * (2u * dim);
    Out[obase + d]       = A[idx];
    Out[obase + dim + d] = B[idx];
}

__global__ void vision_attn_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const unsigned char* __restrict__ pad_mask,
    float* __restrict__ O,
    unsigned int num_patches,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int head_dim
) {
    unsigned int qi = blockIdx.x;
    unsigned int h  = blockIdx.y;
    if (qi >= num_patches || h >= num_heads) return;

    unsigned int tid = threadIdx.x;
    float* o_vec = O + ((size_t)qi * num_heads + h) * head_dim;
    if (pad_mask[qi]) {
        for (unsigned int d = tid; d < head_dim; d += 32u) o_vec[d] = 0.0f;
        return;
    }

    unsigned int kv_groups = num_heads / num_kv_heads;
    unsigned int kvh = h / kv_groups;
    const float* q_vec = Q + ((size_t)qi * num_heads + h) * head_dim;

    float q_reg[8];
    float o_reg[8];
    unsigned int n_elems = (head_dim + 31u) / 32u;
    for (unsigned int i = 0u; i < n_elems; ++i) {
        unsigned int d = tid + i * 32u;
        q_reg[i] = (d < head_dim) ? q_vec[d] : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (unsigned int ki = 0u; ki < num_patches; ++ki) {
        if (pad_mask[ki]) continue;
        const float* k_vec = K + ((size_t)ki * num_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (unsigned int i = 0u; i < n_elems; ++i) {
            unsigned int d = tid + i * 32u;
            if (d < head_dim) dot = fmaf(q_reg[i], k_vec[d], dot);
        }
        dot = warp_sum(dot);
        float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

        float new_m = fmaxf(m_max, s);
        float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
        float exp_s   = expf(s - new_m);
        l_sum = l_sum * exp_old + exp_s;
        m_max = new_m;

        const float* v_vec = V + ((size_t)ki * num_kv_heads + kvh) * head_dim;
        for (unsigned int i = 0u; i < n_elems; ++i) {
            unsigned int d = tid + i * 32u;
            if (d < head_dim) o_reg[i] = fmaf(exp_s, v_vec[d], o_reg[i] * exp_old);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (unsigned int i = 0u; i < n_elems; ++i) {
        unsigned int d = tid + i * 32u;
        if (d < head_dim) o_vec[d] = o_reg[i] * inv_l;
    }
}

// ============================================================================
// Dedicated Q8_0 KV-cache kernels (isolated so F32/F16 fast paths keep
// zero extra shared memory and minimal register pressure).
//
// In-VRAM per-head layout for each (slot, kvh) with head_dim % 32 == 0
// (n_blks = head_dim / 32, row_bytes = n_blks * 34):
//   [quants: head_dim int8 bytes][scales: n_blks * 2 little-endian f16 bytes]
// For Gemma 4's head_dim = 256 (row_bytes = 272) and head_dim = 512
// (row_bytes = 544), both row_bytes and head_dim are multiples of 16, so
// every head's int8 payload is 16-byte aligned for single-instruction
// uint2 (256) / uint4 (512) coalesced loads with zero padding overhead and
// exact f32 Q × Q8_0 K/V numerical parity.
// ============================================================================

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float dot4_s8_add(
    float q0, float q1, float q2, float q3,
    unsigned int w, float acc
) {
    acc = fmaf(q0, (float)(signed char)(w & 0xFFu), acc);
    acc = fmaf(q1, (float)(signed char)((w >> 8) & 0xFFu), acc);
    acc = fmaf(q2, (float)(signed char)((w >> 16) & 0xFFu), acc);
    acc = fmaf(q3, (float)(signed char)(w >> 24), acc);
    return acc;
}

__device__ __forceinline__ void axpy4_s8(
    float* o, unsigned int w, float vs, float exp_old
) {
    o[0] = fmaf(vs, (float)(signed char)(w & 0xFFu), o[0] * exp_old);
    o[1] = fmaf(vs, (float)(signed char)((w >> 8) & 0xFFu), o[1] * exp_old);
    o[2] = fmaf(vs, (float)(signed char)((w >> 16) & 0xFFu), o[2] * exp_old);
    o[3] = fmaf(vs, (float)(signed char)(w >> 24), o[3] * exp_old);
}

__device__ __forceinline__ void q8_kv_step_512(
    const unsigned char* __restrict__ k_row,
    const unsigned char* __restrict__ v_row,
    unsigned int tid,
    unsigned int blk_idx,
    const float* q_reg,
    float* o_reg,
    float& m_max,
    float& l_sum
) {
    uint4 kq = ((const uint4*)k_row)[tid];
    float kd = f16_to_f32(((const unsigned short*)(k_row + 512u))[blk_idx]);
    float bdot = 0.0f;
    bdot = dot4_s8_add(q_reg[0],  q_reg[1],  q_reg[2],  q_reg[3],  kq.x, bdot);
    bdot = dot4_s8_add(q_reg[4],  q_reg[5],  q_reg[6],  q_reg[7],  kq.y, bdot);
    bdot = dot4_s8_add(q_reg[8],  q_reg[9],  q_reg[10], q_reg[11], kq.z, bdot);
    bdot = dot4_s8_add(q_reg[12], q_reg[13], q_reg[14], q_reg[15], kq.w, bdot);
    float dot = warp_sum(bdot * kd);
    float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

    float new_m = fmaxf(m_max, s);
    float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
    float exp_s   = expf(s - new_m);
    l_sum = l_sum * exp_old + exp_s;
    m_max = new_m;

    uint4 vq = ((const uint4*)v_row)[tid];
    float vd = f16_to_f32(((const unsigned short*)(v_row + 512u))[blk_idx]);
    float vs = exp_s * vd;
    axpy4_s8(&o_reg[0],  vq.x, vs, exp_old);
    axpy4_s8(&o_reg[4],  vq.y, vs, exp_old);
    axpy4_s8(&o_reg[8],  vq.z, vs, exp_old);
    axpy4_s8(&o_reg[12], vq.w, vs, exp_old);
}

__device__ __forceinline__ void q8_kv_step_256(
    const unsigned char* __restrict__ k_row,
    const unsigned char* __restrict__ v_row,
    unsigned int tid,
    unsigned int blk_idx,
    const float* q_reg,
    float* o_reg,
    float& m_max,
    float& l_sum
) {
    uint2 kq = ((const uint2*)k_row)[tid];
    float kd = f16_to_f32(((const unsigned short*)(k_row + 256u))[blk_idx]);
    float bdot = 0.0f;
    bdot = dot4_s8_add(q_reg[0], q_reg[1], q_reg[2], q_reg[3], kq.x, bdot);
    bdot = dot4_s8_add(q_reg[4], q_reg[5], q_reg[6], q_reg[7], kq.y, bdot);
    float dot = warp_sum(bdot * kd);
    float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

    float new_m = fmaxf(m_max, s);
    float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
    float exp_s   = expf(s - new_m);
    l_sum = l_sum * exp_old + exp_s;
    m_max = new_m;

    uint2 vq = ((const uint2*)v_row)[tid];
    float vd = f16_to_f32(((const unsigned short*)(v_row + 256u))[blk_idx]);
    float vs = exp_s * vd;
    axpy4_s8(&o_reg[0], vq.x, vs, exp_old);
    axpy4_s8(&o_reg[4], vq.y, vs, exp_old);
}

__device__ __forceinline__ void q8_kv_step_generic(
    const unsigned char* __restrict__ k_row,
    const unsigned char* __restrict__ v_row,
    unsigned int tid,
    unsigned int n_blks,
    unsigned int head_dim,
    const float* q_reg,
    float* o_reg,
    float& m_max,
    float& l_sum
) {
    const signed char* k_q = (const signed char*)k_row;
    const unsigned char* k_s = k_row + head_dim;
    float dot = 0.0f;
    for (unsigned int i = 0u; i < n_blks; ++i) {
        unsigned short d_bits = (unsigned short)k_s[i * 2u] | ((unsigned short)k_s[i * 2u + 1u] << 8);
        float d = f16_to_f32(d_bits);
        dot = fmaf(q_reg[i], (float)k_q[i * 32u + tid] * d, dot);
    }
    dot = warp_sum(dot);
    float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

    float new_m = fmaxf(m_max, s);
    float exp_old = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
    float exp_s   = expf(s - new_m);
    l_sum = l_sum * exp_old + exp_s;
    m_max = new_m;

    const signed char* v_q = (const signed char*)v_row;
    const unsigned char* v_s = v_row + head_dim;
    for (unsigned int i = 0u; i < n_blks; ++i) {
        unsigned short d_bits = (unsigned short)v_s[i * 2u] | ((unsigned short)v_s[i * 2u + 1u] << 8);
        float vs = exp_s * f16_to_f32(d_bits);
        o_reg[i] = fmaf(vs, (float)v_q[i * 32u + tid], o_reg[i] * exp_old);
    }
}

__global__ void rmsnorm_rope_kv_q8_0(
    const float* X,
    const float* __restrict__ W,
    const float* __restrict__ inv_freq,
    void* Out,
    unsigned int seq_len,
    unsigned int past_len,
    const unsigned int* __restrict__ d_pos,
    unsigned int num_heads,
    unsigned int head_dim,
    float eps,
    unsigned int with_scale,
    unsigned int write_at_pos,
    unsigned int out_is_f16,
    unsigned int kv_ring_cap
) {
    (void)out_is_f16;
    unsigned int blk = blockIdx.x;
    if (blk >= seq_len * num_heads) return;
    unsigned int t = blk / num_heads;
    unsigned int h = blk % num_heads;
    unsigned int tid = threadIdx.x;
    unsigned int base_pos = (d_pos != nullptr) ? *d_pos : past_len;
    unsigned int pos = base_pos + t;

    const float* xrow = X + ((size_t)t * num_heads + h) * head_dim;
    unsigned int dst_t = write_at_pos ? ((kv_ring_cap > 0u) ? (pos % kv_ring_cap) : pos) : t;

    float inv = 1.0f;
    if (with_scale != 2u) {
        float ss = 0.0f;
        for (unsigned int i = tid; i < head_dim; i += 32u) {
            float v = xrow[i];
            ss = fmaf(v, v, ss);
        }
        ss = warp_sum(ss);
        ss = __shfl_sync(0xFFFFFFFFu, ss, 0);
        inv = rsqrtf(ss / (float)head_dim + eps);
    }

    unsigned int do_scale = (with_scale == 1u);
    __shared__ float sm_q8[512];
    if (inv_freq != nullptr) {
        unsigned int half = head_dim >> 1;
        for (unsigned int i = tid; i < half; i += 32u) {
            float v1 = xrow[i] * inv;
            float v2 = xrow[half + i] * inv;
            if (do_scale) {
                v1 *= W[i];
                v2 *= W[half + i];
            }
            float angle = (float)pos * inv_freq[i];
            float s, c;
            sincosf(angle, &s, &c);
            sm_q8[i]        = fmaf(v1, c, -v2 * s);
            sm_q8[half + i] = fmaf(v2, c,  v1 * s);
        }
    } else {
        for (unsigned int i = tid; i < head_dim; i += 32u) {
            float v = xrow[i] * inv;
            if (do_scale) v *= W[i];
            sm_q8[i] = v;
        }
    }
    __syncwarp();

    unsigned int n_blks = head_dim >> 5;
    size_t row_bytes = (size_t)n_blks * 34u;
    unsigned char* orow_q8 = (unsigned char*)Out + ((size_t)dst_t * num_heads + h) * row_bytes;
    signed char* q_dst = (signed char*)orow_q8;
    unsigned char* s_dst = orow_q8 + head_dim;
    for (unsigned int b = 0u; b < n_blks; ++b) {
        float val = sm_q8[b * 32u + tid];
        float amax = warp_max(fabsf(val));
        amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        if (tid == 0u) {
            unsigned short d_bits = f32_to_f16(d);
            s_dst[b * 2u]      = (unsigned char)(d_bits & 0xFFu);
            s_dst[b * 2u + 1u] = (unsigned char)(d_bits >> 8);
        }
        int q = (int)rintf(val * inv_d);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        q_dst[b * 32u + tid] = (signed char)q;
    }
}

__global__ void gqa_attn_q8_0(
    const float* __restrict__ Q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const int* __restrict__ vis_bids,
    float* __restrict__ O,
    unsigned int seq_len,
    unsigned int past_len,
    unsigned int total_kv,
    const unsigned int* __restrict__ d_pos,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int sliding_window,
    unsigned int has_vis_bidir,
    unsigned int kv_is_f16,
    unsigned int kv_ring_cap
) {
    (void)kv_is_f16;
    unsigned int qi = blockIdx.x;
    unsigned int h  = blockIdx.y;
    if (qi >= seq_len || h >= num_heads) return;

    if (d_pos != nullptr) {
        past_len = *d_pos;
        total_kv = past_len + seq_len;
    }

    unsigned int tid = threadIdx.x;
    unsigned int w   = threadIdx.y; // 0..3
    unsigned int kv_groups = num_heads / num_kv_heads;
    unsigned int kvh = h / kv_groups;
    unsigned int q_pos = past_len + qi;

    const float* q_vec = Q + ((size_t)qi * num_heads + h) * head_dim;
    float q_reg[16];
    float o_reg[16];
    unsigned int n_blks = head_dim >> 5;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    const unsigned char* K_q8 = (const unsigned char*)K_cache;
    const unsigned char* V_q8 = (const unsigned char*)V_cache;
    size_t row_bytes = (size_t)n_blks * 34u;
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][512];

    if (head_dim == 512u) {
        unsigned int d0 = tid * 16u;
        const float4* q_v4 = (const float4*)(q_vec + d0);
        #pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
            float4 qv = q_v4[j];
            q_reg[j * 4u + 0u] = qv.x;
            q_reg[j * 4u + 1u] = qv.y;
            q_reg[j * 4u + 2u] = qv.z;
            q_reg[j * 4u + 3u] = qv.w;
        }
        #pragma unroll
        for (unsigned int j = 0u; j < 16u; ++j) o_reg[j] = 0.0f;
        unsigned int blk_idx = tid >> 1;

        if (has_vis_bidir) {
            int qb = vis_bids[qi];
            for (unsigned int ki = w; ki < total_kv; ki += 4u) {
                bool causal = (ki <= q_pos);
                bool same_block = (qb >= 0 && ki >= past_len && qb == vis_bids[ki - past_len]);
                unsigned int dist = (q_pos >= ki) ? (q_pos - ki) : (ki - q_pos);
                bool in_win = (sliding_window == 0u) || (dist < sliding_window);
                if (!((causal || same_block) && in_win)) continue;
                unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
                size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * 544u;
                q8_kv_step_512(K_q8 + kv_off, V_q8 + kv_off, tid, blk_idx, q_reg, o_reg, m_max, l_sum);
            }
        } else {
            unsigned int ki_end = (q_pos + 1u < total_kv) ? (q_pos + 1u) : total_kv;
            unsigned int ki_start = (sliding_window > 0u && q_pos + 1u > sliding_window)
                                  ? (q_pos + 1u - sliding_window) : 0u;
            for (unsigned int ki = ki_start + w; ki < ki_end; ki += 4u) {
                unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
                size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * 544u;
                q8_kv_step_512(K_q8 + kv_off, V_q8 + kv_off, tid, blk_idx, q_reg, o_reg, m_max, l_sum);
            }
        }
        #pragma unroll
        for (unsigned int j = 0u; j < 16u; ++j) {
            sm_o[w][d0 + j] = o_reg[j];
        }
    } else if (head_dim == 256u) {
        unsigned int d0 = tid * 8u;
        const float4* q_v4 = (const float4*)(q_vec + d0);
        float4 qv0 = q_v4[0];
        float4 qv1 = q_v4[1];
        q_reg[0] = qv0.x; q_reg[1] = qv0.y; q_reg[2] = qv0.z; q_reg[3] = qv0.w;
        q_reg[4] = qv1.x; q_reg[5] = qv1.y; q_reg[6] = qv1.z; q_reg[7] = qv1.w;
        #pragma unroll
        for (unsigned int j = 0u; j < 8u; ++j) o_reg[j] = 0.0f;
        unsigned int blk_idx = tid >> 2;

        if (has_vis_bidir) {
            int qb = vis_bids[qi];
            for (unsigned int ki = w; ki < total_kv; ki += 4u) {
                bool causal = (ki <= q_pos);
                bool same_block = (qb >= 0 && ki >= past_len && qb == vis_bids[ki - past_len]);
                unsigned int dist = (q_pos >= ki) ? (q_pos - ki) : (ki - q_pos);
                bool in_win = (sliding_window == 0u) || (dist < sliding_window);
                if (!((causal || same_block) && in_win)) continue;
                unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
                size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * 272u;
                q8_kv_step_256(K_q8 + kv_off, V_q8 + kv_off, tid, blk_idx, q_reg, o_reg, m_max, l_sum);
            }
        } else {
            unsigned int ki_end = (q_pos + 1u < total_kv) ? (q_pos + 1u) : total_kv;
            unsigned int ki_start = (sliding_window > 0u && q_pos + 1u > sliding_window)
                                  ? (q_pos + 1u - sliding_window) : 0u;
            for (unsigned int ki = ki_start + w; ki < ki_end; ki += 4u) {
                unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
                size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * 272u;
                q8_kv_step_256(K_q8 + kv_off, V_q8 + kv_off, tid, blk_idx, q_reg, o_reg, m_max, l_sum);
            }
        }
        #pragma unroll
        for (unsigned int j = 0u; j < 8u; ++j) {
            sm_o[w][d0 + j] = o_reg[j];
        }
    } else {
        for (unsigned int i = 0u; i < n_blks; ++i) {
            q_reg[i] = q_vec[tid + i * 32u];
            o_reg[i] = 0.0f;
        }
        if (has_vis_bidir) {
            int qb = vis_bids[qi];
            for (unsigned int ki = w; ki < total_kv; ki += 4u) {
                bool causal = (ki <= q_pos);
                bool same_block = (qb >= 0 && ki >= past_len && qb == vis_bids[ki - past_len]);
                unsigned int dist = (q_pos >= ki) ? (q_pos - ki) : (ki - q_pos);
                bool in_win = (sliding_window == 0u) || (dist < sliding_window);
                if (!((causal || same_block) && in_win)) continue;
                unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
                size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * row_bytes;
                q8_kv_step_generic(K_q8 + kv_off, V_q8 + kv_off, tid, n_blks, head_dim, q_reg, o_reg, m_max, l_sum);
            }
        } else {
            unsigned int ki_end = (q_pos + 1u < total_kv) ? (q_pos + 1u) : total_kv;
            unsigned int ki_start = (sliding_window > 0u && q_pos + 1u > sliding_window)
                                  ? (q_pos + 1u - sliding_window) : 0u;
            for (unsigned int ki = ki_start + w; ki < ki_end; ki += 4u) {
                unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
                size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * row_bytes;
                q8_kv_step_generic(K_q8 + kv_off, V_q8 + kv_off, tid, n_blks, head_dim, q_reg, o_reg, m_max, l_sum);
            }
        }
        for (unsigned int i = 0u; i < n_blks; ++i) {
            sm_o[w][tid + i * 32u] = o_reg[i];
        }
    }

    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    __syncthreads();

    if (w == 0u) {
        float g_m = -1e30f;
        for (unsigned int j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = fmaxf(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        float* o_vec = O + ((size_t)qi * num_heads + h) * head_dim;
        for (unsigned int i = 0u; i < n_blks; ++i) {
            unsigned int d = tid + i * 32u;
            float acc = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                      + a2 * sm_o[2][d] + a3 * sm_o[3][d];
            o_vec[d] = acc * inv_l;
        }
    }
}

__global__ void gqa_attn_split_q8_0(
    const float* __restrict__ Q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    float* __restrict__ split_out,
    unsigned int past_len,
    unsigned int total_kv,
    const unsigned int* __restrict__ d_pos,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int sliding_window,
    unsigned int kv_is_f16,
    unsigned int kv_ring_cap,
    unsigned int num_splits
) {
    (void)kv_is_f16;
    unsigned int sp = blockIdx.x;
    unsigned int h  = blockIdx.y;
    if (sp >= num_splits || h >= num_heads) return;

    if (d_pos != nullptr) {
        past_len = *d_pos;
        total_kv = past_len + 1u;
    }

    unsigned int tid = threadIdx.x;
    unsigned int w   = threadIdx.y;
    unsigned int q_pos = past_len;
    unsigned int ki_end = (q_pos + 1u < total_kv) ? (q_pos + 1u) : total_kv;
    unsigned int ki_start = (sliding_window > 0u && q_pos + 1u > sliding_window)
                          ? (q_pos + 1u - sliding_window) : 0u;
    unsigned int kv_len = (ki_end > ki_start) ? (ki_end - ki_start) : 0u;
    unsigned int chunk = (kv_len + num_splits - 1u) / num_splits;
    unsigned int s_start = ki_start + sp * chunk;
    unsigned int s_end = s_start + chunk;
    if (s_end > ki_end) s_end = ki_end;

    size_t out_stride = (size_t)(2u + head_dim);
    float* sp_dst = split_out + ((size_t)h * num_splits + sp) * out_stride;

    if (s_start >= s_end) {
        if (w == 0u && tid == 0u) {
            sp_dst[0] = -1e30f;
            sp_dst[1] = 0.0f;
        }
        return;
    }

    unsigned int kv_groups = num_heads / num_kv_heads;
    unsigned int kvh = h / kv_groups;
    const float* q_vec = Q + (size_t)h * head_dim;

    float q_reg[16];
    float o_reg[16];
    unsigned int n_blks = head_dim >> 5;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    const unsigned char* K_q8 = (const unsigned char*)K_cache;
    const unsigned char* V_q8 = (const unsigned char*)V_cache;
    size_t row_bytes = (size_t)n_blks * 34u;

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][512];

    if (head_dim == 512u) {
        unsigned int d0 = tid * 16u;
        const float4* q_v4 = (const float4*)(q_vec + d0);
        #pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
            float4 qv = q_v4[j];
            q_reg[j * 4u + 0u] = qv.x;
            q_reg[j * 4u + 1u] = qv.y;
            q_reg[j * 4u + 2u] = qv.z;
            q_reg[j * 4u + 3u] = qv.w;
        }
        #pragma unroll
        for (unsigned int j = 0u; j < 16u; ++j) o_reg[j] = 0.0f;
        unsigned int blk_idx = tid >> 1;

        for (unsigned int ki = s_start + w; ki < s_end; ki += 4u) {
            unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
            size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * 544u;
            q8_kv_step_512(K_q8 + kv_off, V_q8 + kv_off, tid, blk_idx, q_reg, o_reg, m_max, l_sum);
        }
        #pragma unroll
        for (unsigned int j = 0u; j < 16u; ++j) {
            sm_o[w][d0 + j] = o_reg[j];
        }
    } else if (head_dim == 256u) {
        unsigned int d0 = tid * 8u;
        const float4* q_v4 = (const float4*)(q_vec + d0);
        float4 qv0 = q_v4[0];
        float4 qv1 = q_v4[1];
        q_reg[0] = qv0.x; q_reg[1] = qv0.y; q_reg[2] = qv0.z; q_reg[3] = qv0.w;
        q_reg[4] = qv1.x; q_reg[5] = qv1.y; q_reg[6] = qv1.z; q_reg[7] = qv1.w;
        #pragma unroll
        for (unsigned int j = 0u; j < 8u; ++j) o_reg[j] = 0.0f;
        unsigned int blk_idx = tid >> 2;

        for (unsigned int ki = s_start + w; ki < s_end; ki += 4u) {
            unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
            size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * 272u;
            q8_kv_step_256(K_q8 + kv_off, V_q8 + kv_off, tid, blk_idx, q_reg, o_reg, m_max, l_sum);
        }
        #pragma unroll
        for (unsigned int j = 0u; j < 8u; ++j) {
            sm_o[w][d0 + j] = o_reg[j];
        }
    } else {
        for (unsigned int i = 0u; i < n_blks; ++i) {
            q_reg[i] = q_vec[tid + i * 32u];
            o_reg[i] = 0.0f;
        }
        for (unsigned int ki = s_start + w; ki < s_end; ki += 4u) {
            unsigned int slot = (kv_ring_cap > 0u) ? (ki % kv_ring_cap) : ki;
            size_t kv_off = ((size_t)slot * num_kv_heads + kvh) * row_bytes;
            q8_kv_step_generic(K_q8 + kv_off, V_q8 + kv_off, tid, n_blks, head_dim, q_reg, o_reg, m_max, l_sum);
        }
        for (unsigned int i = 0u; i < n_blks; ++i) {
            sm_o[w][tid + i * 32u] = o_reg[i];
        }
    }

    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    __syncthreads();

    if (w == 0u) {
        float g_m = -1e30f;
        for (unsigned int j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = fmaxf(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        if (tid == 0u) {
            sp_dst[0] = g_m;
            sp_dst[1] = g_l;
        }
        for (unsigned int d = tid; d < head_dim; d += 32u) {
            sp_dst[2u + d] = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                           + a2 * sm_o[2][d] + a3 * sm_o[3][d];
        }
    }
}

// ============================================================================
// Fused MoE (Separate gate/up experts) & Qwen4 GPU-Resident Kernels
// ============================================================================

// Fused MoE separate gate+up+act using Q8_1 + dp4a for seq_len == 1.
// Grid: (ceil(moe_inter / 2), top_k, 1), Block: (32, 2, 1).
__global__ void moe_gate_up_sep_geglu_dp4a(
    const BlockQ8_1* __restrict__ Xq,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const unsigned int* __restrict__ exp_ids,
    float* __restrict__ Out_act,
    unsigned int top_k,
    unsigned int moe_inter,
    unsigned int hidden,
    unsigned int gate_qtype,
    unsigned int gate_row_bytes,
    unsigned long long gate_stride,
    unsigned int up_qtype,
    unsigned int up_row_bytes,
    unsigned long long up_stride,
    unsigned int mode
) {
    unsigned int r = blockIdx.x * 2u + threadIdx.y;
    unsigned int k_idx = blockIdx.y;
    if (r >= moe_inter || k_idx >= top_k) return;
    unsigned int tid = threadIdx.x;
    unsigned int exp_id = exp_ids[k_idx];
    const unsigned char* wg = W_gate + (size_t)exp_id * (size_t)gate_stride + (size_t)r * gate_row_bytes;
    const unsigned char* wu = W_up + (size_t)exp_id * (size_t)up_stride + (size_t)r * up_row_bytes;
    float g = dot_q8_1_dp4a_1(Xq, wg, hidden, gate_qtype, tid);
    float u = dot_q8_1_dp4a_1(Xq, wu, hidden, up_qtype, tid);
    if (tid == 0u) {
        Out_act[(size_t)k_idx * moe_inter + r] = apply_act(g, mode) * u;
    }
}

// Batched fused MoE separate gate+up+act for arbitrary seq_len and quant types.
// Grid: (ceil(moe_inter / 4), top_k, seq_len), Block: (32, 4, 1).
__global__ void moe_gate_up_sep_geglu_quant(
    const float* __restrict__ X,
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const unsigned int* __restrict__ exp_ids,
    float* __restrict__ Out_act,
    unsigned int seq_len,
    unsigned int top_k,
    unsigned int moe_inter,
    unsigned int hidden,
    unsigned int gate_qtype,
    unsigned int gate_row_bytes,
    unsigned long long gate_stride,
    unsigned int up_qtype,
    unsigned int up_row_bytes,
    unsigned long long up_stride,
    unsigned int mode
) {
    unsigned int r = blockIdx.x * 4u + threadIdx.y;
    unsigned int k_idx = blockIdx.y;
    unsigned int t = blockIdx.z;
    if (r >= moe_inter || k_idx >= top_k || t >= seq_len) return;
    unsigned int tid = threadIdx.x;
    unsigned int exp_id = exp_ids[(size_t)t * top_k + k_idx];
    const float* x_tok = X + (size_t)t * hidden;
    const unsigned char* wg = W_gate + (size_t)exp_id * (size_t)gate_stride + (size_t)r * gate_row_bytes;
    const unsigned char* wu = W_up + (size_t)exp_id * (size_t)up_stride + (size_t)r * up_row_bytes;
    float g = dot_quant_warp(x_tok, wg, hidden, gate_qtype, tid);
    float u = dot_quant_warp(x_tok, wu, hidden, up_qtype, tid);
    if (tid == 0u) {
        Out_act[((size_t)t * top_k + k_idx) * moe_inter + r] = apply_act(g, mode) * u;
    }
}

// dst[t, d] += src[t, d] * sigmoid(gates[t])
__global__ void mul_sigmoid_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const float* __restrict__ gates,
    unsigned int seq_len,
    unsigned int hidden
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = seq_len * hidden;
    if (idx >= total) return;
    unsigned int t = idx / hidden;
    float g = 1.0f / (1.0f + expf(-gates[t]));
    dst[idx] = fmaf(src[idx], g, dst[idx]);
}

// Expand [T, H] -> [T, hc_count, H] by repeating each token embedding across streams.
__global__ void hc_expand_f32(
    const float* __restrict__ inp,
    float* __restrict__ out,
    unsigned int seq_len,
    unsigned int hc_count,
    unsigned int h_dim
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = seq_len * hc_count * h_dim;
    if (idx >= total) return;
    unsigned int d = idx % h_dim;
    unsigned int t = idx / (hc_count * h_dim);
    out[idx] = inp[(size_t)t * h_dim + d];
}

// Grouped RMSNorm over [seq_len, hc_count, h_dim] with per-stream weights [hc_count, h_dim].
// Grid: (seq_len * hc_count, 1, 1), Block: (256, 1, 1).
__global__ void grouped_rmsnorm_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Out,
    unsigned int seq_len,
    unsigned int hc_count,
    unsigned int h_dim,
    float eps
) {
    unsigned int row = blockIdx.x;
    if (row >= seq_len * hc_count) return;
    unsigned int s = row % hc_count;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5;
    __shared__ float sm[8];

    const float* xrow = X + (size_t)row * h_dim;
    const float* wrow = W + (size_t)s * h_dim;
    float* orow = Out + (size_t)row * h_dim;

    float ss = 0.0f;
    for (unsigned int i = tid; i < h_dim; i += 256u) {
        float v = xrow[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0u) sm[wid] = ss;
    __syncthreads();
    if (wid == 0u) {
        float tot = (lane < 8u) ? sm[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0u) sm[0] = rsqrtf(tot / (float)h_dim + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (unsigned int i = tid; i < h_dim; i += 256u) {
        orow[i] = xrow[i] * inv * wrow[i];
    }
}

// x[i] = silu(x[i] * scale)
__global__ void silu_scale_inplace_f32(float* x, float scale, unsigned int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx] * scale;
        x[idx] = v / (1.0f + expf(-v));
    }
}

// out[t, d] = mean_s(sigmoid(mix_w[t, s, d]) * normed[t, s, d])
__global__ void hc_mix_mean_f32(
    const float* __restrict__ normed,
    const float* __restrict__ mix_w,
    float* __restrict__ out,
    unsigned int seq_len,
    unsigned int hc_count,
    unsigned int h_dim
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = seq_len * h_dim;
    if (idx >= total) return;
    unsigned int t = idx / h_dim;
    unsigned int d = idx % h_dim;
    float acc = 0.0f;
    for (unsigned int s = 0u; s < hc_count; ++s) {
        size_t off = ((size_t)t * hc_count + s) * h_dim + d;
        float w = 1.0f / (1.0f + expf(-mix_w[off]));
        acc = fmaf(w, normed[off], acc);
    }
    out[idx] = acc / (float)hc_count;
}

// h[t, s, d] += sub_out[t, d] * (2 * sigmoid(inj[t, s] / hc_count))
__global__ void hc_inject_residual_f32(
    float* __restrict__ h,
    const float* __restrict__ sub_out,
    const float* __restrict__ inj,
    unsigned int seq_len,
    unsigned int hc_count,
    unsigned int h_dim
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = seq_len * hc_count * h_dim;
    if (idx >= total) return;
    unsigned int d = idx % h_dim;
    unsigned int ts = idx / h_dim;
    unsigned int t = ts / hc_count;
    float w = 2.0f / (1.0f + expf(-inj[ts] / (float)hc_count));
    h[idx] = fmaf(sub_out[(size_t)t * h_dim + d], w, h[idx]);
}

// Split q_raw [seq_len, nh, 2 * hd] into q_out [seq_len, nh, hd] and gate_out [seq_len, nh, hd].
__global__ void split_q_gate_f32(
    const float* __restrict__ q_raw,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    unsigned int seq_len,
    unsigned int nh,
    unsigned int hd
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = seq_len * nh * hd;
    if (idx >= total) return;
    unsigned int d = idx % hd;
    unsigned int th = idx / hd;
    size_t src = (size_t)th * (2u * hd) + d;
    q_out[idx] = q_raw[src];
    gate_out[idx] = q_raw[src + hd];
}

// x[i] *= sigmoid(gate[i])
__global__ void mul_sigmoid_inplace_f32(float* x, const float* __restrict__ gate, unsigned int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] *= 1.0f / (1.0f + expf(-gate[idx]));
    }
}

// Partial NeoX RoPE in-place on [seq_len, num_heads, head_dim], rotating only [0..2*half_rot).
__global__ void partial_rope_inplace_f32(
    float* __restrict__ X,
    const float* __restrict__ inv_freq,
    unsigned int seq_len,
    unsigned int past_len,
    unsigned int num_heads,
    unsigned int head_dim,
    unsigned int half_rot
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = seq_len * num_heads * half_rot;
    if (idx >= total) return;
    unsigned int i = idx % half_rot;
    unsigned int th = idx / half_rot;
    unsigned int t = th / num_heads;
    unsigned int pos = past_len + t;
    size_t base = (size_t)th * head_dim;
    float angle = (float)pos * inv_freq[i];
    float s, c;
    sincosf(angle, &s, &c);
    float x0 = X[base + i];
    float x1 = X[base + half_rot + i];
    X[base + i] = fmaf(x0, c, -x1 * s);
    X[base + half_rot + i] = fmaf(x0, s, x1 * c);
}

// Causal depthwise Conv1d + SiLU + state update for Gated DeltaNet (1 thread per channel).
__global__ void deltanet_conv1d_silu_f32(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ mixed_qkv,
    unsigned int seq_len,
    unsigned int conv_dim,
    unsigned int k_sz,
    unsigned int has_state
) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float* st = conv_state + (size_t)c * k_sz;
    const float* w = conv_w + (size_t)c * k_sz;
    float win[8];
    for (unsigned int i = 0u; i < k_sz; ++i) {
        win[i] = has_state ? st[i] : 0.0f;
    }
    for (unsigned int t = 0u; t < seq_len; ++t) {
        for (unsigned int i = 0u; i + 1u < k_sz; ++i) {
            win[i] = win[i + 1u];
        }
        win[k_sz - 1u] = qkv_in[(size_t)t * conv_dim + c];
        float acc = 0.0f;
        for (unsigned int k = 0u; k < k_sz; ++k) {
            acc = fmaf(win[k], w[k], acc);
        }
        mixed_qkv[(size_t)t * conv_dim + c] = acc / (1.0f + expf(-acc));
    }
    for (unsigned int i = 0u; i < k_sz; ++i) {
        st[i] = win[i];
    }
}

// Fused Gated DeltaNet recurrence + RMSNormGated (1 block per v-head, head_v_dim threads).
// Requires head_k_dim <= 256 and head_v_dim <= 256 (multiple of 32).
__global__ void deltanet_recurrence_norm_f32(
    const float* __restrict__ mixed_qkv,
    const float* __restrict__ z,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    const float* __restrict__ norm_w,
    float* __restrict__ rec_state,
    float* __restrict__ core_out,
    unsigned int seq_len,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int head_k_dim,
    unsigned int head_v_dim,
    float eps,
    unsigned int v_heads_tiled,
    unsigned int gate_is_sigmoid
) {
    unsigned int vh = blockIdx.x;
    if (vh >= num_v_heads) return;
    unsigned int vi = threadIdx.x;
    unsigned int lane = vi & 31u;
    unsigned int wid = vi >> 5;
    unsigned int nwarps = blockDim.x >> 5;

    __shared__ float sm_q[256];
    __shared__ float sm_k[256];
    __shared__ float sm_warp[8];
    __shared__ float sm_bcast;

    unsigned int key_dim = num_k_heads * head_k_dim;
    unsigned int value_dim = num_v_heads * head_v_dim;
    unsigned int conv_dim = 2u * key_dim + value_dim;
    unsigned int v_per_k = num_v_heads / num_k_heads;
    unsigned int kh = v_heads_tiled ? (vh % num_k_heads) : (vh / v_per_k);
    float q_scale = rsqrtf((float)head_k_dim);
    float neg_a_exp = -expf(a_log[vh]);
    float dt_b = dt_bias[vh];
    float nw = norm_w[vi];
    float* state = rec_state + (size_t)vh * head_k_dim * head_v_dim;

    for (unsigned int t = 0u; t < seq_len; ++t) {
        const float* row = mixed_qkv + (size_t)t * conv_dim;
        float qv = (vi < head_k_dim) ? row[(size_t)kh * head_k_dim + vi] : 0.0f;
        float kv = (vi < head_k_dim) ? row[key_dim + (size_t)kh * head_k_dim + vi] : 0.0f;
        if (vi < head_k_dim) {
            sm_q[vi] = qv;
            sm_k[vi] = kv;
        }

        // L2 norm Q
        float sq = warp_sum(qv * qv);
        if (lane == 0u) sm_warp[wid] = sq;
        __syncthreads();
        if (wid == 0u) {
            float tot = (lane < nwarps) ? sm_warp[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0u) sm_bcast = rsqrtf(tot + 1e-6f) * q_scale;
        }
        __syncthreads();
        float inv_q = sm_bcast;
        __syncthreads();

        // L2 norm K
        float sk = warp_sum(kv * kv);
        if (lane == 0u) sm_warp[wid] = sk;
        __syncthreads();
        if (wid == 0u) {
            float tot = (lane < nwarps) ? sm_warp[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0u) sm_bcast = rsqrtf(tot + 1e-6f);
        }
        __syncthreads();
        float inv_k = sm_bcast;

        if (vi < head_k_dim) {
            sm_q[vi] *= inv_q;
            sm_k[vi] *= inv_k;
        }
        __syncthreads();

        float beta_t = 1.0f / (1.0f + expf(-b_raw[(size_t)t * num_v_heads + vh]));
        float a_in = a_raw[(size_t)t * num_v_heads + vh] + dt_b;
        float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
        float decay_t = expf(neg_a_exp * sp);

        // Pass 1: decay state & read kv_mem
        float kv_mem = 0.0f;
        for (unsigned int ki = 0u; ki < head_k_dim; ++ki) {
            float sv = state[(size_t)ki * head_v_dim + vi] * decay_t;
            state[(size_t)ki * head_v_dim + vi] = sv;
            kv_mem = fmaf(sv, sm_k[ki], kv_mem);
        }

        // Pass 2: delta update & query readout
        float v_t = row[2u * key_dim + (size_t)vh * head_v_dim + vi];
        float delta = (v_t - kv_mem) * beta_t;
        float out_vi = 0.0f;
        for (unsigned int ki = 0u; ki < head_k_dim; ++ki) {
            float sv = fmaf(sm_k[ki], delta, state[(size_t)ki * head_v_dim + vi]);
            state[(size_t)ki * head_v_dim + vi] = sv;
            out_vi = fmaf(sv, sm_q[ki], out_vi);
        }

        // RMSNormGated over head_v_dim
        float ss = warp_sum(out_vi * out_vi);
        if (lane == 0u) sm_warp[wid] = ss;
        __syncthreads();
        if (wid == 0u) {
            float tot = (lane < nwarps) ? sm_warp[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0u) sm_bcast = rsqrtf(tot / (float)head_v_dim + eps);
        }
        __syncthreads();
        float inv_rms = sm_bcast;

        size_t out_idx = ((size_t)t * num_v_heads + vh) * head_v_dim + vi;
        float zv = z[out_idx];
        float sig_z = 1.0f / (1.0f + expf(-zv));
        float g = gate_is_sigmoid ? sig_z : (zv * sig_z);
        core_out[out_idx] = out_vi * inv_rms * nw * g;
        __syncthreads();
    }
}

}
