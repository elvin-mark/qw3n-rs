#include <metal_stdlib>
using namespace metal;

inline float f16_bits_to_f32(ushort h) {
    return float(as_type<half>(h));
}

inline float bf16_bits_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16);
}

inline ushort read_u16(device const uchar* p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

inline uint read_u32(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

inline void get_scale_min_k4(int j, device const uchar* q, thread uchar& sc, thread uchar& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

inline float apply_act(float g, uint mode) {
    if (mode == 0u) {
        const float c = 0.7978845608028654f;
        float t = clamp(c * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
        return 0.5f * g * (1.0f + tanh(t));
    }
    if (g < -80.0f) return 0.0f;
    return g / (1.0f + exp(-g));
}

constant char KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

constant uint IQ3S_GRID[512] = {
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

inline float dot_quant_simd(
    device const float* xrow,
    device const uchar* wrow,
    uint K,
    uint qtype,
    uint tid
) {
    float sum = 0.0f;
    if (qtype == 0u) {
        device const float* wf = (device const float*)wrow;
        for (uint j = tid; j < K; j += 32u) {
            sum = fma(xrow[j], wf[j], sum);
        }
    } else if (qtype == 1u) {
        for (uint j = tid; j < K; j += 32u) {
            sum = fma(xrow[j], f16_bits_to_f32(read_u16(wrow + j * 2u)), sum);
        }
    } else if (qtype == 30u) {
        for (uint j = tid; j < K; j += 32u) {
            sum = fma(xrow[j], bf16_bits_to_f32(read_u16(wrow + j * 2u)), sum);
        }
    } else if (qtype == 2u) {
        uint nb = K >> 5;
        uint grp = tid >> 2;
        uint lane4 = (tid & 3u) * 4u;
        for (uint b = grp; b < nb; b += 8u) {
            device const uchar* blk = wrow + size_t(b) * 18u;
            float d = f16_bits_to_f32(read_u16(blk));
            device const float* xb = xrow + size_t(b) * 32u;
            float bs = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uchar q = blk[2u + lane4 + j];
                bs = fma(xb[lane4 + j],       float(int(q & 0xFu) - 8), bs);
                bs = fma(xb[16u + lane4 + j], float(int(q >> 4)   - 8), bs);
            }
            sum = fma(bs, d, sum);
        }
    } else if (qtype == 8u) {
        uint nb = K >> 5;
        uint grp = tid >> 3;
        uint lane4 = (tid & 7u) * 4u;
        for (uint b = grp; b < nb; b += 4u) {
            device const uchar* blk = wrow + size_t(b) * 34u;
            float d = f16_bits_to_f32(read_u16(blk));
            device const float* xb = xrow + size_t(b) * 32u;
            device const char* qs = (device const char*)(blk + 2u + lane4);
            float bs = fma(xb[lane4 + 0u], float(qs[0]),
                       fma(xb[lane4 + 1u], float(qs[1]),
                       fma(xb[lane4 + 2u], float(qs[2]),
                           xb[lane4 + 3u] * float(qs[3]))));
            sum = fma(bs, d, sum);
        }
    } else if (qtype == 3u) {
        uint nb = K >> 5;
        for (uint b = tid; b < nb; b += 32u) {
            device const uchar* blk = wrow + size_t(b) * 20u;
            float d = f16_bits_to_f32(read_u16(blk));
            float m = f16_bits_to_f32(read_u16(blk + 2u));
            device const float* xb = xrow + size_t(b) * 32u;
            float bs = 0.0f, xs = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[4u + j];
                bs = fma(xb[j],       float(q & 0xFu), bs);
                bs = fma(xb[16u + j], float(q >> 4),   bs);
                xs += xb[j] + xb[16u + j];
            }
            sum = fma(bs, d, fma(xs, m, sum));
        }
    } else if (qtype == 6u) {
        uint nb = K >> 5;
        for (uint b = tid; b < nb; b += 32u) {
            device const uchar* blk = wrow + size_t(b) * 22u;
            float d = f16_bits_to_f32(read_u16(blk));
            uint qh = read_u32(blk + 2u);
            device const float* xb = xrow + size_t(b) * 32u;
            float bs = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[6u + j];
                int lo = int(q & 0xFu) | int(((qh >> j) & 1u) << 4);
                int hi = int(q >> 4)   | int(((qh >> (j + 16u)) & 1u) << 4);
                bs = fma(xb[j],       float(lo - 16), bs);
                bs = fma(xb[16u + j], float(hi - 16), bs);
            }
            sum = fma(bs, d, sum);
        }
    } else if (qtype == 7u) {
        uint nb = K >> 5;
        for (uint b = tid; b < nb; b += 32u) {
            device const uchar* blk = wrow + size_t(b) * 24u;
            float d = f16_bits_to_f32(read_u16(blk));
            float m = f16_bits_to_f32(read_u16(blk + 2u));
            uint qh = read_u32(blk + 4u);
            device const float* xb = xrow + size_t(b) * 32u;
            float bs = 0.0f, xs = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[8u + j];
                int lo = int(q & 0xFu) | int(((qh >> j) & 1u) << 4);
                int hi = int(q >> 4)   | int(((qh >> (j + 16u)) & 1u) << 4);
                bs = fma(xb[j],       float(lo), bs);
                bs = fma(xb[16u + j], float(hi), bs);
                xs += xb[j] + xb[16u + j];
            }
            sum = fma(bs, d, fma(xs, m, sum));
        }
    } else if (qtype == 12u) {
        // Parallelize all 32 simdgroup lanes across the 32-element inner sub-block (`l = tid`).
        uint nb = K >> 8;
        uint l = tid;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 144u;
            float d = f16_bits_to_f32(read_u16(blk));
            float dmin = f16_bits_to_f32(read_u16(blk + 2u));
            device const uchar* sc = blk + 4u;
            device const uchar* qs = blk + 16u;
            device const float* xb = xrow + size_t(b) * 256u;
            int is = 0;
            for (uint g = 0u; g < 4u; ++g) {
                uchar s1, m1, s2, m2;
                get_scale_min_k4(is,     sc, s1, m1);
                get_scale_min_k4(is + 1, sc, s2, m2);
                float d1 = d * float(s1), min1 = dmin * float(m1);
                float d2 = d * float(s2), min2 = dmin * float(m2);
                uchar q = qs[g * 32u + l];
                float xl1 = xb[g * 64u + l];
                float xl2 = xb[g * 64u + 32u + l];
                sum = fma(xl1, d1 * float(q & 0xFu) - min1, sum);
                sum = fma(xl2, d2 * float(q >> 4)   - min2, sum);
                is += 2;
            }
        }
    } else if (qtype == 13u) {
        uint nb = K >> 8;
        uint l = tid;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 176u;
            float d = f16_bits_to_f32(read_u16(blk));
            float dmin = f16_bits_to_f32(read_u16(blk + 2u));
            device const uchar* sc = blk + 4u;
            device const uchar* qh = blk + 16u;
            device const uchar* qs = blk + 48u;
            device const float* xb = xrow + size_t(b) * 256u;
            uchar h = qh[l];
            int is = 0;
            uchar u1 = 1u, u2 = 2u;
            for (uint g = 0u; g < 4u; ++g) {
                uchar s1, m1, s2, m2;
                get_scale_min_k4(is,     sc, s1, m1);
                get_scale_min_k4(is + 1, sc, s2, m2);
                float d1 = d * float(s1), min1 = dmin * float(m1);
                float d2 = d * float(s2), min2 = dmin * float(m2);
                uchar q = qs[g * 32u + l];
                int v1 = int(q & 0xFu) + ((h & u1) ? 16 : 0);
                int v2 = int(q >> 4)   + ((h & u2) ? 16 : 0);
                float xl1 = xb[g * 64u + l];
                float xl2 = xb[g * 64u + 32u + l];
                sum = fma(xl1, d1 * float(v1) - min1, sum);
                sum = fma(xl2, d2 * float(v2) - min2, sum);
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    } else if (qtype == 14u) {
        uint nb = K >> 8;
        uint l = tid;
        uint is = l >> 4;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 210u;
            device const uchar* ql = blk;
            device const uchar* qh = blk + 128u;
            device const char* sc = (device const char*)(blk + 192u);
            float d = f16_bits_to_f32(read_u16(blk + 208u));
            device const float* xb = xrow + size_t(b) * 256u;
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                uint ql_off = half_i * 64u;
                uint qh_off = half_i * 32u;
                uint sc_off = half_i * 8u;
                uint y_off  = half_i * 128u;
                uchar qh_v = qh[qh_off + l];
                int q1 = int((ql[ql_off + l]       & 0xFu) | (((qh_v >> 0) & 3u) << 4)) - 32;
                int q2 = int((ql[ql_off + 32u + l] & 0xFu) | (((qh_v >> 2) & 3u) << 4)) - 32;
                int q3 = int((ql[ql_off + l]       >> 4)   | (((qh_v >> 4) & 3u) << 4)) - 32;
                int q4 = int((ql[ql_off + 32u + l] >> 4)   | (((qh_v >> 6) & 3u) << 4)) - 32;
                sum += d * (float(sc[sc_off + is + 0u]) * float(q1) * xb[y_off + l]
                          + float(sc[sc_off + is + 2u]) * float(q2) * xb[y_off + 32u + l]
                          + float(sc[sc_off + is + 4u]) * float(q3) * xb[y_off + 64u + l]
                          + float(sc[sc_off + is + 6u]) * float(q4) * xb[y_off + 96u + l]);
            }
        }
    } else if (qtype == 10u) {
        // Q2_K: 256 weights / 84 bytes (scales[16], qs[64], f16 d[2], f16 dmin[2])
        uint nb = K >> 8;
        uint sub = tid >> 4;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 84u;
            device const uchar* scales = blk;
            device const uchar* qs = blk + 16u;
            float d = f16_bits_to_f32(read_u16(blk + 80u));
            float dmin = f16_bits_to_f32(read_u16(blk + 82u));
            device const float* xb = xrow + size_t(b) * 256u;
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                uchar qb = qs[half_i * 32u + tid];
                for (uint g = 0u; g < 4u; ++g) {
                    uchar sc = scales[half_i * 8u + g * 2u + sub];
                    float dl = d * float(sc & 0xFu);
                    float ml = dmin * float(sc >> 4);
                    int qv = int((qb >> (g * 2u)) & 3u);
                    sum = fma(xb[half_i * 128u + g * 32u + tid], dl * float(qv) - ml, sum);
                }
            }
        }
    } else if (qtype == 11u) {
        // Q3_K: 256 weights / 110 bytes (hmask[32], qs[64], scales[12], f16 d[2])
        uint nb = K >> 8;
        const uint kmask1 = 0x03030303u;
        const uint kmask2 = 0x0F0F0F0Fu;
        uint sub = tid >> 4;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 110u;
            device const uchar* hmask = blk;
            device const uchar* qs = blk + 32u;
            device const uchar* sc_raw = blk + 96u;
            float d = f16_bits_to_f32(read_u16(blk + 108u));
            uint a0 = read_u32(sc_raw);
            uint a1 = read_u32(sc_raw + 4u);
            uint tmp = read_u32(sc_raw + 8u);
            uint sw[4];
            sw[0] = (a0 & kmask2) | ((tmp & kmask1) << 4);
            sw[1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
            sw[2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            sw[3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            device const float* xb = xrow + size_t(b) * 256u;
            uchar hm = hmask[tid];
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                uchar qb = qs[half_i * 32u + tid];
                for (uint g = 0u; g < 4u; ++g) {
                    uchar m = uchar(1u << (half_i * 4u + g));
                    int qv = int((qb >> (g * 2u)) & 3u) - ((hm & m) ? 0 : 4);
                    uint sc_idx = half_i * 8u + g * 2u + sub;
                    int sc = int((sw[sc_idx >> 2] >> ((sc_idx & 3u) * 8u)) & 0xFFu) - 32;
                    sum = fma(xb[half_i * 128u + g * 32u + tid], d * float(sc * qv), sum);
                }
            }
        }
    } else if (qtype == 20u) {
        // IQ4_NL: 32 weights / 18 bytes (f16 d[2], qs[16])
        uint nb = K >> 5;
        uint grp = tid >> 2;
        uint lane4 = (tid & 3u) * 4u;
        for (uint b = grp; b < nb; b += 8u) {
            device const uchar* blk = wrow + size_t(b) * 18u;
            float d = f16_bits_to_f32(read_u16(blk));
            device const float* xb = xrow + size_t(b) * 32u;
            float bsum = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {
                uchar q = blk[2u + lane4 + i];
                bsum = fma(xb[lane4 + i], float(KVALUES_IQ4NL[q & 0xFu]), bsum);
                bsum = fma(xb[16u + lane4 + i], float(KVALUES_IQ4NL[q >> 4]), bsum);
            }
            sum = fma(bsum, d, sum);
        }
    } else if (qtype == 23u) {
        // IQ4_XS: 256 weights / 136 bytes (f16 d[2], u16 scales_h, u8 scales_l[4], qs[128])
        uint nb = K >> 8;
        uint ib = tid >> 2;
        uint lane4 = (tid & 3u) * 4u;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 136u;
            float d = f16_bits_to_f32(read_u16(blk));
            ushort sh = read_u16(blk + 2u);
            uchar sl = blk[4u + (ib >> 1)];
            int ls = int((sl >> (4u * (ib & 1u))) & 0xFu) | (int((sh >> (2u * ib)) & 3u) << 4);
            float dl = d * float(ls - 32);
            device const float* xb = xrow + size_t(b) * 256u + ib * 32u;
            float bsum = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {
                uchar q = blk[8u + ib * 16u + lane4 + i];
                bsum = fma(xb[lane4 + i], float(KVALUES_IQ4NL[q & 0xFu]), bsum);
                bsum = fma(xb[16u + lane4 + i], float(KVALUES_IQ4NL[q >> 4]), bsum);
            }
            sum = fma(bsum, dl, sum);
        }
    } else if (qtype == 21u) {
        // IQ3_S: 256 weights / 110 bytes (f16 d[2], qs[64], qh[8], signs[32], scales[4])
        uint nb = K >> 8;
        uint ib32 = tid >> 2;
        uint l = tid & 3u;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 110u;
            float d = f16_bits_to_f32(read_u16(blk));
            device const uchar* qs = blk + 2u;
            device const uchar* qh = blk + 66u;
            device const uchar* signs = blk + 74u;
            device const uchar* scales = blk + 106u;
            uchar sc_byte = scales[ib32 >> 1];
            int sc4 = (ib32 & 1u) ? int(sc_byte >> 4) : int(sc_byte & 0xFu);
            float db = d * float(1 + 2 * sc4);
            uint qhb = qh[ib32];
            uint g1 = IQ3S_GRID[qs[ib32 * 8u + 2u * l] | ((qhb << (8u - 2u * l)) & 256u)];
            uint g2 = IQ3S_GRID[qs[ib32 * 8u + 2u * l + 1u] | ((qhb << (7u - 2u * l)) & 256u)];
            uchar sb = signs[ib32 * 4u + l];
            device const float* xb = xrow + size_t(b) * 256u + ib32 * 32u + l * 8u;
            float bsum = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                float w1 = float((g1 >> (j * 8u)) & 0xFFu) * ((sb & (1u << j)) ? -1.0f : 1.0f);
                float w2 = float((g2 >> (j * 8u)) & 0xFFu) * ((sb & (1u << (j + 4u))) ? -1.0f : 1.0f);
                bsum = fma(xb[j], w1, bsum);
                bsum = fma(xb[j + 4u], w2, bsum);
            }
            sum = fma(bsum, db, sum);
        }
    }
    return simd_sum(sum);
}

kernel void matvec_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint4& dims  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint N = dims.y, K = dims.z;
    uint row = tgid.x * 4u + tid.y;
    if (row >= N) return;
    device const float* wrow = W + size_t(row) * K;
    float sum = 0.0f;
    for (uint j = tid.x; j < K; j += 32u) {
        sum = fma(X[j], wrow[j], sum);
    }
    sum = simd_sum(sum);
    if (tid.x == 0u) Y[row] = sum;
}

kernel void matmul_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint4& dims  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    uint M = dims.x, N = dims.y, K = dims.z;
    uint row = tgid.y * 16u + lid.y;
    uint col = tgid.x * 16u + lid.x;

    threadgroup float tileX[16][16];
    threadgroup float tileW[16][16];

    float sum = 0.0f;
    uint num_tiles = (K + 15u) / 16u;
    for (uint t = 0u; t < num_tiles; ++t) {
        uint k_x = t * 16u + lid.x;
        uint k_w = t * 16u + lid.y;
        tileX[lid.y][lid.x] = (row < M && k_x < K) ? X[size_t(row) * K + k_x] : 0.0f;
        tileW[lid.y][lid.x] = (col < N && k_w < K) ? W[size_t(col) * K + k_w] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < 16u; ++k) {
            sum = fma(tileX[lid.y][k], tileW[k][lid.x], sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < M && col < N) {
        Y[size_t(row) * N + col] = sum;
    }
}

struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint qtype;
    uint row_bytes;
    uint mode;
};

// Specialized zero-branch vectorized Q4_0 GEMV (M == 1) with float4 activation loads
kernel void matvec_q4_0_fast(
    device const float* X   [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    if (row >= p.N) return;
    uint nb = p.K >> 5;
    uint grp = tid.x >> 2;
    uint lane4 = (tid.x & 3u) * 4u;
    device const uchar* wrow = W + size_t(row) * p.row_bytes;

    float sum = 0.0f;
    for (uint b = grp; b < nb; b += 8u) {
        device const uchar* blk = wrow + size_t(b) * 18u;
        float d = f16_bits_to_f32(read_u16(blk));
        uint q4 = read_u32(blk + 2u + lane4);
        uchar q0 = uchar(q4 & 0xFFu);
        uchar q1 = uchar((q4 >> 8) & 0xFFu);
        uchar q2 = uchar((q4 >> 16) & 0xFFu);
        uchar q3 = uchar((q4 >> 24) & 0xFFu);
        device const float* xb = X + size_t(b) * 32u + lane4;
        float4 xlo = ((device const float4*)xb)[0];
        float4 xhi = ((device const float4*)(xb + 16u))[0];
        float4 wlo = float4(
            float(int(q0 & 0xFu) - 8),
            float(int(q1 & 0xFu) - 8),
            float(int(q2 & 0xFu) - 8),
            float(int(q3 & 0xFu) - 8)
        );
        float4 whi = float4(
            float(int(q0 >> 4) - 8),
            float(int(q1 >> 4) - 8),
            float(int(q2 >> 4) - 8),
            float(int(q3 >> 4) - 8)
        );
        float bs = dot(xlo, wlo) + dot(xhi, whi);
        sum = fma(bs, d, sum);
    }
    sum = simd_sum(sum);
    if (tid.x == 0u) Y[row] = sum;
}

// Specialized zero-branch vectorized Q8_0 GEMV (M == 1) with float4 activation loads
kernel void matvec_q8_0_fast(
    device const float* X   [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    if (row >= p.N) return;
    uint nb = p.K >> 5;
    uint grp = tid.x >> 3;
    uint lane4 = (tid.x & 7u) * 4u;
    device const uchar* wrow = W + size_t(row) * p.row_bytes;

    float sum = 0.0f;
    for (uint b = grp; b < nb; b += 4u) {
        device const uchar* blk = wrow + size_t(b) * 34u;
        float d = f16_bits_to_f32(read_u16(blk));
        device const char* qs = (device const char*)(blk + 2u + lane4);
        device const float* xb = X + size_t(b) * 32u + lane4;
        float4 xv = ((device const float4*)xb)[0];
        float4 wv = float4(float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]));
        sum = fma(dot(xv, wv), d, sum);
    }
    sum = simd_sum(sum);
    if (tid.x == 0u) Y[row] = sum;
}

kernel void matvec_quant(
    device const float* X   [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m_idx = tgid.y;
    if (row >= p.N || m_idx >= p.M) return;
    float sum = dot_quant_simd(
        X + size_t(m_idx) * p.K,
        W + size_t(row) * p.row_bytes,
        p.K, p.qtype, tid.x
    );
    if (tid.x == 0u) Y[size_t(m_idx) * p.N + row] = sum;
}

// 8-token tiled weight-reusing Q4_0 GEMM for fast Metal prefill
kernel void matvec_q4_0_batch(
    device const float* X   [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_cnt = min(8u, p.M - m0);
    uint nb = p.K >> 5;
    uint grp = tid.x >> 2;
    uint lane4 = (tid.x & 3u) * 4u;
    device const uchar* wrow = W + size_t(row) * p.row_bytes;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint b = grp; b < nb; b += 8u) {
        device const uchar* blk = wrow + size_t(b) * 18u;
        float d = f16_bits_to_f32(read_u16(blk));
        uint q4 = read_u32(blk + 2u + lane4);
        uchar q0 = uchar(q4 & 0xFFu);
        uchar q1 = uchar((q4 >> 8) & 0xFFu);
        uchar q2 = uchar((q4 >> 16) & 0xFFu);
        uchar q3 = uchar((q4 >> 24) & 0xFFu);
        float4 wlo = float4(
            float(int(q0 & 0xFu) - 8),
            float(int(q1 & 0xFu) - 8),
            float(int(q2 & 0xFu) - 8),
            float(int(q3 & 0xFu) - 8)
        );
        float4 whi = float4(
            float(int(q0 >> 4) - 8),
            float(int(q1 >> 4) - 8),
            float(int(q2 >> 4) - 8),
            float(int(q3 >> 4) - 8)
        );
        size_t boff = size_t(b) * 32u + lane4;
        for (uint t = 0u; t < m_cnt; ++t) {
            device const float* xb = X + size_t(m0 + t) * p.K + boff;
            float4 xlo = ((device const float4*)xb)[0];
            float4 xhi = ((device const float4*)(xb + 16u))[0];
            sum[t] = fma(dot(xlo, wlo) + dot(xhi, whi), d, sum[t]);
        }
    }
    for (uint t = 0u; t < m_cnt; ++t) {
        float s = simd_sum(sum[t]);
        if (tid.x == 0u) Y[size_t(m0 + t) * p.N + row] = s;
    }
}

// 8-token tiled weight-reusing Q8_0 GEMM for fast Metal prefill
kernel void matvec_q8_0_batch(
    device const float* X   [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_cnt = min(8u, p.M - m0);
    uint nb = p.K >> 5;
    uint grp = tid.x >> 3;
    uint lane4 = (tid.x & 7u) * 4u;
    device const uchar* wrow = W + size_t(row) * p.row_bytes;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint b = grp; b < nb; b += 4u) {
        device const uchar* blk = wrow + size_t(b) * 34u;
        float d = f16_bits_to_f32(read_u16(blk));
        device const char* qs = (device const char*)(blk + 2u + lane4);
        float4 wv = float4(float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]));
        size_t boff = size_t(b) * 32u + lane4;
        for (uint t = 0u; t < m_cnt; ++t) {
            device const float* xb = X + size_t(m0 + t) * p.K + boff;
            float4 xv = ((device const float4*)xb)[0];
            sum[t] = fma(dot(xv, wv), d, sum[t]);
        }
    }
    for (uint t = 0u; t < m_cnt; ++t) {
        float s = simd_sum(sum[t]);
        if (tid.x == 0u) Y[size_t(m0 + t) * p.N + row] = s;
    }
}

kernel void mlp_gate_up_geglu(
    device const float* X      [[buffer(0)]],
    device const uchar* W_gate [[buffer(1)]],
    device const uchar* W_up   [[buffer(2)]],
    device float* Out          [[buffer(3)]],
    constant QuantParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m_idx = tgid.y;
    if (row >= p.N || m_idx >= p.M) return;
    device const float* xrow = X + size_t(m_idx) * p.K;
    float g = dot_quant_simd(xrow, W_gate + size_t(row) * p.row_bytes, p.K, p.qtype, tid.x);
    float u = dot_quant_simd(xrow, W_up   + size_t(row) * p.row_bytes, p.K, p.qtype, tid.x);
    if (tid.x == 0u) {
        Out[size_t(m_idx) * p.N + row] = apply_act(g, p.mode) * u;
    }
}

struct MoeParams {
    uint seq_len;
    uint top_k;
    uint moe_inter;
    uint hidden;
    uint qtype;
    uint row_bytes;
    uint mode;
    uint _pad;
    ulong expert_stride;
};

kernel void moe_gate_up_geglu_quant(
    device const float* X      [[buffer(0)]],
    device const uchar* W_gu   [[buffer(1)]],
    device const uint* exp_ids [[buffer(2)]],
    device float* Out_act      [[buffer(3)]],
    constant MoeParams& p      [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid  [[thread_position_in_threadgroup]]
) {
    uint r = tgid.x * 4u + tid.y;
    uint k_idx = tgid.y;
    uint t = tgid.z;
    if (r >= p.moe_inter || k_idx >= p.top_k || t >= p.seq_len) return;
    uint exp_id = exp_ids[size_t(t) * p.top_k + k_idx];
    device const float* xrow = X + size_t(t) * p.hidden;
    device const uchar* w_exp = W_gu + size_t(exp_id) * size_t(p.expert_stride);
    float g = dot_quant_simd(xrow, w_exp + size_t(r) * p.row_bytes, p.hidden, p.qtype, tid.x);
    float u = dot_quant_simd(xrow, w_exp + size_t(r + p.moe_inter) * p.row_bytes, p.hidden, p.qtype, tid.x);
    if (tid.x == 0u) {
        Out_act[(size_t(t) * p.top_k + k_idx) * p.moe_inter + r] = apply_act(g, p.mode) * u;
    }
}

struct MoeSepParams {
    uint seq_len;
    uint top_k;
    uint moe_inter;
    uint hidden;
    uint g_qtype;
    uint g_row_bytes;
    uint u_qtype;
    uint u_row_bytes;
    uint mode;
    uint _pad;
    ulong g_expert_stride;
    ulong u_expert_stride;
};

kernel void moe_gate_up_sep_geglu_quant(
    device const float* X      [[buffer(0)]],
    device const uchar* W_gate [[buffer(1)]],
    device const uchar* W_up   [[buffer(2)]],
    device const uint* exp_ids [[buffer(3)]],
    device float* Out_act      [[buffer(4)]],
    constant MoeSepParams& p   [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid  [[thread_position_in_threadgroup]]
) {
    uint r = tgid.x * 4u + tid.y;
    uint k_idx = tgid.y;
    uint t = tgid.z;
    if (r >= p.moe_inter || k_idx >= p.top_k || t >= p.seq_len) return;
    uint exp_id = exp_ids[size_t(t) * p.top_k + k_idx];
    device const float* xrow = X + size_t(t) * p.hidden;
    device const uchar* wg_exp = W_gate + size_t(exp_id) * size_t(p.g_expert_stride);
    device const uchar* wu_exp = W_up   + size_t(exp_id) * size_t(p.u_expert_stride);
    float g = dot_quant_simd(xrow, wg_exp + size_t(r) * p.g_row_bytes, p.hidden, p.g_qtype, tid.x);
    float u = dot_quant_simd(xrow, wu_exp + size_t(r) * p.u_row_bytes, p.hidden, p.u_qtype, tid.x);
    if (tid.x == 0u) {
        Out_act[(size_t(t) * p.top_k + k_idx) * p.moe_inter + r] = apply_act(g, p.mode) * u;
    }
}

kernel void moe_down_reduce_quant(
    device const float* Act         [[buffer(0)]],
    device const uchar* W_dn        [[buffer(1)]],
    device const uint* exp_ids      [[buffer(2)]],
    device const float* exp_weights [[buffer(3)]],
    device float* Out               [[buffer(4)]],
    constant MoeParams& p           [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint t = tgid.y;
    if (row >= p.hidden || t >= p.seq_len) return;
    float total = 0.0f;
    for (uint k_idx = 0u; k_idx < p.top_k; ++k_idx) {
        uint exp_id = exp_ids[size_t(t) * p.top_k + k_idx];
        device const uchar* wrow = W_dn + size_t(exp_id) * size_t(p.expert_stride) + size_t(row) * p.row_bytes;
        device const float* arow = Act + (size_t(t) * p.top_k + k_idx) * p.moe_inter;
        float val = dot_quant_simd(arow, wrow, p.moe_inter, p.qtype, tid.x);
        if (tid.x == 0u) {
            total = fma(val, exp_weights[size_t(t) * p.top_k + k_idx], total);
        }
    }
    if (tid.x == 0u) {
        Out[size_t(t) * p.hidden + row] = total;
    }
}

struct RmsParams {
    uint rows;
    uint dim;
    float eps;
    uint with_scale;
};

kernel void rmsnorm_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant RmsParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    device const float* xrow = X + size_t(tgid) * p.dim;
    device float* yrow = Y + size_t(tgid) * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 32u) {
        float v = xrow[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    float inv = rsqrt(ss / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 32u) {
        float v = xrow[i] * inv;
        if (p.with_scale != 0u) v *= W[i];
        yrow[i] = v;
    }
}

kernel void geglu_f32(
    device const float* G [[buffer(0)]],
    device const float* U [[buffer(1)]],
    device float* O       [[buffer(2)]],
    constant uint2& p     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.x) return;
    O[gid] = apply_act(G[gid], p.y) * U[gid];
}

kernel void vision_attn_f32(
    device const float* Q      [[buffer(0)]],
    device const float* K      [[buffer(1)]],
    device const float* V      [[buffer(2)]],
    device const uchar* pad    [[buffer(3)]],
    device float* O            [[buffer(4)]],
    constant uint4& p          [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint num_patches = p.x, num_heads = p.y, num_kv_heads = p.z, head_dim = p.w;
    uint qi = tgid.x;
    uint h = tgid.y;
    if (qi >= num_patches || h >= num_heads) return;
    uint kvh = h / (num_heads / num_kv_heads);

    device float* o_vec = O + (size_t(qi) * num_heads + h) * head_dim;
    if (pad[qi] != 0u) {
        for (uint d = tid; d < head_dim; d += 32u) o_vec[d] = 0.0f;
        return;
    }

    device const float* q_vec = Q + (size_t(qi) * num_heads + h) * head_dim;
    float q_reg[8];
    float o_reg[8];
    uint n_elems = (head_dim + 31u) / 32u;
    for (uint i = 0u; i < n_elems; ++i) {
        uint d = tid + i * 32u;
        q_reg[i] = (d < head_dim) ? q_vec[d] : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (uint ki = 0u; ki < num_patches; ++ki) {
        if (pad[ki] != 0u) continue;
        device const float* k_vec = K + (size_t(ki) * num_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            if (d < head_dim) dot = fma(q_reg[i], k_vec[d], dot);
        }
        float s = simd_sum(dot);
        float new_m = max(m_max, s);
        float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float exp_s = exp(s - new_m);
        l_sum = l_sum * exp_old + exp_s;
        m_max = new_m;

        device const float* v_vec = V + (size_t(ki) * num_kv_heads + kvh) * head_dim;
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            if (d < head_dim) o_reg[i] = fma(exp_s, v_vec[d], o_reg[i] * exp_old);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0u; i < n_elems; ++i) {
        uint d = tid + i * 32u;
        if (d < head_dim) o_vec[d] = o_reg[i] * inv_l;
    }
}

struct GqaParams {
    uint seq_len;
    uint past_len;
    uint total_kv;
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint sliding_window;
    uint has_vis_bidir;
    uint kv_ring_cap;
    uint _pad;
};

struct GqaSplitParams {
    uint past_len;
    uint total_kv;
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint sliding_window;
    uint kv_ring_cap;
    uint num_splits;
};

kernel void gqa_attn_f16(
    device const float* Q      [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device const int* vis_bids [[buffer(3)]],
    device float* O            [[buffer(4)]],
    constant GqaParams& p      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    uint qi = tgid.x;
    uint h  = tgid.y;
    if (qi >= p.seq_len || h >= p.num_heads) return;

    uint tid = lid.x;
    uint w   = lid.y;
    uint kvh = h / (p.num_heads / p.num_kv_heads);
    uint q_pos = p.past_len + qi;
    uint hd = p.head_dim;

    device const float* q_vec = Q + (size_t(qi) * p.num_heads + h) * hd;
    float q_reg[16];
    float o_reg[16];
    for (uint i = 0u; i < 16u; ++i) o_reg[i] = 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][512];

    if (p.has_vis_bidir == 0u && ((hd & 3u) == 0u)) {
        uint n_vec = (hd / 4u + 31u) / 32u;
        for (uint v = 0u; v < n_vec; ++v) {
            uint d0 = (tid + v * 32u) * 4u;
            if (d0 < hd) {
                float4 qv = ((device const float4*)(q_vec + d0))[0];
                q_reg[v * 4u + 0u] = qv.x; q_reg[v * 4u + 1u] = qv.y;
                q_reg[v * 4u + 2u] = qv.z; q_reg[v * 4u + 3u] = qv.w;
            }
        }
        uint ki_end = min(q_pos + 1u, p.total_kv);
        uint ki_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                      ? (q_pos + 1u - p.sliding_window) : 0u;
        for (uint ki = ki_start + w; ki < ki_end; ki += 4u) {
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * hd;
            device const half4* k4 = (device const half4*)(K_cache + kv_off);
            float dot = 0.0f;
            for (uint v = 0u; v < n_vec; ++v) {
                uint vi = tid + v * 32u;
                if (vi * 4u < hd) {
                    float4 kv = float4(k4[vi]);
                    dot = fma(q_reg[v * 4u + 0u], kv.x, dot);
                    dot = fma(q_reg[v * 4u + 1u], kv.y, dot);
                    dot = fma(q_reg[v * 4u + 2u], kv.z, dot);
                    dot = fma(q_reg[v * 4u + 3u], kv.w, dot);
                }
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const half4* v4 = (device const half4*)(V_cache + kv_off);
            for (uint v = 0u; v < n_vec; ++v) {
                uint vi = tid + v * 32u;
                if (vi * 4u < hd) {
                    float4 vv = float4(v4[vi]);
                    o_reg[v * 4u + 0u] = fma(exp_s, vv.x, o_reg[v * 4u + 0u] * exp_old);
                    o_reg[v * 4u + 1u] = fma(exp_s, vv.y, o_reg[v * 4u + 1u] * exp_old);
                    o_reg[v * 4u + 2u] = fma(exp_s, vv.z, o_reg[v * 4u + 2u] * exp_old);
                    o_reg[v * 4u + 3u] = fma(exp_s, vv.w, o_reg[v * 4u + 3u] * exp_old);
                }
            }
        }
        for (uint v = 0u; v < n_vec; ++v) {
            uint d0 = (tid + v * 32u) * 4u;
            if (d0 < hd) {
                sm_o[w][d0 + 0u] = o_reg[v * 4u + 0u];
                sm_o[w][d0 + 1u] = o_reg[v * 4u + 1u];
                sm_o[w][d0 + 2u] = o_reg[v * 4u + 2u];
                sm_o[w][d0 + 3u] = o_reg[v * 4u + 3u];
            }
        }
    } else {
        uint n_elems = (hd + 31u) / 32u;
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            q_reg[i] = (d < hd) ? q_vec[d] : 0.0f;
        }
        int qb = (p.has_vis_bidir != 0u) ? vis_bids[qi] : -1;
        uint ki_end = (p.has_vis_bidir != 0u) ? p.total_kv : min(q_pos + 1u, p.total_kv);
        uint ki_start = (p.has_vis_bidir == 0u && p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                      ? (q_pos + 1u - p.sliding_window) : 0u;
        for (uint ki = ki_start + w; ki < ki_end; ki += 4u) {
            if (p.has_vis_bidir != 0u) {
                bool causal = (ki <= q_pos);
                bool same_block = (qb >= 0 && ki >= p.past_len && qb == vis_bids[ki - p.past_len]);
                uint dist = (q_pos >= ki) ? (q_pos - ki) : (ki - q_pos);
                bool in_win = (p.sliding_window == 0u) || (dist < p.sliding_window);
                if (!((causal || same_block) && in_win)) continue;
            }
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * hd;
            device const half* k_vec = K_cache + kv_off;
            float dot = 0.0f;
            for (uint i = 0u; i < n_elems; ++i) {
                uint d = tid + i * 32u;
                if (d < hd) dot = fma(q_reg[i], float(k_vec[d]), dot);
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const half* v_vec = V_cache + kv_off;
            for (uint i = 0u; i < n_elems; ++i) {
                uint d = tid + i * 32u;
                if (d < hd) o_reg[i] = fma(exp_s, float(v_vec[d]), o_reg[i] * exp_old);
            }
        }
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            if (d < hd) sm_o[w][d] = o_reg[i];
        }
    }

    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (w == 0u) {
        float g_m = -1e30f;
        for (uint j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = max(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? exp(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? exp(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? exp(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? exp(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device float* o_vec = O + (size_t(qi) * p.num_heads + h) * hd;
        for (uint d = tid; d < hd; d += 32u) {
            float acc = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                      + a2 * sm_o[2][d] + a3 * sm_o[3][d];
            o_vec[d] = acc * inv_l;
        }
    }
}

kernel void gqa_attn_split_f16(
    device const float* Q      [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* split_out    [[buffer(3)]],
    constant GqaSplitParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    uint sp = tgid.x;
    uint h  = tgid.y;
    if (sp >= p.num_splits || h >= p.num_heads) return;

    uint tid = lid.x;
    uint w   = lid.y;
    uint hd  = p.head_dim;
    uint q_pos = p.past_len;
    uint ki_end = min(q_pos + 1u, p.total_kv);
    uint ki_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                  ? (q_pos + 1u - p.sliding_window) : 0u;
    uint kv_len = (ki_end > ki_start) ? (ki_end - ki_start) : 0u;
    uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    uint s_start = ki_start + sp * chunk;
    uint s_end = min(s_start + chunk, ki_end);

    size_t out_stride = size_t(2u + hd);
    device float* sp_dst = split_out + (size_t(h) * p.num_splits + sp) * out_stride;

    if (s_start >= s_end) {
        if (w == 0u && tid == 0u) {
            sp_dst[0] = -1e30f;
            sp_dst[1] = 0.0f;
        }
        return;
    }

    uint kvh = h / (p.num_heads / p.num_kv_heads);
    device const float* q_vec = Q + size_t(h) * hd;

    float q_reg[16];
    float o_reg[16];
    for (uint i = 0u; i < 16u; ++i) o_reg[i] = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][512];

    if ((hd & 3u) == 0u) {
        uint n_vec = (hd / 4u + 31u) / 32u;
        for (uint v = 0u; v < n_vec; ++v) {
            uint d0 = (tid + v * 32u) * 4u;
            if (d0 < hd) {
                float4 qv = ((device const float4*)(q_vec + d0))[0];
                q_reg[v * 4u + 0u] = qv.x; q_reg[v * 4u + 1u] = qv.y;
                q_reg[v * 4u + 2u] = qv.z; q_reg[v * 4u + 3u] = qv.w;
            }
        }
        for (uint ki = s_start + w; ki < s_end; ki += 4u) {
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * hd;
            device const half4* k4 = (device const half4*)(K_cache + kv_off);
            float dot = 0.0f;
            for (uint v = 0u; v < n_vec; ++v) {
                uint vi = tid + v * 32u;
                if (vi * 4u < hd) {
                    float4 kv = float4(k4[vi]);
                    dot = fma(q_reg[v * 4u + 0u], kv.x, dot);
                    dot = fma(q_reg[v * 4u + 1u], kv.y, dot);
                    dot = fma(q_reg[v * 4u + 2u], kv.z, dot);
                    dot = fma(q_reg[v * 4u + 3u], kv.w, dot);
                }
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const half4* v4 = (device const half4*)(V_cache + kv_off);
            for (uint v = 0u; v < n_vec; ++v) {
                uint vi = tid + v * 32u;
                if (vi * 4u < hd) {
                    float4 vv = float4(v4[vi]);
                    o_reg[v * 4u + 0u] = fma(exp_s, vv.x, o_reg[v * 4u + 0u] * exp_old);
                    o_reg[v * 4u + 1u] = fma(exp_s, vv.y, o_reg[v * 4u + 1u] * exp_old);
                    o_reg[v * 4u + 2u] = fma(exp_s, vv.z, o_reg[v * 4u + 2u] * exp_old);
                    o_reg[v * 4u + 3u] = fma(exp_s, vv.w, o_reg[v * 4u + 3u] * exp_old);
                }
            }
        }
        for (uint v = 0u; v < n_vec; ++v) {
            uint d0 = (tid + v * 32u) * 4u;
            if (d0 < hd) {
                sm_o[w][d0 + 0u] = o_reg[v * 4u + 0u];
                sm_o[w][d0 + 1u] = o_reg[v * 4u + 1u];
                sm_o[w][d0 + 2u] = o_reg[v * 4u + 2u];
                sm_o[w][d0 + 3u] = o_reg[v * 4u + 3u];
            }
        }
    } else {
        uint n_elems = (hd + 31u) / 32u;
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            q_reg[i] = (d < hd) ? q_vec[d] : 0.0f;
        }
        for (uint ki = s_start + w; ki < s_end; ki += 4u) {
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * hd;
            device const half* k_vec = K_cache + kv_off;
            float dot = 0.0f;
            for (uint i = 0u; i < n_elems; ++i) {
                uint d = tid + i * 32u;
                if (d < hd) dot = fma(q_reg[i], float(k_vec[d]), dot);
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const half* v_vec = V_cache + kv_off;
            for (uint i = 0u; i < n_elems; ++i) {
                uint d = tid + i * 32u;
                if (d < hd) o_reg[i] = fma(exp_s, float(v_vec[d]), o_reg[i] * exp_old);
            }
        }
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            if (d < hd) sm_o[w][d] = o_reg[i];
        }
    }

    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (w == 0u) {
        float g_m = -1e30f;
        for (uint j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = max(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? exp(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? exp(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? exp(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? exp(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        if (tid == 0u) {
            sp_dst[0] = g_m;
            sp_dst[1] = g_l;
        }
        for (uint d = tid; d < hd; d += 32u) {
            sp_dst[2u + d] = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                           + a2 * sm_o[2][d] + a3 * sm_o[3][d];
        }
    }
}

kernel void gqa_attn_reduce_f32(
    device const float* split_out [[buffer(0)]],
    device float* O               [[buffer(1)]],
    constant uint4& p             [[buffer(2)]],
    uint h   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint num_heads = p.x, hd = p.y, num_splits = p.z;
    if (h >= num_heads) return;

    size_t stride = size_t(2u + hd);
    device const float* base = split_out + size_t(h) * num_splits * stride;

    threadgroup float sm_alpha[64];
    threadgroup float sm_inv_l;

    if (tid == 0u) {
        float g_m = -1e30f;
        for (uint sp = 0u; sp < num_splits; ++sp) {
            device const float* sp_p = base + size_t(sp) * stride;
            if (sp_p[1] > 0.0f) g_m = max(g_m, sp_p[0]);
        }
        float g_l = 0.0f;
        for (uint sp = 0u; sp < num_splits; ++sp) {
            device const float* sp_p = base + size_t(sp) * stride;
            float sl = sp_p[1];
            float a = (sl > 0.0f) ? exp(sp_p[0] - g_m) : 0.0f;
            sm_alpha[sp] = a;
            g_l += sl * a;
        }
        sm_inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_l = sm_inv_l;
    device float* o_vec = O + size_t(h) * hd;
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint sp = 0u; sp < num_splits; ++sp) {
            float a = sm_alpha[sp];
            if (a != 0.0f) {
                acc = fma(a, base[size_t(sp) * stride + 2u + d], acc);
            }
        }
        o_vec[d] = acc * inv_l;
    }
}

// Q8_0 GQA attention (standard 34-byte GGML Q8_0 blocks, head_dim % 32 == 0, head_dim <= 512).
kernel void gqa_attn_q8_0(
    device const float* Q      [[buffer(0)]],
    device const uchar* K_cache [[buffer(1)]],
    device const uchar* V_cache [[buffer(2)]],
    device const int* vis_bids [[buffer(3)]],
    device float* O            [[buffer(4)]],
    constant GqaParams& p      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    uint qi = tgid.x;
    uint h  = tgid.y;
    if (qi >= p.seq_len || h >= p.num_heads) return;

    uint tid = lid.x;
    uint w   = lid.y;
    uint hd  = p.head_dim;
    uint nb  = hd >> 5u;
    size_t head_bytes = size_t(nb) * 34u;
    uint kvh = h / (p.num_heads / p.num_kv_heads);
    uint q_pos = p.past_len + qi;

    device const float* q_vec = Q + (size_t(qi) * p.num_heads + h) * hd;
    float q_reg[16];
    float o_reg[16];
    for (uint i = 0u; i < nb; ++i) {
        q_reg[i] = q_vec[i * 32u + tid];
        o_reg[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][512];

    if (p.has_vis_bidir != 0u) {
        int qb = vis_bids[qi];
        for (uint ki = w; ki < p.total_kv; ki += 4u) {
            bool causal = (ki <= q_pos);
            bool same_block = (qb >= 0 && ki >= p.past_len && qb == vis_bids[ki - p.past_len]);
            uint dist = (q_pos >= ki) ? (q_pos - ki) : (ki - q_pos);
            bool in_win = (p.sliding_window == 0u) || (dist < p.sliding_window);
            if (!((causal || same_block) && in_win)) continue;

            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * head_bytes;
            device const uchar* k_blk = K_cache + kv_off;
            float dot = 0.0f;
            for (uint i = 0u; i < nb; ++i) {
                device const uchar* b = k_blk + size_t(i) * 34u;
                float d_sc = f16_bits_to_f32(ushort(b[0]) | (ushort(b[1]) << 8));
                dot = fma(q_reg[i], d_sc * float(as_type<char>(b[2u + tid])), dot);
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const uchar* v_blk = V_cache + kv_off;
            for (uint i = 0u; i < nb; ++i) {
                device const uchar* b = v_blk + size_t(i) * 34u;
                float d_sc = f16_bits_to_f32(ushort(b[0]) | (ushort(b[1]) << 8));
                o_reg[i] = fma(exp_s * d_sc, float(as_type<char>(b[2u + tid])), o_reg[i] * exp_old);
            }
        }
    } else {
        uint ki_end = min(q_pos + 1u, p.total_kv);
        uint ki_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                      ? (q_pos + 1u - p.sliding_window) : 0u;
        for (uint ki = ki_start + w; ki < ki_end; ki += 4u) {
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * head_bytes;
            device const uchar* k_blk = K_cache + kv_off;
            float dot = 0.0f;
            for (uint i = 0u; i < nb; ++i) {
                device const uchar* b = k_blk + size_t(i) * 34u;
                float d_sc = f16_bits_to_f32(ushort(b[0]) | (ushort(b[1]) << 8));
                dot = fma(q_reg[i], d_sc * float(as_type<char>(b[2u + tid])), dot);
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const uchar* v_blk = V_cache + kv_off;
            for (uint i = 0u; i < nb; ++i) {
                device const uchar* b = v_blk + size_t(i) * 34u;
                float d_sc = f16_bits_to_f32(ushort(b[0]) | (ushort(b[1]) << 8));
                o_reg[i] = fma(exp_s * d_sc, float(as_type<char>(b[2u + tid])), o_reg[i] * exp_old);
            }
        }
    }

    for (uint i = 0u; i < nb; ++i) {
        sm_o[w][i * 32u + tid] = o_reg[i];
    }
    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (w == 0u) {
        float g_m = -1e30f;
        for (uint j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = max(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? exp(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? exp(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? exp(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? exp(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device float* o_vec = O + (size_t(qi) * p.num_heads + h) * hd;
        for (uint d = tid; d < hd; d += 32u) {
            float acc = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                      + a2 * sm_o[2][d] + a3 * sm_o[3][d];
            o_vec[d] = acc * inv_l;
        }
    }
}

kernel void gqa_attn_split_q8_0(
    device const float* Q       [[buffer(0)]],
    device const uchar* K_cache [[buffer(1)]],
    device const uchar* V_cache [[buffer(2)]],
    device float* split_out     [[buffer(3)]],
    constant GqaSplitParams& p  [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    uint sp = tgid.x;
    uint h  = tgid.y;
    if (sp >= p.num_splits || h >= p.num_heads) return;

    uint tid = lid.x;
    uint w   = lid.y;
    uint hd  = p.head_dim;
    uint nb  = hd >> 5u;
    size_t head_bytes = size_t(nb) * 34u;
    uint q_pos = p.past_len;
    uint ki_end = min(q_pos + 1u, p.total_kv);
    uint ki_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                  ? (q_pos + 1u - p.sliding_window) : 0u;
    uint kv_len = (ki_end > ki_start) ? (ki_end - ki_start) : 0u;
    uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    uint s_start = ki_start + sp * chunk;
    uint s_end = min(s_start + chunk, ki_end);

    size_t out_stride = size_t(2u + hd);
    device float* sp_dst = split_out + (size_t(h) * p.num_splits + sp) * out_stride;

    if (s_start >= s_end) {
        if (w == 0u && tid == 0u) {
            sp_dst[0] = -1e30f;
            sp_dst[1] = 0.0f;
        }
        return;
    }

    uint kvh = h / (p.num_heads / p.num_kv_heads);
    device const float* q_vec = Q + size_t(h) * hd;

    float q_reg[16];
    float o_reg[16];
    for (uint i = 0u; i < nb; ++i) {
        q_reg[i] = q_vec[i * 32u + tid];
        o_reg[i] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][512];

    for (uint ki = s_start + w; ki < s_end; ki += 4u) {
        uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
        size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * head_bytes;
        device const uchar* k_blk = K_cache + kv_off;
        float dot = 0.0f;
        for (uint i = 0u; i < nb; ++i) {
            device const uchar* b = k_blk + size_t(i) * 34u;
            float d_sc = f16_bits_to_f32(ushort(b[0]) | (ushort(b[1]) << 8));
            dot = fma(q_reg[i], d_sc * float(as_type<char>(b[2u + tid])), dot);
        }
        float s = simd_sum(dot);
        float new_m = max(m_max, s);
        float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float exp_s   = exp(s - new_m);
        l_sum = l_sum * exp_old + exp_s;
        m_max = new_m;

        device const uchar* v_blk = V_cache + kv_off;
        for (uint i = 0u; i < nb; ++i) {
            device const uchar* b = v_blk + size_t(i) * 34u;
            float d_sc = f16_bits_to_f32(ushort(b[0]) | (ushort(b[1]) << 8));
            o_reg[i] = fma(exp_s * d_sc, float(as_type<char>(b[2u + tid])), o_reg[i] * exp_old);
        }
    }

    for (uint i = 0u; i < nb; ++i) {
        sm_o[w][i * 32u + tid] = o_reg[i];
    }
    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (w == 0u) {
        float g_m = -1e30f;
        for (uint j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = max(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? exp(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? exp(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? exp(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? exp(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        if (tid == 0u) {
            sp_dst[0] = g_m;
            sp_dst[1] = g_l;
        }
        for (uint d = tid; d < hd; d += 32u) {
            sp_dst[2u + d] = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                           + a2 * sm_o[2][d] + a3 * sm_o[3][d];
        }
    }
}

// ============================================================================
// GPU-Resident Single-Command-Buffer Decoder Kernels
// ============================================================================

// 8-token tiled weight-reusing fused MLP gate+up+GeGLU for Q4_0
kernel void mlp_gate_up_geglu_q4_0_batch(
    device const float* X      [[buffer(0)]],
    device const uchar* W_gate [[buffer(1)]],
    device const uchar* W_up   [[buffer(2)]],
    device float* Out          [[buffer(3)]],
    constant QuantParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_cnt = min(8u, p.M - m0);
    uint nb = p.K >> 5;
    uint grp = tid.x >> 2;
    uint lane4 = (tid.x & 3u) * 4u;
    device const uchar* wg = W_gate + size_t(row) * p.row_bytes;
    device const uchar* wu = W_up   + size_t(row) * p.row_bytes;

    float gsum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float usum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint b = grp; b < nb; b += 8u) {
        device const uchar* blkg = wg + size_t(b) * 18u;
        device const uchar* blku = wu + size_t(b) * 18u;
        float dg = f16_bits_to_f32(read_u16(blkg));
        float du = f16_bits_to_f32(read_u16(blku));
        uint qg4 = read_u32(blkg + 2u + lane4);
        uint qu4 = read_u32(blku + 2u + lane4);
        float4 wg_lo = float4(
            float(int((qg4 >>  0) & 0xFu) - 8),
            float(int((qg4 >>  8) & 0xFu) - 8),
            float(int((qg4 >> 16) & 0xFu) - 8),
            float(int((qg4 >> 24) & 0xFu) - 8)
        );
        float4 wg_hi = float4(
            float(int((qg4 >>  4) & 0xFu) - 8),
            float(int((qg4 >> 12) & 0xFu) - 8),
            float(int((qg4 >> 20) & 0xFu) - 8),
            float(int((qg4 >> 28) & 0xFu) - 8)
        );
        float4 wu_lo = float4(
            float(int((qu4 >>  0) & 0xFu) - 8),
            float(int((qu4 >>  8) & 0xFu) - 8),
            float(int((qu4 >> 16) & 0xFu) - 8),
            float(int((qu4 >> 24) & 0xFu) - 8)
        );
        float4 wu_hi = float4(
            float(int((qu4 >>  4) & 0xFu) - 8),
            float(int((qu4 >> 12) & 0xFu) - 8),
            float(int((qu4 >> 20) & 0xFu) - 8),
            float(int((qu4 >> 28) & 0xFu) - 8)
        );
        size_t boff = size_t(b) * 32u + lane4;
        for (uint t = 0u; t < m_cnt; ++t) {
            device const float* xb = X + size_t(m0 + t) * p.K + boff;
            float4 xlo = ((device const float4*)xb)[0];
            float4 xhi = ((device const float4*)(xb + 16u))[0];
            gsum[t] = fma(dot(xlo, wg_lo) + dot(xhi, wg_hi), dg, gsum[t]);
            usum[t] = fma(dot(xlo, wu_lo) + dot(xhi, wu_hi), du, usum[t]);
        }
    }
    for (uint t = 0u; t < m_cnt; ++t) {
        float g = simd_sum(gsum[t]);
        float u = simd_sum(usum[t]);
        if (tid.x == 0u) {
            Out[size_t(m0 + t) * p.N + row] = apply_act(g, p.mode) * u;
        }
    }
}

struct RmsResAddParams {
    uint rows;
    uint dim;
    float eps;
    uint with_scale;
    float out_scale;
};

// Fused `H[i] = (H[i] + rmsnorm(X, W)[i]) * out_scale` (4-simdgroup float4 vectorized).
kernel void rmsnorm_residual_add_f32(
    device const float* X        [[buffer(0)]],
    device const float* W        [[buffer(1)]],
    device float* H              [[buffer(2)]],
    constant RmsResAddParams& p  [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (row >= p.rows) return;
    uint D = p.dim;
    uint lane = tid & 31u;
    uint wid  = tid >> 5;
    device const float* xrow = X + size_t(row) * D;
    device float* hrow = H + size_t(row) * D;

    float ss = 0.0f;
    if ((D & 3u) == 0u) {
        uint d4 = D >> 2;
        device const float4* x4 = (device const float4*)xrow;
        for (uint i = tid; i < d4; i += 128u) {
            float4 v = x4[i];
            ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
        }
    } else {
        for (uint i = tid; i < D; i += 128u) {
            float v = xrow[i];
            ss = fma(v, v, ss);
        }
    }
    ss = simd_sum(ss);
    threadgroup float sm_ss[4];
    if (lane == 0u) sm_ss[wid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3];
        sm_ss[0] = rsqrt(total / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm_ss[0];
    float out_scale = p.out_scale;

    if ((D & 3u) == 0u) {
        uint d4 = D >> 2;
        device const float4* x4 = (device const float4*)xrow;
        device float4* h4 = (device float4*)hrow;
        if (p.with_scale != 0u) {
            device const float4* w4 = (device const float4*)W;
            for (uint i = tid; i < d4; i += 128u) {
                h4[i] = (h4[i] + x4[i] * inv * w4[i]) * out_scale;
            }
        } else {
            for (uint i = tid; i < d4; i += 128u) {
                h4[i] = (h4[i] + x4[i] * inv) * out_scale;
            }
        }
    } else {
        for (uint i = tid; i < D; i += 128u) {
            float v = xrow[i] * inv;
            if (p.with_scale != 0u) v *= W[i];
            hrow[i] = (hrow[i] + v) * out_scale;
        }
    }
}

struct RmsRopeKvParams {
    uint seq_len;
    uint past_len;
    uint num_heads;
    uint head_dim;
    float eps;
    uint with_scale;
    uint has_rope;
    uint write_at_pos;
    uint out_is_f16;
    uint kv_ring_cap;
};

// Fused per-head RMSNorm + optional RoPE + optional direct write to F32 or F16 KV cache.
kernel void rmsnorm_rope_kv_f32(
    device const float* X        [[buffer(0)]],
    device const float* W        [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device uchar* Out            [[buffer(3)]],
    constant RmsRopeKvParams& p  [[buffer(4)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (blk >= p.seq_len * p.num_heads) return;
    uint t = blk / p.num_heads;
    uint h = blk % p.num_heads;
    uint pos = p.past_len + t;
    uint hd = p.head_dim;

    device const float* xrow = X + (size_t(t) * p.num_heads + h) * hd;
    uint dst_t = (p.write_at_pos != 0u)
        ? ((p.kv_ring_cap > 0u) ? (pos % p.kv_ring_cap) : pos)
        : t;
    size_t dst_off = (size_t(dst_t) * p.num_heads + h) * hd;

    float inv = 1.0f;
    if (p.with_scale != 2u) {
        float ss = 0.0f;
        for (uint i = tid; i < hd; i += 32u) {
            float v = xrow[i];
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        inv = rsqrt(ss / float(hd) + p.eps);
    }

    bool do_scale = (p.with_scale == 1u);
    if (p.out_is_f16 != 0u) {
        device half* orow16 = ((device half*)Out) + dst_off;
        if (p.has_rope != 0u) {
            uint half_rot = (p.has_rope == 1u) ? (hd >> 1) : (p.has_rope >> 1);
            uint rot_dim = half_rot << 1;
            for (uint i = tid; i < half_rot; i += 32u) {
                float v1 = xrow[i] * inv;
                float v2 = xrow[half_rot + i] * inv;
                if (do_scale) {
                    v1 *= W[i];
                    v2 *= W[half_rot + i];
                }
                float c;
                float s = sincos(float(pos) * inv_freq[i], c);
                orow16[i]            = half(fma(v1, c, -v2 * s));
                orow16[half_rot + i] = half(fma(v2, c,  v1 * s));
            }
            for (uint i = rot_dim + tid; i < hd; i += 32u) {
                float v = xrow[i] * inv;
                if (do_scale) v *= W[i];
                orow16[i] = half(v);
            }
        } else {
            for (uint i = tid; i < hd; i += 32u) {
                float v = xrow[i] * inv;
                if (do_scale) v *= W[i];
                orow16[i] = half(v);
            }
        }
    } else {
        device float* orow = ((device float*)Out) + dst_off;
        if (p.has_rope != 0u) {
            uint half_rot = (p.has_rope == 1u) ? (hd >> 1) : (p.has_rope >> 1);
            uint rot_dim = half_rot << 1;
            for (uint i = tid; i < half_rot; i += 32u) {
                float v1 = xrow[i] * inv;
                float v2 = xrow[half_rot + i] * inv;
                if (do_scale) {
                    v1 *= W[i];
                    v2 *= W[half_rot + i];
                }
                float c;
                float s = sincos(float(pos) * inv_freq[i], c);
                orow[i]            = fma(v1, c, -v2 * s);
                orow[half_rot + i] = fma(v2, c,  v1 * s);
            }
            for (uint i = rot_dim + tid; i < hd; i += 32u) {
                float v = xrow[i] * inv;
                if (do_scale) v *= W[i];
                orow[i] = v;
            }
        } else {
            for (uint i = tid; i < hd; i += 32u) {
                float v = xrow[i] * inv;
                if (do_scale) v *= W[i];
                orow[i] = v;
            }
        }
    }
}

// Fused per-head RMSNorm + optional RoPE + direct GGML Q8_0 KV cache write (head_dim <= 512, % 32 == 0).
kernel void rmsnorm_rope_kv_q8_0(
    device const float* X        [[buffer(0)]],
    device const float* W        [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device uchar* Out            [[buffer(3)]],
    constant RmsRopeKvParams& p  [[buffer(4)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (blk >= p.seq_len * p.num_heads) return;
    uint t = blk / p.num_heads;
    uint h = blk % p.num_heads;
    uint pos = p.past_len + t;
    uint hd = p.head_dim;

    device const float* xrow = X + (size_t(t) * p.num_heads + h) * hd;
    uint dst_t = (p.write_at_pos != 0u)
        ? ((p.kv_ring_cap > 0u) ? (pos % p.kv_ring_cap) : pos)
        : t;

    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 32u) {
        float v = xrow[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    float inv = rsqrt(ss / float(hd) + p.eps);

    threadgroup float sm_q8[512];
    if (p.has_rope != 0u) {
        uint half_dim = hd >> 1;
        for (uint i = tid; i < half_dim; i += 32u) {
            float v1 = xrow[i] * inv;
            float v2 = xrow[half_dim + i] * inv;
            if (p.with_scale != 0u) {
                v1 *= W[i];
                v2 *= W[half_dim + i];
            }
            float c;
            float s = sincos(float(pos) * inv_freq[i], c);
            sm_q8[i]            = fma(v1, c, -v2 * s);
            sm_q8[half_dim + i] = fma(v2, c,  v1 * s);
        }
    } else {
        for (uint i = tid; i < hd; i += 32u) {
            float v = xrow[i] * inv;
            if (p.with_scale != 0u) v *= W[i];
            sm_q8[i] = v;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint n_blks = hd >> 5;
    size_t row_bytes = size_t(n_blks) * 34u;
    device uchar* orow_q8 = Out + (size_t(dst_t) * p.num_heads + h) * row_bytes;
    for (uint b = 0u; b < n_blks; ++b) {
        float val = sm_q8[b * 32u + tid];
        float amax = simd_max(fabs(val));
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        device uchar* blk_dst = orow_q8 + size_t(b) * 34u;
        if (tid == 0u) {
            ushort d_bits = as_type<ushort>(half(d));
            blk_dst[0] = uchar(d_bits & 0xFFu);
            blk_dst[1] = uchar(d_bits >> 8);
        }
        int q = int(rint(val * inv_d));
        q = clamp(q, -127, 127);
        ((device char*)blk_dst)[2u + tid] = char(q);
    }
}

struct ScaleParams {
    uint len;
    float scale;
};

kernel void scale_inplace_f32(
    device float* X            [[buffer(0)]],
    constant ScaleParams& p    [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.len) X[gid] *= p.scale;
}

kernel void ple_combine_f32(
    device const float* normed    [[buffer(0)]],
    device const float* token_ple [[buffer(1)]],
    device float* out             [[buffer(2)]],
    constant ScaleParams& p       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.len) out[gid] = (normed[gid] + token_ple[gid]) * p.scale;
}

struct PleGateParams {
    uint seq_len;
    uint num_layers;
    uint layer_idx;
    uint ple_dim;
    uint mode;
};

kernel void ple_gate_act_mul_f32(
    device const float* gate    [[buffer(0)]],
    device const float* all_ple [[buffer(1)]],
    device float* out           [[buffer(2)]],
    constant PleGateParams& p   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.seq_len * p.ple_dim) return;
    uint t = gid / p.ple_dim;
    uint d = gid % p.ple_dim;
    float pv = all_ple[(size_t(t) * p.num_layers + p.layer_idx) * p.ple_dim + d];
    out[gid] = apply_act(gate[gid], p.mode) * pv;
}

struct MoeRouterScaleParams {
    uint seq_len;
    uint hidden;
    float root_inv;
};

kernel void moe_router_scale_f32(
    device const float* x            [[buffer(0)]],
    device const float* router_scale [[buffer(1)]],
    device float* out                [[buffer(2)]],
    constant MoeRouterScaleParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.seq_len * p.hidden) return;
    uint d = gid % p.hidden;
    out[gid] = x[gid] * router_scale[d] * p.root_inv;
}

struct MoeTopkParams {
    uint seq_len;
    uint num_experts;
    uint top_k;
};

// On-GPU MoE softmax + deterministic top-K expert selection + renormalization + per_expert_scale.
kernel void moe_topk_softmax_f32(
    device const float* scores           [[buffer(0)]],
    device const float* per_expert_scale [[buffer(1)]],
    device uint* out_ids                 [[buffer(2)]],
    device float* out_wts                [[buffer(3)]],
    constant MoeTopkParams& p            [[buffer(4)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (t >= p.seq_len) return;
    device const float* srow = scores + size_t(t) * p.num_experts;
    threadgroup float sm_p[512];

    float local_max = -1e30f;
    for (uint e = tid; e < p.num_experts; e += 32u) {
        local_max = max(local_max, srow[e]);
    }
    float max_val = simd_max(local_max);

    float local_sum = 0.0f;
    for (uint e = tid; e < p.num_experts; e += 32u) {
        float ev = exp(srow[e] - max_val);
        sm_p[e] = ev;
        local_sum += ev;
    }
    float sum_val = simd_sum(local_sum);
    float inv_sum = (sum_val > 0.0f) ? (1.0f / sum_val) : 0.0f;
    for (uint e = tid; e < p.num_experts; e += 32u) {
        sm_p[e] *= inv_sum;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint sel_ids[16];
    float sel_p[16];
    float w_sum = 0.0f;

    for (uint k = 0u; k < p.top_k; ++k) {
        float best_v = -1.0f;
        uint best_i = 0xFFFFFFFFu;
        for (uint e = tid; e < p.num_experts; e += 32u) {
            float v = sm_p[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint oi  = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (tid == 0u) {
            if (best_i >= p.num_experts) {
                best_i = 0u;
                best_v = 0.0f;
            }
            sel_ids[k] = best_i;
            sel_p[k] = best_v;
            w_sum += best_v;
            sm_p[best_i] = -2.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint id = sel_ids[k];
            out_ids[size_t(t) * p.top_k + k] = id;
            out_wts[size_t(t) * p.top_k + k] = (sel_p[k] * inv_w) * per_expert_scale[id];
        }
    }
}

kernel void softcap_inplace_f32(
    device float* logits     [[buffer(0)]],
    constant ScaleParams& p  [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.len) {
        logits[gid] = tanh(clamp(logits[gid] / p.scale, -15.0f, 15.0f)) * p.scale;
    }
}

struct ArgmaxParams {
    uint len;
    uint num_blocks;
};

kernel void argmax_stage1_f32(
    device const float* logits [[buffer(0)]],
    device float* out_vals     [[buffer(1)]],
    device uint* out_idxs      [[buffer(2)]],
    constant ArgmaxParams& p   [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]]
) {
    uint stride = p.num_blocks * 256u;
    float best_v = -3.402823466e+38f;
    uint best_i = 0xFFFFFFFFu;

    for (uint i = tgid * 256u + tid; i < p.len; i += stride) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi  = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    uint warp_id = tid >> 5;
    uint lane_id = tid & 31u;
    if (lane_id == 0u) {
        sm_v[warp_id] = best_v;
        sm_i[warp_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sm_v[0];
        uint bi = sm_i[0];
        for (uint w = 1u; w < 8u; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                bv = sm_v[w];
                bi = sm_i[w];
            }
        }
        out_vals[tgid] = bv;
        out_idxs[tgid] = bi;
    }
}

kernel void argmax_stage2_f32(
    device const float* in_vals [[buffer(0)]],
    device const uint* in_idxs  [[buffer(1)]],
    device uint* out_idx        [[buffer(2)]],
    constant uint& n_blocks     [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    float best_v = -3.402823466e+38f;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < n_blocks; i += 128u) {
        float v = in_vals[i];
        uint idx = in_idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi  = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float sm_v[4];
    threadgroup uint sm_i[4];
    uint warp_id = tid >> 5;
    uint lane_id = tid & 31u;
    if (lane_id == 0u) {
        sm_v[warp_id] = best_v;
        sm_i[warp_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sm_v[0];
        uint bi = sm_i[0];
        for (uint w = 1u; w < 4u; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                bv = sm_v[w];
                bi = sm_i[w];
            }
        }
        out_idx[0] = (bi == 0xFFFFFFFFu) ? 0u : bi;
    }
}
