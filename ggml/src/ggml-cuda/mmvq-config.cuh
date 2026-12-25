#pragma once

#include "common-arch.cuh"
#include "mmvq.cuh"

#define MMVQ_NUM_VARIANTS 3 // Variants per card table, mul_mat_vec_q_switch_variant has one case each.

// Config options for the MMVQ kernel.
// Should not affect results, only speed/register pressure/shared memory use.
// variant is a per-card selector index. 0 is the baseline and 1 is small_k (ncols_dst == 1, K fits in one iteration
// per warp), unless the card table lists its own variants.
// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory
// parallelism.
struct ggml_cuda_mmvq_config {
    ggml_type type;           // GGML_TYPE_COUNT: this card has no such kernel
    int       nwarps;         // warps per thread block
    int       rows_per_block; // weight matrix rows per thread block
    bool      small_k;        // read the gate weights in a separate loop
};

#define CASE(type_, ncols_dst_min_, ncols_dst_max_, variant_, nwarps_, rows_per_block_, small_k_)                     \
    if (type == (type_) && ncols_dst >= (ncols_dst_min_) && ncols_dst <= (ncols_dst_max_) && variant == (variant_)) { \
        static_assert(1 <= (ncols_dst_min_) && (ncols_dst_min_) <= (ncols_dst_max_) &&                                \
                      (ncols_dst_max_) <= MMVQ_MAX_BATCH_SIZE, "bad ncols_dst range");                                \
        static_assert((variant_) >= 0 && (variant_) < MMVQ_NUM_VARIANTS, "bad variant");                              \
        static_assert((nwarps_) == 1 || (nwarps_) == 2 || (nwarps_) == 4 || (nwarps_) == 8, "bad nwarps");            \
        static_assert((rows_per_block_) >= 1 && (rows_per_block_) <= 8, "bad rows_per_block");                        \
        return {(type_), (nwarps_), (rows_per_block_), (small_k_)};                                                   \
    }                                                                                                                 \

#if defined(GGML_USE_HIP)
#include "mmvq-config-gcn.cuh"
#include "mmvq-config-rdna1.cuh"
#include "mmvq-config-rdna2.cuh"
#include "mmvq-config-rdna3.cuh"
#include "mmvq-config-rdna3-5.cuh"
#include "mmvq-config-rdna4.cuh"
#else
#include "mmvq-config-ampere.cuh"
#include "mmvq-config-pascal-dp4a.cuh"
#include "mmvq-config-volta.cuh"
#include "mmvq-config-orin.cuh"
#include "mmvq-config-gb10.cuh"
#endif // defined(GGML_USE_HIP)

#undef CASE

// Whether every table of this build has a variant 0 row for this type at every column count up to MMVQ_MAX_BATCH_SIZE.
static constexpr __host__ bool ggml_cuda_mmvq_tables_complete(ggml_type type) {
    for (int ncols_dst = 1; ncols_dst <= MMVQ_MAX_BATCH_SIZE; ++ncols_dst) {
#if defined(GGML_USE_HIP)
        const ggml_cuda_mmvq_config configs[] = {
            ggml_cuda_mmvq_get_config_gcn(type, ncols_dst, 0),
            ggml_cuda_mmvq_get_config_rdna1(type, ncols_dst, 0),
            ggml_cuda_mmvq_get_config_rdna2(type, ncols_dst, 0),
            ggml_cuda_mmvq_get_config_rdna3(type, ncols_dst, 0),
            ggml_cuda_mmvq_get_config_rdna3_5(type, ncols_dst, 0),
            ggml_cuda_mmvq_get_config_rdna4(type, ncols_dst, 0),
        };
#else
        const ggml_cuda_mmvq_config configs[] = {
            ggml_cuda_mmvq_get_config_ampere(type, ncols_dst, 0),
            ggml_cuda_mmvq_get_config_pascal_dp4a(type, ncols_dst, 0),
            ggml_cuda_mmvq_get_config_volta(type, ncols_dst, 0),
            ggml_cuda_mmvq_get_config_orin(type, ncols_dst, 0),
            ggml_cuda_mmvq_get_config_gb10(type, ncols_dst, 0),
        };
#endif // defined(GGML_USE_HIP)
        for (size_t i = 0; i < sizeof(configs)/sizeof(configs[0]); ++i) {
            if (configs[i].type != type) {
                return false;
            }
        }
    }
    return true;
}

// The Ampere table is also used for cc < 6.1, MUSA and HGGC. The Pascal DP4A, Volta, Orin and GB10 tables list only
// the rows that differ from Ampere and fall through to it.
static constexpr __host__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config(ggml_type type, int ncols_dst, int variant, int cc) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(cc);
    return ggml_cuda_mmvq_get_config_ampere(type, ncols_dst, variant);
#elif defined(GGML_USE_HIP)
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return ggml_cuda_mmvq_get_config_gcn(type, ncols_dst, variant);
    }
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return ggml_cuda_mmvq_get_config_rdna4(type, ncols_dst, variant);
    }
    if (GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return ggml_cuda_mmvq_get_config_rdna3_5(type, ncols_dst, variant);
    }
    if (GGML_CUDA_CC_IS_RDNA3(cc)) {
        return ggml_cuda_mmvq_get_config_rdna3(type, ncols_dst, variant);
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return ggml_cuda_mmvq_get_config_rdna2(type, ncols_dst, variant);
    }
    return ggml_cuda_mmvq_get_config_rdna1(type, ncols_dst, variant);
#else
    const int arch = ggml_cuda_highest_compiled_arch(cc);
    if (arch == GGML_CUDA_CC_GB10) {
        return ggml_cuda_mmvq_get_config_gb10(type, ncols_dst, variant);
    }
    if (arch == GGML_CUDA_CC_ORIN) {
        return ggml_cuda_mmvq_get_config_orin(type, ncols_dst, variant);
    }
    if (arch >= GGML_CUDA_CC_AMPERE) {
        return ggml_cuda_mmvq_get_config_ampere(type, ncols_dst, variant);
    }
    if (arch >= GGML_CUDA_CC_VOLTA) {
        return ggml_cuda_mmvq_get_config_volta(type, ncols_dst, variant);
    }
    if (arch >= GGML_CUDA_CC_DP4A) {
        return ggml_cuda_mmvq_get_config_pascal_dp4a(type, ncols_dst, variant);
    }
    return ggml_cuda_mmvq_get_config_ampere(type, ncols_dst, variant);
#endif // defined(GGML_USE_MUSA)
}

static constexpr __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config(ggml_type type, int ncols_dst, int variant) {
#if defined(GGML_USE_MUSA)
    return ggml_cuda_mmvq_get_config_ampere(type, ncols_dst, variant);
#elif defined(GGML_USE_HIP)
#if defined(GCN) || defined(CDNA) || defined(__GFX8__) || defined(__GFX9__)
    return ggml_cuda_mmvq_get_config_gcn(type, ncols_dst, variant);
#elif defined(RDNA4)
    return ggml_cuda_mmvq_get_config_rdna4(type, ncols_dst, variant);
#elif defined(RDNA4_M) || defined(RDNA3_5)
    return ggml_cuda_mmvq_get_config_rdna3_5(type, ncols_dst, variant);
#elif defined(RDNA3)
    return ggml_cuda_mmvq_get_config_rdna3(type, ncols_dst, variant);
#elif defined(RDNA2) || defined(__gfx10_3_generic__)
    return ggml_cuda_mmvq_get_config_rdna2(type, ncols_dst, variant);
#else
    return ggml_cuda_mmvq_get_config_rdna1(type, ncols_dst, variant);
#endif // defined(GCN) || defined(CDNA) || defined(__GFX8__) || defined(__GFX9__)
#else
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return ggml_cuda_mmvq_get_config_gb10(type, ncols_dst, variant);
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return ggml_cuda_mmvq_get_config_orin(type, ncols_dst, variant);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    return ggml_cuda_mmvq_get_config_ampere(type, ncols_dst, variant);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    return ggml_cuda_mmvq_get_config_volta(type, ncols_dst, variant);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
    return ggml_cuda_mmvq_get_config_pascal_dp4a(type, ncols_dst, variant);
#else
    return ggml_cuda_mmvq_get_config_ampere(type, ncols_dst, variant);
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_GB10
#endif // defined(GGML_USE_MUSA)
}

// Types for which small_k is slower on older NVIDIA GPUs. MUSA and HGGC skip it for the IQ types as well. This depends
// on the GPU and not on its config table: a newer GPU can run the device code of an older arch, so the tables of the
// older archs have these small_k rows too, and MUSA and HGGC use the Ampere table.
static constexpr __host__ bool ggml_cuda_mmvq_small_k_is_slow(ggml_type type, int cc) {
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
            return GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
            return !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_TURING;
        default:
            return false;
    }
}

// When K is small, increase rows_per_block to match nwarps so each warp has more work to do.
// Trigger when the full thread block covers all K blocks in a single loop iteration.
static inline __host__ int ggml_cuda_mmvq_select_variant_default(ggml_type type, int ncols_dst, int cc, int iters_1warp) {
    const ggml_cuda_mmvq_config v1 = ggml_cuda_mmvq_get_config(type, ncols_dst, 1, cc);
    return v1.small_k && iters_1warp <= v1.nwarps && !ggml_cuda_mmvq_small_k_is_slow(type, cc) ? 1 : 0;
}

static inline __host__ int ggml_cuda_mmvq_select_variant(ggml_type type, int ncols_dst, int cc, int iters_1warp, bool has_ids) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(has_ids);
#elif defined(GGML_USE_HIP)
    GGML_UNUSED(has_ids);
#else
    if (ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return ggml_cuda_mmvq_select_variant_gb10(type, ncols_dst, iters_1warp, has_ids);
    }
#endif // defined(GGML_USE_MUSA)
    return ggml_cuda_mmvq_select_variant_default(type, ncols_dst, cc, iters_1warp);
}

static constexpr __host__ bool ggml_cuda_mmvq_has_config(ggml_type type, int ncols_dst, int variant) {
#if defined(GGML_USE_MUSA)
    return ggml_cuda_mmvq_get_config_ampere(type, ncols_dst, variant).type != GGML_TYPE_COUNT;
#elif defined(GGML_USE_HIP)
    return ggml_cuda_mmvq_get_config_gcn(type, ncols_dst, variant).type     != GGML_TYPE_COUNT ||
           ggml_cuda_mmvq_get_config_rdna1(type, ncols_dst, variant).type   != GGML_TYPE_COUNT ||
           ggml_cuda_mmvq_get_config_rdna2(type, ncols_dst, variant).type   != GGML_TYPE_COUNT ||
           ggml_cuda_mmvq_get_config_rdna3(type, ncols_dst, variant).type   != GGML_TYPE_COUNT ||
           ggml_cuda_mmvq_get_config_rdna3_5(type, ncols_dst, variant).type != GGML_TYPE_COUNT ||
           ggml_cuda_mmvq_get_config_rdna4(type, ncols_dst, variant).type   != GGML_TYPE_COUNT;
#else
#if defined(__CUDA_ARCH_LIST__)
    constexpr int archs[] = { __CUDA_ARCH_LIST__ };
#else
    // the archs of the build are unknown, so check every table; a new CUDA table must be added here
    constexpr int archs[] = {
        GGML_CUDA_CC_DP4A, GGML_CUDA_CC_VOLTA, GGML_CUDA_CC_AMPERE, GGML_CUDA_CC_ORIN, GGML_CUDA_CC_GB10,
    };
#endif // defined(__CUDA_ARCH_LIST__)
    for (size_t i = 0; i < sizeof(archs)/sizeof(archs[0]); ++i) {
        if (ggml_cuda_mmvq_get_config(type, ncols_dst, variant, archs[i]).type != GGML_TYPE_COUNT) {
            return true;
        }
    }
    return false;
#endif // defined(GGML_USE_MUSA)
}
