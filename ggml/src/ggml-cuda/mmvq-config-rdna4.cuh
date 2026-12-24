// Variants:
//   0: baseline
//   1: short K on MoE (ncols_dst == 1, has_ids, 1 warp)
//   2: short K (ncols_dst == 1, 2 warps)
//   3: short K (ncols_dst == 1, 4 warps)
//
// nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
// Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
// pressure and lookup table contention at higher thread counts.
static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_rdna4(ggml_type type, int ncols_dst, int variant) {
    CASE(GGML_TYPE_Q1_0, 1, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_Q2_0, 1, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_TQ1_0, 1, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_TQ2_0, 1, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_Q4_0, 1, 1, 0, 8, 1, false);
    CASE(GGML_TYPE_Q4_0, 1, 1, 1, 1, 1, false);
    CASE(GGML_TYPE_Q4_0, 1, 1, 2, 2, 1, false);
    CASE(GGML_TYPE_Q4_0, 1, 1, 3, 4, 1, false);
    CASE(GGML_TYPE_Q4_0, 2, 4, 0, 4, 2, false);
    CASE(GGML_TYPE_Q4_0, 5, 8, 0, 2, 2, false);

    CASE(GGML_TYPE_Q4_1, 1, 1, 0, 8, 1, false);
    CASE(GGML_TYPE_Q4_1, 1, 1, 1, 1, 1, false);
    CASE(GGML_TYPE_Q4_1, 1, 1, 2, 2, 1, false);
    CASE(GGML_TYPE_Q4_1, 1, 1, 3, 4, 1, false);
    CASE(GGML_TYPE_Q4_1, 2, 4, 0, 4, 2, false);
    CASE(GGML_TYPE_Q4_1, 5, 8, 0, 2, 2, false);

    CASE(GGML_TYPE_Q5_0, 1, 1, 0, 8, 1, false);
    CASE(GGML_TYPE_Q5_0, 1, 1, 1, 1, 1, false);
    CASE(GGML_TYPE_Q5_0, 1, 1, 2, 2, 1, false);
    CASE(GGML_TYPE_Q5_0, 1, 1, 3, 4, 1, false);
    CASE(GGML_TYPE_Q5_0, 2, 4, 0, 4, 2, false);
    CASE(GGML_TYPE_Q5_0, 5, 8, 0, 2, 2, false);

    CASE(GGML_TYPE_Q5_1, 1, 1, 0, 8, 1, false);
    CASE(GGML_TYPE_Q5_1, 1, 1, 1, 1, 1, false);
    CASE(GGML_TYPE_Q5_1, 1, 1, 2, 2, 1, false);
    CASE(GGML_TYPE_Q5_1, 1, 1, 3, 4, 1, false);
    CASE(GGML_TYPE_Q5_1, 2, 8, 0, 2, 2, false);

    CASE(GGML_TYPE_Q8_0, 1, 1, 0, 8, 1, false);
    CASE(GGML_TYPE_Q8_0, 1, 1, 1, 1, 1, false);
    CASE(GGML_TYPE_Q8_0, 1, 1, 2, 2, 1, false);
    CASE(GGML_TYPE_Q8_0, 1, 1, 3, 4, 1, false);
    CASE(GGML_TYPE_Q8_0, 2, 2, 0, 2, 2, false);
    CASE(GGML_TYPE_Q8_0, 3, 4, 0, 4, 2, false);
    CASE(GGML_TYPE_Q8_0, 5, 8, 0, 2, 2, false);

// ---------------------------------------------------------------------------------------------

    CASE(GGML_TYPE_Q2_K, 1, 1, 0, 8, 1, false);
    CASE(GGML_TYPE_Q2_K, 1, 1, 1, 1, 1, false);
    CASE(GGML_TYPE_Q2_K, 1, 1, 2, 2, 1, false);
    CASE(GGML_TYPE_Q2_K, 1, 1, 3, 4, 1, false);
    CASE(GGML_TYPE_Q2_K, 2, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_Q3_K, 1, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_Q4_K, 1, 1, 0, 8, 1, false);
    CASE(GGML_TYPE_Q4_K, 1, 1, 1, 1, 1, false);
    CASE(GGML_TYPE_Q4_K, 1, 1, 2, 2, 1, false);
    CASE(GGML_TYPE_Q4_K, 1, 1, 3, 4, 1, false);
    CASE(GGML_TYPE_Q4_K, 2, 2, 0, 2, 2, false);
    CASE(GGML_TYPE_Q4_K, 3, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_Q5_K, 1, 1, 0, 8, 1, false);
    CASE(GGML_TYPE_Q5_K, 1, 1, 1, 1, 1, false);
    CASE(GGML_TYPE_Q5_K, 1, 1, 2, 2, 1, false);
    CASE(GGML_TYPE_Q5_K, 1, 1, 3, 4, 1, false);
    CASE(GGML_TYPE_Q5_K, 2, 2, 0, 2, 2, false);
    CASE(GGML_TYPE_Q5_K, 3, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_Q6_K, 1, 1, 0, 8, 1, false);
    CASE(GGML_TYPE_Q6_K, 1, 1, 1, 1, 1, false);
    CASE(GGML_TYPE_Q6_K, 1, 1, 2, 2, 1, false);
    CASE(GGML_TYPE_Q6_K, 1, 1, 3, 4, 1, false);
    CASE(GGML_TYPE_Q6_K, 2, 4, 0, 4, 2, false);
    CASE(GGML_TYPE_Q6_K, 5, 8, 0, 1, 1, false);

// ---------------------------------------------------------------------------------------------

    CASE(GGML_TYPE_IQ1_S, 1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_IQ1_S, 2, 4, 0, 4, 2, false);
    CASE(GGML_TYPE_IQ1_S, 5, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_IQ1_M, 1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_IQ1_M, 2, 3, 0, 4, 2, false);
    CASE(GGML_TYPE_IQ1_M, 4, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_IQ2_XXS, 1, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_IQ2_XS, 1, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_IQ2_S, 1, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_IQ3_XXS, 1, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_IQ3_S, 1, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_IQ4_XS, 1, 1, 0, 8, 1, false);
    CASE(GGML_TYPE_IQ4_XS, 1, 1, 1, 1, 1, false);
    CASE(GGML_TYPE_IQ4_XS, 1, 1, 2, 2, 1, false);
    CASE(GGML_TYPE_IQ4_XS, 1, 1, 3, 4, 1, false);
    CASE(GGML_TYPE_IQ4_XS, 2, 3, 0, 4, 2, false);
    CASE(GGML_TYPE_IQ4_XS, 4, 8, 0, 1, 1, false);

    CASE(GGML_TYPE_IQ4_NL, 1, 1, 0, 8, 1, false);
    CASE(GGML_TYPE_IQ4_NL, 1, 1, 1, 1, 1, false);
    CASE(GGML_TYPE_IQ4_NL, 1, 1, 2, 2, 1, false);
    CASE(GGML_TYPE_IQ4_NL, 1, 1, 3, 4, 1, false);
    CASE(GGML_TYPE_IQ4_NL, 2, 4, 0, 4, 2, false);
    CASE(GGML_TYPE_IQ4_NL, 5, 8, 0, 2, 2, false);

// ---------------------------------------------------------------------------------------------

    CASE(GGML_TYPE_MXFP4, 1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_MXFP4, 2, 4, 0, 4, 2, false);
    CASE(GGML_TYPE_MXFP4, 5, 8, 0, 2, 2, false);

    CASE(GGML_TYPE_NVFP4, 1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_NVFP4, 2, 3, 0, 4, 2, false);
    CASE(GGML_TYPE_NVFP4, 4, 8, 0, 1, 1, false);

    return {GGML_TYPE_COUNT, 1, 1, false};
}

static inline __host__ int ggml_cuda_mmvq_select_variant_rdna4(ggml_type type, int ncols_dst, int iters_1warp, int nrows_x, bool has_ids) {
    const ggml_cuda_mmvq_config v1 = ggml_cuda_mmvq_get_config_rdna4(type, ncols_dst, 1);
    if (v1.type == GGML_TYPE_COUNT) {
        return 0;
    }
    // Dense grids stay at 2+ warps to keep CU occupancy up, while MoE grids have enough blocks across active experts for 1 warp to win on short K.
    if (iters_1warp <= v1.nwarps && has_ids) {
        return 1;
    }
    // On the R9700 a launch of 2048 warps in total is about 10 us slower. Without ids, 2 and 4 warps need
    // nwarps * nrows_x >= 4096, which keeps them clear of it.
    const ggml_cuda_mmvq_config v2 = ggml_cuda_mmvq_get_config_rdna4(type, ncols_dst, 2);
    if (v2.type != GGML_TYPE_COUNT && iters_1warp <= v2.nwarps && (has_ids || v2.nwarps * nrows_x >= 4096)) {
        return 2;
    }
    const ggml_cuda_mmvq_config v3 = ggml_cuda_mmvq_get_config_rdna4(type, ncols_dst, 3);
    if (v3.type != GGML_TYPE_COUNT && iters_1warp <= v3.nwarps && (has_ids || v3.nwarps * nrows_x >= 4096)) {
        return 3;
    }
    return 0;
}
