// cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for a single column.
static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_pascal_dp4a(ggml_type type, int ncols_dst, int variant) {
    CASE(GGML_TYPE_Q1_0,    1, 1, 0, 2, 2, false);
    CASE(GGML_TYPE_Q1_0,    1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q2_0,    1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q2_0,    1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_TQ1_0,   1, 1, 0, 2, 2, false);
    CASE(GGML_TYPE_TQ1_0,   1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_TQ2_0,   1, 1, 0, 2, 2, false);
    CASE(GGML_TYPE_TQ2_0,   1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q4_0,    1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q4_0,    1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q4_1,    1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q4_1,    1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q5_0,    1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q5_0,    1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q5_1,    1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q5_1,    1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q8_0,    1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q8_0,    1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q2_K,    1, 1, 0, 2, 2, false);
    CASE(GGML_TYPE_Q2_K,    1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q3_K,    1, 1, 0, 2, 2, false);
    CASE(GGML_TYPE_Q3_K,    1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q4_K,    1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q4_K,    1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q5_K,    1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q5_K,    1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q6_K,    1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q6_K,    1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_IQ1_S,   1, 1, 0, 2, 2, false);
    CASE(GGML_TYPE_IQ1_S,   1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_IQ1_M,   1, 1, 0, 2, 2, false);
    CASE(GGML_TYPE_IQ1_M,   1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_IQ2_XXS, 1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_IQ2_XXS, 1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_IQ2_XS,  1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_IQ2_XS,  1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_IQ2_S,   1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_IQ2_S,   1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_IQ3_XXS, 1, 1, 0, 2, 1, false);

    CASE(GGML_TYPE_IQ3_S,   1, 1, 0, 2, 1, false);

    CASE(GGML_TYPE_IQ4_XS,  1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_IQ4_XS,  1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_IQ4_NL,  1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_IQ4_NL,  1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_MXFP4,   1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_MXFP4,   1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_NVFP4,   1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_NVFP4,   1, 1, 1, 2, 2, true);

    return ggml_cuda_mmvq_get_config_ampere(type, ncols_dst, variant);
}
