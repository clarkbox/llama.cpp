// 2 rows per block for 2 or more columns tuned on Radeon RX 6600M (gfx1032).
static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_rdna2(ggml_type type, int ncols_dst, int variant) {
    CASE(GGML_TYPE_Q1_0,    1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_Q1_0,    2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_Q2_0,    1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_Q2_0,    2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_TQ1_0,   1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_TQ1_0,   2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_TQ2_0,   1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_TQ2_0,   2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_Q4_0,    1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_Q4_0,    2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_Q4_1,    1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_Q4_1,    2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_Q5_0,    1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_Q5_0,    2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_Q5_1,    1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_Q5_1,    2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_Q8_0,    1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_Q8_0,    2, 8, 0, 1, 2, false);

// ---------------------------------------------------------------------------------------------

    CASE(GGML_TYPE_Q2_K,    1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_Q2_K,    2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_Q3_K,    1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_Q3_K,    2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_Q4_K,    1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_Q4_K,    2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_Q5_K,    1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_Q5_K,    2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_Q6_K,    1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_Q6_K,    2, 8, 0, 1, 2, false);

// ---------------------------------------------------------------------------------------------

    CASE(GGML_TYPE_IQ1_S,   1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_IQ1_S,   2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_IQ1_M,   1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_IQ1_M,   2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_IQ2_XXS, 1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_IQ2_XXS, 2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_IQ2_XS,  1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_IQ2_XS,  2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_IQ2_S,   1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_IQ2_S,   2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_IQ3_XXS, 1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_IQ3_XXS, 2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_IQ3_S,   1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_IQ3_S,   2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_IQ4_XS,  1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_IQ4_XS,  2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_IQ4_NL,  1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_IQ4_NL,  2, 8, 0, 1, 2, false);

// ---------------------------------------------------------------------------------------------

    CASE(GGML_TYPE_MXFP4,   1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_MXFP4,   2, 8, 0, 1, 2, false);

    CASE(GGML_TYPE_NVFP4,   1, 1, 0, 1, 1, false);
    CASE(GGML_TYPE_NVFP4,   2, 8, 0, 1, 2, false);

    return {/*type =*/ GGML_TYPE_COUNT, /*nwarps =*/ 1, /*rows_per_block =*/ 1, /*small_k =*/ false};
}
