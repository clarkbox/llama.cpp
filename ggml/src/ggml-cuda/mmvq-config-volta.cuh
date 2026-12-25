static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_volta(ggml_type type, int ncols_dst, int variant) {
    CASE(GGML_TYPE_Q1_0,  1, 1, 0, 4, 1, false);

    CASE(GGML_TYPE_TQ1_0, 1, 1, 0, 2, 4, false);
    CASE(GGML_TYPE_TQ1_0, 1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_TQ2_0, 1, 1, 0, 4, 4, false);

    CASE(GGML_TYPE_Q2_K,  1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q2_K,  1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q3_K,  1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q3_K,  1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q4_K,  1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q4_K,  1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q5_K,  1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q5_K,  1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_Q6_K,  1, 1, 0, 2, 1, false);
    CASE(GGML_TYPE_Q6_K,  1, 1, 1, 2, 2, true);

    CASE(GGML_TYPE_IQ1_S, 1, 1, 0, 4, 1, false);

    CASE(GGML_TYPE_IQ1_M, 1, 1, 0, 4, 1, false);

    return ggml_cuda_mmvq_get_config_ampere(type, ncols_dst, variant);
}
