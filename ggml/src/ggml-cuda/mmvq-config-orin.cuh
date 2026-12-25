// One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
// Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_orin(ggml_type type, int ncols_dst, int variant) {
    CASE(GGML_TYPE_Q4_0,   1, 1, 0, 4, 4, false);

    CASE(GGML_TYPE_Q4_1,   1, 1, 0, 4, 4, false);

    CASE(GGML_TYPE_Q5_0,   1, 1, 0, 4, 4, false);

    CASE(GGML_TYPE_Q5_1,   1, 1, 0, 4, 4, false);

    CASE(GGML_TYPE_Q8_0,   1, 1, 0, 4, 4, false);

    CASE(GGML_TYPE_Q4_K,   1, 1, 0, 4, 4, false);

    CASE(GGML_TYPE_Q5_K,   1, 1, 0, 4, 4, false);

    CASE(GGML_TYPE_Q6_K,   1, 1, 0, 4, 4, false);

    CASE(GGML_TYPE_IQ4_NL, 1, 1, 0, 4, 4, false);

    return ggml_cuda_mmvq_get_config_ampere(type, ncols_dst, variant);
}
