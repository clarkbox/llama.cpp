// Variants:
//   0: baseline
//   1: small_k (ncols_dst == 1, K fits in one iteration per warp)
//   2: wider block (ncols_dst == 1, no ids, 8 warps to halve K-loop iterations)
static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_gb10(ggml_type type, int ncols_dst, int variant) {
    CASE(GGML_TYPE_Q1_0, 1, 1, 0, 4, 1, false);
    CASE(GGML_TYPE_TQ1_0, 1, 1, 0, 4, 1, false);
    CASE(GGML_TYPE_TQ2_0, 1, 1, 0, 4, 1, false);
    CASE(GGML_TYPE_Q4_0, 1, 1, 2, 8, 1, false);
    CASE(GGML_TYPE_Q4_1, 1, 1, 2, 8, 1, false);
    CASE(GGML_TYPE_Q5_0, 1, 1, 2, 8, 1, false);
    CASE(GGML_TYPE_Q5_1, 1, 1, 2, 8, 1, false);
    CASE(GGML_TYPE_Q8_0, 1, 1, 2, 8, 1, false);
    CASE(GGML_TYPE_Q2_K, 1, 1, 0, 4, 1, false);
    CASE(GGML_TYPE_Q3_K, 1, 1, 0, 4, 1, false);
    CASE(GGML_TYPE_Q4_K, 1, 1, 2, 8, 1, false);
    CASE(GGML_TYPE_Q5_K, 1, 1, 2, 8, 1, false);
    CASE(GGML_TYPE_Q6_K, 1, 1, 2, 8, 1, false);
    CASE(GGML_TYPE_IQ1_S, 1, 1, 0, 4, 1, false);
    CASE(GGML_TYPE_IQ1_M, 1, 1, 0, 4, 1, false);
    CASE(GGML_TYPE_IQ2_S, 1, 1, 0, 4, 2, false);
    CASE(GGML_TYPE_IQ3_S, 1, 1, 0, 4, 2, false);
    CASE(GGML_TYPE_IQ4_NL, 1, 1, 2, 8, 1, false);

    return ggml_cuda_mmvq_get_config_ampere(type, ncols_dst, variant);
}

// Only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
// Returns prefetch distance in loop iterations (0 disables prefetch); q3_K and q6_K keep the distance in blocks they had with vdr 1.
static constexpr __host__ __device__ int ggml_cuda_mmvq_prefetch_dist_gb10(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q6_K:
            return 1;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return 2;
        default:
            return 0;
    }
}

static inline __host__ int ggml_cuda_mmvq_select_variant_gb10(ggml_type type, int ncols_dst, int iters_1warp, bool has_ids) {
    const ggml_cuda_mmvq_config v1 = ggml_cuda_mmvq_get_config_gb10(type, ncols_dst, 1);
    if (v1.small_k && iters_1warp <= v1.nwarps) {
        return 1;
    }

    // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
    const ggml_cuda_mmvq_config v2 = ggml_cuda_mmvq_get_config_gb10(type, ncols_dst, 2);
    if (has_ids || v2.type == GGML_TYPE_COUNT) {
        return 0;
    }

    // Only worth the wider block when it actually retires the K loop in half the trips (observation).
    const ggml_cuda_mmvq_config v0 = ggml_cuda_mmvq_get_config_gb10(type, ncols_dst, 0);
    const int iters      = (iters_1warp + v0.nwarps - 1) / v0.nwarps;
    const int iters_wide = (iters_1warp + v2.nwarps - 1) / v2.nwarps;

    // An odd trip count leaves half the wider block idle for its last iteration, that tail is
    // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
    const int idle = iters_wide * 2 - iters;

    return idle * 8 <= iters_wide * 2 ? 2 : 0;
}
