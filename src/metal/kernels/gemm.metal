struct GemmDesc {
    device const uchar* w;
    device const float* x;
    device float* y;
    device const float* bias;
    device const uint* row_map;
    device const uint* expert_off;
    device const float* mat_scale;
    ulong mat_stride;
    uint rows;
    uint cols;
    uint n_tok;
    uint x_stride;
    uint y_stride;
    uint accumulate;
    float out_scale;
    uint tile0;
    uint row_tiles;
    uint wtype;
    uint x_div;
    uint y_map;
    uint n_mats;
    uint _pad;
};

struct GemmArgs {
    uint n_desc;
    uint _pad[3];
    GemmDesc d[4];
};

constant constexpr uint GM_BM = 64;
constant constexpr uint GM_BN = 64;
constant constexpr uint GM_BK = 32;
constant constexpr uint GM_LD = GM_BK + 4;
constant constexpr uint GM_THREADS = 256;

inline uint gm_blk(uint r, uint k) {
    return ((r >> 3) * (GM_BK / 8) + (k >> 3)) * 64 + (r & 7) * 8 + (k & 7);
}

kernel void k_gemm(constant GemmArgs& a [[buffer(0)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float shared[GM_BM * GM_BN];
    threadgroup half* sa = (threadgroup half*)shared;
    threadgroup half* sb = sa + GM_BM * GM_BK;
    uint di = 0;
    while (di + 1 < a.n_desc && tg >= a.d[di + 1].tile0) ++di;
    constant GemmDesc& d = a.d[di];
    const uint local = tg - d.tile0;
    const uint r0 = (local % d.row_tiles) * GM_BM;
    const uint col_tile = local / d.row_tiles;
    const uint tok_tiles = (d.n_tok + GM_BN - 1) / GM_BN;
    const uint mat = d.n_mats ? col_tile / tok_tiles : 0;
    const uint t0 = (col_tile - mat * tok_tiles) * GM_BN;
    const uint base = d.n_mats ? d.expert_off[mat] : 0;
    const uint n_tok = d.n_mats ? d.expert_off[mat + 1] - base : d.n_tok;
    if (t0 >= n_tok) return;
    device const uchar* wmat = d.w + ulong(mat) * d.mat_stride;

    const bool loads_a = tid < GM_THREADS / 2;
    const uint lid = tid & (GM_THREADS / 2 - 1);
    const uint lr = lid >> 1, lc = lid & 1;
    const bool a_ok = r0 + lr < d.rows;
    device const uchar* wrow = wmat + ulong(min(r0 + lr, d.rows - 1)) * row_bytes(FC_WTYPE, d.cols);
    const uint lt = lid >> 1, lk = (lid & 1) * 16;
    const bool b_ok = t0 + lt < n_tok;
    const uint xi = base + min(t0 + lt, n_tok - 1);
    const uint xr = d.x_div ? d.row_map[xi] / d.x_div : xi;
    device const float4* xrow = (device const float4*)(d.x + ulong(xr) * d.x_stride + lk);
    threadgroup half4* sa_w = (threadgroup half4*)(sa + gm_blk(lr, lc * 16));
    threadgroup half4* sb_w = (threadgroup half4*)(sb + gm_blk(lt, lk));
    threadgroup half4* dst = loads_a ? sa_w : sb_w;
    const bool ok = loads_a ? a_ok : b_ok;

    const uint sr = (sg & 1) * 32, sc = (sg >> 1) * 16;
    simdgroup_float8x8 acc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < d.cols; k0 += GM_BK) {
        float4 v[4];
        if (loads_a) {
            load16(FC_WTYPE, wrow, k0 / 16 + lc, v);
        } else {
            #pragma unroll
            for (uint i = 0; i < 4; ++i) v[i] = xrow[k0 / 4 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) dst[(i >> 1) * 16 + (i & 1)] = ok ? half4(v[i]) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < GM_BK; kk += 8) {
            simdgroup_half8x8 ma[4], mb[2];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], sa + gm_blk(sr + i * 8, kk), 8);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], sb + gm_blk(sc + j * 8, kk), 8, 0, true);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i * 2 + j], ma[i], mb[j], acc[i * 2 + j]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i * 2 + j], shared + (sc + j * 8) * GM_BM + sr + i * 8, GM_BM, 0, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < GM_BM * GM_BN; e += GM_THREADS) {
        const uint t = e / GM_BM, r = e % GM_BM;
        if (t0 + t >= n_tok || r0 + r >= d.rows) continue;
        float v = shared[e];
        if (d.mat_scale) v *= d.mat_scale[mat];
        if (d.bias) v += d.bias[r0 + r];
        if (d.out_scale != 0.0f) v *= d.out_scale;
        const uint yi = base + t0 + t;
        const uint yr = d.y_map ? d.row_map[yi] : yi;
        device float* y = d.y + ulong(yr) * d.y_stride + r0 + r;
        *y = d.accumulate ? *y + v : v;
    }
}
