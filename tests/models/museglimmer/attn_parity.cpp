// tests/models/museglimmer/attn_parity.cpp - the prompt attention against a CPU reference in double over the same fp16
// queries, keys and values: 32 query heads over 2 key/value heads of 128, a sliding-window layer (window 2048, its ring
// of 4128 cells) and a global one, rows that start past the window, the output times sigmoid of the gate. Exits 77
// without a GPU. Cases follow PierpaoloPernici's community port. Then the NVFP4 cache (--kv nvfp4): its write, below,
// and a global layer's prompt and decode attention over it.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

double fp16(float x) { return (double) __half2float(__float2half_rn(x)); }

constexpr int H = 32, KV = 2, HD = mg::kHeadDim;
constexpr int64_t CS = mg::kv_cell_bytes(mg::KvType::F4, KV, HD);   // an NVFP4 cell: 144 bytes

// ---- the NVFP4 cache against the release's recipe (the QAT spec of meta-models/Muse-Glimmer-1.5-30B-NVFP4, kv_cache): E2M1 codes in blocks of 16
// channels of one head of one position, an E4M3 block scale, unit global scale, no rotation; keys after the weightless
// norm, values as projected. Where the spec is silent, kv_fp4.cuh's choice: the scale is the block's largest |value| / 6
// in fp32, clamped to [2^-9, 448] as the spec clamps the weights' block scales, rounded to the nearest E4M3 (ties to even,
// the spec's rtne for weights and activations); each value is divided (fp32) by it, clamped to +-6 and rounded to the
// nearest E2M1 (ties to even); a negative value that rounds to 0 keeps its sign (-0).
double e4m3(int c) { return (c >> 3) ? std::ldexp(1 + (c & 7) / 8.0, (c >> 3) - 7) : std::ldexp(c & 7, -9); }
constexpr double kE2m1[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
double e2m1(int c) { return (c & 8 ? -1 : 1) * kE2m1[c & 7]; }
int nearest(double a, int n, double (*val)(int)) {   // the nearest of n ascending values, ties to the even index
    int b = 0;
    for (int c = 1; c < n; ++c)
        if (std::fabs(val(c) - a) < std::fabs(val(b) - a) || (std::fabs(val(c) - a) == std::fabs(val(b) - a) && !(c & 1))) b = c;
    return b;
}
// Head h's HD values x into their codes and scales in `cell` as the reference writes them; x then the values held.
void quantize(float* x, int h, uint8_t* cell) {
    for (int g = 0; g < HD / 16; ++g) {
        float amax = 0.f;
        for (int i = 0; i < 16; ++i) amax = std::fmax(amax, std::fabs(x[g * 16 + i]));
        const int sb = nearest(std::fmin(std::fmax(amax / 6.0f, 0.001953125f), 448.0f), 0x7f, e4m3);
        cell[KV * HD / 2 + h * HD / 16 + g] = (uint8_t) sb;
        for (int d = g * 16; d < g * 16 + 16; ++d) {
            const float y = std::fmin(std::fmax(x[d] / (float) e4m3(sb), -6.0f), 6.0f);
            const int c = nearest(std::fabs(y), 8, e2m1) | (std::signbit(y) ? 8 : 0);
            uint8_t& b = cell[h * HD / 2 + d / 2];
            b = (uint8_t) (d & 1 ? (b & 0x0f) | (c << 4) : (b & 0xf0) | c);
            x[d] = (float) (e2m1(c) * e4m3(sb));
        }
    }
}

// attn_prep's write of rows at positions 1000, 1002, .. into a global layer's NVFP4 cells (0xAB bytes before): every
// cell byte the reference's, the other cells untouched, a row written alone as in the call of every row. The keys are
// small integers times 2^-e, so their squares' sum is exact in any order and the kernel's norm is the reference's.
void write_case() {
    constexpr int R = 24, CAP = 64;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ex(-4.f, 3.6f);
    std::uniform_int_distribution<int> m(-15, 15), e(0, 4);
    std::vector<float> x((size_t) R * (H + 2 * KV) * HD);   // each row's q, k and v
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < (H + 2 * KV) * HD; j += 16) {   // each block its own magnitude: the scale's floor, saturation
            const float mk = std::ldexp(1.f, -e(rng)), mv = std::pow(10.f, ex(rng));
            for (int i = j; i < j + 16; ++i) x[(size_t) r * (H + 2 * KV) * HD + i] = j < (H + KV) * HD ? (float) m(rng) * mk : nd(rng) * mv;
        }
    const float ties[16] = {6, .25f, .75f, 1.25f, 1.75f, 2.5f, 3.5f, 5, -.25f, -.75f, -1.25f, -1.75f, -2.5f, -3.5f, -5, -.1f};
    for (int i = 0; i < 16; ++i)   // every tie at scale 1 (row 0, head 0); a zero block (row 1, head 1)
        x[(size_t) (H + KV) * HD + i] = ties[i], x[(size_t) (2 * H + 4 * KV) * HD - 16 + i] = 0.f;
    std::vector<int32_t> pos(R);
    for (int r = 0; r < R; ++r) pos[r] = 1000 + 2 * r;
    float *dx, *dqo;
    int32_t* dpos;
    void *dk, *dv;
    ck(cudaMalloc(&dx, x.size() * 4)), ck(cudaMalloc(&dqo, (size_t) R * H * HD * 4)), ck(cudaMalloc(&dpos, R * 4));
    ck(cudaMalloc(&dk, CAP * CS)), ck(cudaMalloc(&dv, CAP * CS));
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice)), ck(cudaMemcpy(dpos, pos.data(), R * 4, cudaMemcpyHostToDevice));
    const auto write = [&](int r0, int n, std::vector<uint8_t>& k, std::vector<uint8_t>& v) {
        ck(cudaMemset(dk, 0xAB, CAP * CS)), ck(cudaMemset(dv, 0xAB, CAP * CS));
        mg::Prep p;
        p.q = dx + (size_t) r0 * (H + 2 * KV) * HD, p.k = p.q + H * HD, p.v = p.k + KV * HD, p.ldq = p.ldk = p.ldv = (H + 2 * KV) * HD;
        p.pos = dpos + r0, p.q_out = dqo, p.sh.n_head = H, p.sh.n_kv = KV, p.kv_type = mg::KvType::F4;
        p.kv.c[0] = {dk, dv, CAP, CS, CS};
        mg::attn_prep(p, n, nullptr);
        k.resize(CAP * CS), v.resize(CAP * CS);
        ck(cudaMemcpy(k.data(), dk, CAP * CS, cudaMemcpyDeviceToHost)), ck(cudaMemcpy(v.data(), dv, CAP * CS, cudaMemcpyDeviceToHost));
    };
    std::vector<uint8_t> gk, gv, k1, v1, want_k(CAP * CS, 0xAB), want_v(CAP * CS, 0xAB);
    write(0, R, gk, gv);
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < KV; ++h) {
            float* k = &x[((size_t) r * (H + 2 * KV) + H + h) * HD];
            float ss = 0.f;
            for (int i = 0; i < HD; ++i) ss += k[i] * k[i];
            const float inv = 1.0f / std::sqrt(ss / HD + 1e-5f);
            for (int i = 0; i < HD; ++i) k[i] *= inv;
            quantize(k, h, &want_k[(size_t) (pos[r] % CAP) * CS]), quantize(k + KV * HD, h, &want_v[(size_t) (pos[r] % CAP) * CS]);
        }
    check(gk == want_k && gv == want_v, "NVFP4 write: every cell byte the reference's, the other cells untouched");
    bool alone = true;
    for (int r = 0; r < R; ++r) {
        write(r, 1, k1, v1);
        const size_t at = (size_t) (pos[r] % CAP) * CS;
        alone &= !std::memcmp(&k1[at], &gk[at], CS) && !std::memcmp(&v1[at], &gv[at], CS);
    }
    check(alone, "NVFP4 write: a row alone gives its cells' bytes in the call of every row");
    cudaFree(dx), cudaFree(dqo), cudaFree(dpos), cudaFree(dk), cudaFree(dv);
}

// One layer: `rows` positions from pos0 over keys [max(0, p - window + 1), p] (window 0: [0, p]), a cache of `cap` cells
// (`kv` F4: the reference's NVFP4 cells, the reference over the values they hold).
void run(const char* name, int window, int64_t cap, int64_t pos0, int rows, double q_std, mg::KvType kv = mg::KvType::F16) {
    constexpr int G = H / KV;
    const int64_t keys = pos0 + rows;
    std::mt19937 rng(1234 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * q_std);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    std::vector<uint8_t> f4(kv == mg::KvType::F4 ? (size_t) cap * 2 * CS : 0);   // the keys' cells, then the values'
    for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys && !f4.empty(); ++p)
        for (int h = 0; h < KV; ++h) {
            quantize(&kf[(size_t) (p * KV + h) * HD], h, &f4[(size_t) (p % cap) * CS]);
            quantize(&vf[(size_t) (p * KV + h) * HD], h, &f4[(size_t) (cap + p % cap) * CS]);
        }
    std::vector<__half> kc((size_t) cap * KV * HD), vc(kc.size());
    for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p)
        for (int i = 0; i < KV * HD; ++i) {
            kc[(size_t) ((p % cap) * KV * HD + i)] = __float2half_rn(kf[(size_t) (p * KV * HD + i)]);
            vc[(size_t) ((p % cap) * KV * HD + i)] = __float2half_rn(vf[(size_t) (p * KV * HD + i)]);
        }
    float *dq, *dg, *dout;
    void *dk, *dv;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    const size_t cb = f4.empty() ? kc.size() * 2 : (size_t) cap * CS;
    ck(cudaMalloc(&dk, cb));
    ck(cudaMalloc(&dv, cb));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, f4.empty() ? (const void*) kc.data() : f4.data(), cb, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, f4.empty() ? (const void*) vc.data() : f4.data() + cb, cb, cudaMemcpyHostToDevice));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap, a.kv_type = kv;
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    std::vector<float> out(q.size()), again(q.size());
    ck(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaMemcpy(again.data(), dout, again.size() * 4, cudaMemcpyDeviceToHost));
    // F4: the decode attention of the last 16 rows as one window (bf16 out), and each row alone: the same bits
    constexpr int D = 16;
    std::vector<uint16_t> dec(kv == mg::KvType::F4 ? (size_t) D * H * HD : 0), one((size_t) H * HD);
    bool alone = true;
    if (!dec.empty()) {
        std::vector<int32_t> pos(2 * D);   // the D rows before the window's, then the window's
        for (int r = 0; r < 2 * D; ++r) pos[r] = (int32_t) (pos0 + rows - 2 * D + r);
        int32_t* dpos;
        float* scr;
        void* act;
        ck(cudaMalloc(&dpos, 2 * D * 4)), ck(cudaMalloc(&scr, mg::attn_scratch_floats(2 * D, H, HD) * 4)), ck(cudaMalloc(&act, dec.size() * 4));
        ck(cudaMemcpy(dpos, pos.data(), 2 * D * 4, cudaMemcpyHostToDevice));
        mg::Attn d;
        d.ld_gate = (int64_t) H * HD, d.sh = a.sh, d.kv_type = kv, d.kv.c[0] = a.kv, d.max_keys = keys, d.scratch = scr, d.act = act;
        d.kv.c[0].cs = d.kv.c[0].vcs = CS;
        const auto decode = [&](int r, int n, uint16_t* to) {   // r: from the window's first row (-D: the rows before it)
            d.q = dq + (size_t) (rows - D + r) * H * HD, d.gate = dg + (size_t) (rows - D + r) * H * HD, d.pos = dpos + D + r;
            mg::attn_decode(d, n, nullptr);
            ck(cudaMemcpy(to, act, (size_t) n * H * HD * 2, cudaMemcpyDeviceToHost));
        };
        decode(0, D, dec.data());
        for (int r = 0; r < D; ++r) decode(r, 1, one.data()), alone &= !std::memcmp(one.data(), &dec[(size_t) r * H * HD], one.size() * 2);
        // a batch of two windows in two segments (the same cells): each row's bits alone
        std::vector<uint16_t> two(2 * dec.size());
        d.kv.c[1] = d.kv.c[0], d.kv.at.n = 2, d.kv.at.row0[0] = 0, d.kv.at.row0[1] = D, d.kv.at.row0[2] = 2 * D;
        decode(-D, 2 * D, two.data());
        d.kv.at.n = 0;
        alone &= !std::memcmp(&two[dec.size()], dec.data(), dec.size() * 2);
        for (int r = 0; r < D; ++r) decode(r - D, 1, one.data()), alone &= !std::memcmp(one.data(), &two[(size_t) r * H * HD], one.size() * 2);
        // and of an 11-row window, then the 16-row one (its segment off a multiple of 4 rows): the same bits
        std::vector<uint16_t> odd((size_t) (11 + D) * H * HD);
        d.kv.at.n = 2, d.kv.at.row0[0] = 0, d.kv.at.row0[1] = 11, d.kv.at.row0[2] = 11 + D;
        decode(-11, 11 + D, odd.data());
        d.kv.at.n = 0;
        alone &= !std::memcmp(odd.data(), &two[(size_t) (D - 11) * H * HD], (size_t) 11 * H * HD * 2) &&
                 !std::memcmp(&odd[(size_t) 11 * H * HD], dec.data(), dec.size() * 2);
        // a tree window (two branches from the window's first row): each row's bits as it gives them alone
        const int32_t w0 = pos[D];
        std::vector<int32_t> tab((size_t) D * mg::kTreeSlots), tpos(D);
        for (int r = 0; r < D; ++r) {
            const int depth = r < D / 2 ? r : r - D / 2 + 1;
            tpos[r] = w0 + depth;
            tab[(size_t) r * mg::kTreeSlots] = w0;
            for (int j = 0; j < mg::kTreeSlots - 1; ++j)
                tab[(size_t) r * mg::kTreeSlots + 1 + j] = w0 + (j > depth ? r : r < D / 2 || j == 0 ? j : D / 2 - 1 + j);
        }
        int32_t* dtab;
        ck(cudaMalloc(&dtab, tab.size() * 4));
        ck(cudaMemcpy(dtab, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dpos + D, tpos.data(), D * 4, cudaMemcpyHostToDevice));
        d.tree = dtab;
        decode(0, D, two.data());
        for (int r = 0; r < D; ++r) {
            d.tree = dtab + (size_t) r * mg::kTreeSlots;
            decode(r, 1, one.data()), alone &= !std::memcmp(one.data(), &two[(size_t) r * H * HD], one.size() * 2);
        }
        d.tree = nullptr;
        cudaFree(dtab);
        cudaFree(dpos), cudaFree(scr), cudaFree(act);
    }
    // the reference on every 7th row (and the last): fp16 q, k, v as the kernel reads them, everything else in double
    double max_err = 0, sum_sq = 0, ref_sq = 0, dec_sq = 0, dref_sq = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; r = r + 7 < rows || r == rows - 1 ? r + 7 : rows - 1) {
        const int64_t p = pos0 + r, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            const float* qr = &q[((size_t) r * H + h) * HD];
            s.assign((size_t) (p - lo + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = lo; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += fp16(qr[i]) * fp16(kf[(size_t) ((j * KV + kh) * HD + i)]);
                s[(size_t) (j - lo)] = d;
                mx = std::max(mx, d);
            }
            double l = 0;
            for (double& x : s) l += (x = std::exp(x - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * fp16(vf[(size_t) ((j * KV + kh) * HD + i)]);
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                sum_sq += e * e, ref_sq += o * o;
                if (r >= rows - D && !dec.empty()) {   // the reference's rows among the decoded
                    const uint32_t b = (uint32_t) dec[at - (size_t) (rows - D) * H * HD] << 16;
                    float y;
                    std::memcpy(&y, &b, 4);
                    dec_sq += (y - o) * (y - o), dref_sq += o * o;
                }
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("%s: max abs error %.3g, relative rms %.3g\n", name, max_err, rel);
    check(rel < 2e-3 && max_err < 2e-2, name);
    check(std::equal(out.begin(), out.end(), again.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits on a second call");
    if (!dec.empty()) {
        std::printf("%s, decode of the last %d rows: relative rms %.3g\n", name, D, std::sqrt(dec_sq / dref_sq));
        check(std::sqrt(dec_sq / dref_sq) < 5e-3 && alone, "decode: the reference's rows; each row alone gives its bits in the window, a batch's and a tree's");
    }
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
}

// Rows past kFewChunks * kLongChunk keys (more chunks a row) over random NVFP4 cells, the 13 global layers' cells of a
// position side by side as the engine keeps them: a window's rows give each row's bits alone; with `bench`, the time of
// one layer's attention of 1 row and of a 16-row window.
void long_case(int64_t keys, bool bench) {
    constexpr int D = 16;
    constexpr int64_t kStride = 13 * 2 * CS;
    std::mt19937 rng(77);
    std::vector<uint8_t> cells((size_t) keys * kStride);
    for (size_t i = 0; i < cells.size(); ++i) cells[i] = (uint8_t) (i % CS >= HD / 2 * KV ? 0x28 + rng() % 0x20 : rng());
    std::vector<float> q((size_t) D * H * HD), gate(q.size());
    std::normal_distribution<float> nd(0.f, 1.f);
    for (float& x : q) x = nd(rng) * 0.03f;   // scores of about unit spread: every chunk weighs in
    for (float& x : gate) x = nd(rng);
    std::vector<int32_t> pos(D);
    for (int r = 0; r < D; ++r) pos[r] = (int32_t) (keys - D + r);
    uint8_t* dc;
    float *dq, *dg, *scr;
    int32_t* dpos;
    void* act;
    ck(cudaMalloc(&dc, cells.size())), ck(cudaMalloc(&dq, q.size() * 4)), ck(cudaMalloc(&dg, q.size() * 4)), ck(cudaMalloc(&dpos, D * 4));
    ck(cudaMalloc(&scr, mg::attn_scratch_floats(D, H, HD) * 4)), ck(cudaMalloc(&act, q.size() * 2));
    ck(cudaMemcpy(dc, cells.data(), cells.size(), cudaMemcpyHostToDevice)), ck(cudaMemcpy(dpos, pos.data(), D * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice)), ck(cudaMemcpy(dg, gate.data(), q.size() * 4, cudaMemcpyHostToDevice));
    mg::Attn d;
    d.ld_gate = (int64_t) H * HD, d.sh.n_head = H, d.sh.n_kv = KV, d.kv_type = mg::KvType::F4, d.max_keys = keys, d.scratch = scr;
    d.kv.c[0] = {dc, dc + CS, keys, kStride, kStride};
    std::vector<uint16_t> win(q.size()), one((size_t) H * HD);
    const auto decode = [&](int r, int n) {
        d.q = dq + (size_t) r * H * HD, d.gate = dg + (size_t) r * H * HD, d.pos = dpos + r, d.act = (uint16_t*) act + (size_t) r * H * HD;
        mg::attn_decode(d, n, nullptr);
    };
    decode(0, D);
    ck(cudaMemcpy(win.data(), act, win.size() * 2, cudaMemcpyDeviceToHost));
    bool alone = true;
    for (int r = 0; r < D; ++r) {
        decode(r, 1);
        ck(cudaMemcpy(one.data(), (uint16_t*) act + (size_t) r * H * HD, one.size() * 2, cudaMemcpyDeviceToHost));
        alone &= !std::memcmp(one.data(), &win[(size_t) r * H * HD], one.size() * 2);
    }
    check(alone, "decode past 64K keys: each row alone gives its bits in the window");
    if (!bench) {   // the window's first and last rows against the double reference over the values the cells hold
        std::vector<float> kv((size_t) 2 * KV * keys * HD);   // [k, v][head][position][dim]
        for (int t = 0; t < 2; ++t)
            for (int h = 0; h < KV; ++h)
                for (int64_t p = 0; p < keys; ++p) {
                    const uint8_t* c = &cells[(size_t) p * kStride + t * CS];
                    for (int i = 0; i < HD; ++i)
                        kv[(((size_t) t * KV + h) * keys + p) * HD + i] =
                            (float) (e2m1(c[h * HD / 2 + i / 2] >> (4 * (i & 1)) & 15) * e4m3(c[KV * HD / 2 + h * HD / 16 + i / 16]));
                }
        double max_err = 0, sum_sq = 0, ref_sq = 0;
        std::vector<double> sc;
        for (const int r : {0, D - 1})
            for (int h = 0; h < H; ++h) {
                const float* qr = &q[((size_t) r * H + h) * HD];
                const float *kh = &kv[(size_t) (h / (H / KV)) * keys * HD], *vh = kh + (size_t) KV * keys * HD;
                const int64_t n = pos[r] + 1;
                sc.assign((size_t) n, 0.0);
                double mx = -1e300, l = 0;
                for (int64_t j = 0; j < n; ++j) {
                    double dot = 0;
                    for (int i = 0; i < HD; ++i) dot += (double) qr[i] * kh[(size_t) j * HD + i];
                    mx = std::max(mx, sc[(size_t) j] = dot);
                }
                for (double& x : sc) l += (x = std::exp(x - mx));
                for (int i = 0; i < HD; ++i) {
                    double o = 0;
                    for (int64_t j = 0; j < n; ++j) o += sc[(size_t) j] * vh[(size_t) j * HD + i];
                    const size_t at = ((size_t) r * H + h) * HD + i;
                    o = o / l / (1.0 + std::exp(-(double) gate[at]));
                    const uint32_t b = (uint32_t) win[at] << 16;
                    float y;
                    std::memcpy(&y, &b, 4);
                    max_err = std::max(max_err, std::fabs(y - o)), sum_sq += (y - o) * (y - o), ref_sq += o * o;
                }
            }
        const double rel = std::sqrt(sum_sq / ref_sq);
        std::printf("decode past 64K keys (%lld keys, rows %d and %d): max abs error %.3g, relative rms %.3g\n", (long long) keys,
                    pos[0], pos[D - 1], max_err, rel);
        check(rel < 5e-3 && max_err < 2e-2, "decode past 64K keys: the reference's rows");
    }
    for (int n = 1; bench && n <= D; n += D - 1) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0), cudaEventCreate(&e1);
        decode(0, n);
        cudaEventRecord(e0);
        for (int i = 0; i < 20; ++i) decode(0, n);
        cudaEventRecord(e1);
        float ms = 0.f;
        ck(cudaEventSynchronize(e1)), cudaEventElapsedTime(&ms, e0, e1);
        std::printf("bench attn_decode NVFP4, %lld keys, %d rows: %.1f us a layer, %.0f GB/s of its K and V\n", (long long) keys, n,
                    ms * 50.f, (double) keys * 2 * CS / (ms * 50.0) / 1e3);
        cudaEventDestroy(e0), cudaEventDestroy(e1);
    }
    cudaFree(dc), cudaFree(dq), cudaFree(dg), cudaFree(dpos), cudaFree(scr), cudaFree(act);
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    run("sliding window 2048, ring of 4128, rows 3000..3299", 2048, 4128, 3000, 300, 0.25);
    run("global, rows 2048..2347 over every key", 0, 2048 + 300, 2048, 300, 0.25);
    run("global, sharp scores, rows 0..199", 0, 200, 0, 200, 0.6);
    write_case();
    run("global over NVFP4 cells, rows 2048..2347", 0, 2048 + 300, 2048, 300, 0.25, mg::KvType::F4);
    const bool bench = argc > 1 && !std::strcmp(argv[1], "--bench");
    long_case(bench ? 262144 : 70000, bench);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
