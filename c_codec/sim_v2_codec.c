#include "sim_v2_codec.h"

#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define TV2_MAX_RANS_SYMS (TV2_MAX_SEQ_LEN + TV2_MAX_K)
#define TV2_MAX_RANS_BUF  1024

/* ---- Little-endian load/store ---- */
static void put_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}
static void put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}
static uint16_t get_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static uint32_t get_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
static double clampd(double v, double lo, double hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

/* Python 3 round(): round half to even */
static long long round_even(double x) {
    double f = floor(x);
    double diff = x - f;
    if (diff < 0.5) return (long long)f;
    if (diff > 0.5) return (long long)f + 1;
    long long fi = (long long)f;
    return (fi % 2 == 0) ? fi : fi + 1;
}

/* ---- Exact IEEE 754 binary16 <-> binary32 (round-to-nearest-even) ---- */
static uint16_t f32_to_f16(float value) {
    uint32_t x;
    memcpy(&x, &value, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = 1u << (shift - 1);
        uint32_t rounded = (mant + half - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | rounded);
    }
    if (exp >= 31) {
        if (exp == 143 && mant != 0) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded & 0x00800000u) {
        rounded = 0;
        exp += 1;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;

    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

/* ---- Bit writer/reader (MSB-first, matches Python _BitWriter/_BitReader) ---- */
typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t pos;
    uint32_t acc;
    int nbits;
} tv2_bw_t;

static int bw_write(tv2_bw_t *bw, uint32_t value, int nbits) {
    uint32_t mask = (1u << nbits) - 1u;
    bw->acc = (bw->acc << nbits) | (value & mask);
    bw->nbits += nbits;
    while (bw->nbits >= 8) {
        bw->nbits -= 8;
        if (bw->pos >= bw->cap) return -1;
        bw->buf[bw->pos++] = (uint8_t)((bw->acc >> bw->nbits) & 0xFFu);
        bw->acc &= (1u << bw->nbits) - 1u;
    }
    return 0;
}

static int bw_finish(tv2_bw_t *bw) {
    if (bw->nbits > 0) {
        if (bw->pos >= bw->cap) return -1;
        bw->buf[bw->pos++] = (uint8_t)((bw->acc << (8 - bw->nbits)) & 0xFFu);
        bw->acc = 0;
        bw->nbits = 0;
    }
    return (int)bw->pos;
}

typedef struct {
    const uint8_t *buf;
    size_t len;
    size_t pos;
    uint32_t acc;
    int nbits;
} tv2_br_t;

static uint32_t br_read(tv2_br_t *br, int nbits) {
    while (br->nbits < nbits) {
        uint8_t b = (br->pos < br->len) ? br->buf[br->pos++] : 0;
        br->acc = (br->acc << 8) | b;
        br->nbits += 8;
    }
    br->nbits -= nbits;
    uint32_t val = (br->acc >> br->nbits) & ((1u << nbits) - 1u);
    br->acc &= (1u << br->nbits) - 1u;
    return val;
}

/* ---- Band specification matching Python _default_bands & _slice_bands ---- */
typedef struct {
    int start;
    int end_excl;
    int nbits;
} tv2_band_t;

static int get_default_bands(int k, tv2_band_t out[TV2_MAX_BANDS]) {
    int ends[3];
    int bits[3];
    int nb = 0;
    if (k <= 7) {
        ends[0] = k; bits[0] = 8; nb = 1;
    } else if (k <= 17) {
        ends[0] = 6; bits[0] = 8;
        ends[1] = k; bits[1] = 5;
        nb = 2;
    } else {
        ends[0] = 8;  bits[0] = 8;
        ends[1] = 24; bits[1] = 5;
        ends[2] = k;  bits[2] = 3;
        nb = 3;
    }
    int start = 1;
    int count = 0;
    for (int i = 0; i < nb; i++) {
        if (start >= k) break;
        int end_excl = (ends[i] + 1 < k) ? (ends[i] + 1) : k;
        if (end_excl > start) {
            out[count].start = start;
            out[count].end_excl = end_excl;
            out[count].nbits = bits[i];
            count++;
            start = end_excl;
        }
    }
    if (start < k) {
        out[count].start = start;
        out[count].end_excl = k;
        out[count].nbits = bits[nb - 1];
        count++;
    }
    return count;
}

static const tv2_rans_table_t *get_dct_table(const tv2_model_t *m, int nbits) {
    if (nbits == 8) return &m->tab_dct_8b;
    if (nbits == 5) return &m->tab_dct_5b;
    return &m->tab_dct_3b;
}

/* ---- Direct orthonormal DCT-II / IDCT-II (0 B table RAM) ---- */
static void dct_top_k(const float *x, int n, int k, double *coeffs) {
    double scale_ac = sqrt(2.0 / (double)n);
    double scale_dc = sqrt(1.0 / (double)n);
    for (int m = 0; m < k; m++) {
        double sum = 0.0;
        double f = M_PI * (double)m / (double)n;
        for (int i = 0; i < n; i++) {
            sum += (double)x[i] * cos(f * ((double)i + 0.5));
        }
        coeffs[m] = sum * ((m == 0) ? scale_dc : scale_ac);
    }
}

static void idct_from_k(const double *coeffs, int k, int n, float *out) {
    double scale_ac = sqrt(2.0 / (double)n);
    double dc_val = coeffs[0] * sqrt(1.0 / (double)n);
    for (int i = 0; i < n; i++) {
        double sum = dc_val;
        double t = (double)i + 0.5;
        for (int m = 1; m < k; m++) {
            sum += coeffs[m] * scale_ac * cos(M_PI * (double)m * t / (double)n);
        }
        out[i] = (float)sum;
    }
}

static void quantize_speed_banded(
    const float *x,
    int seq_len,
    int k,
    const tv2_band_t *bands,
    int n_bands,
    uint16_t *dc_f16_out,
    uint16_t *scales_f16_out,
    uint16_t *syms_out,
    int *n_syms_out
) {
    double coeffs[TV2_MAX_K] = {0};
    dct_top_k(x, seq_len, k, coeffs);
    *dc_f16_out = f32_to_f16((float)(coeffs[0] / sqrt((double)seq_len)));

    int pos = 0;
    for (int b = 0; b < n_bands; b++) {
        int q_max = (1 << (bands[b].nbits - 1)) - 1;
        double max_abs = 0.0;
        for (int j = bands[b].start; j < bands[b].end_excl; j++) {
            double a = fabs(coeffs[j]);
            if (a > max_abs) max_abs = a;
        }
        float sc_raw = (max_abs > 1e-8 && q_max > 0) ? (float)(max_abs / (double)q_max) : 1.0f;
        uint16_t sc16 = f32_to_f16(sc_raw);
        float sc = f16_to_f32(sc16);
        if (sc == 0.0f) {
            sc = 1.0f;
            sc16 = f32_to_f16(1.0f);
        }
        scales_f16_out[b] = sc16;
        for (int j = bands[b].start; j < bands[b].end_excl; j++) {
            long long q = round_even(coeffs[j] / (double)sc);
            if (q < -q_max) q = -q_max;
            if (q > q_max) q = q_max;
            syms_out[pos++] = (uint16_t)(q + q_max);
        }
    }
    *n_syms_out = pos;
}

static void reconstruct_speed_exact(
    uint16_t dc_f16,
    const uint16_t *scales_f16,
    int n_bands,
    const tv2_band_t *bands,
    const uint16_t *syms,
    int seq_len,
    int k,
    float *out
) {
    double coeffs[TV2_MAX_K];
    coeffs[0] = (double)f16_to_f32(dc_f16) * sqrt((double)seq_len);
    int pos = 0;
    for (int b = 0; b < n_bands; b++) {
        int q_max = (1 << (bands[b].nbits - 1)) - 1;
        double sc = (double)f16_to_f32(scales_f16[b]);
        for (int j = bands[b].start; j < bands[b].end_excl; j++) {
            coeffs[j] = (double)((int)syms[pos++] - q_max) * sc;
        }
    }
    idct_from_k(coeffs, k, seq_len, out);
    for (int i = 0; i < seq_len; i++) {
        out[i] = clampf(out[i], 0.0f, 400.0f);
    }
}

/* ---- rANS encoder & zero-LUT binary-search decoder ---- */
static uint16_t rans_find_sym(const tv2_rans_table_t *tab, uint32_t slot) {
    uint32_t lo = 0;
    uint32_t hi = tab->n_syms;
    while (lo + 1u < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (tab->cum[mid] <= slot) lo = mid;
        else hi = mid;
    }
    return (uint16_t)lo;
}

static int rans_encode_seq(
    const uint16_t *syms,
    const tv2_rans_table_t *const *tabs,
    int n,
    uint8_t *out,
    size_t out_cap
) {
    if (out_cap < 4) return -1;
    uint32_t state = TV2_RANS_BYTE_L;
    uint8_t tmp[TV2_MAX_RANS_BUF];
    size_t emitted = 0;

    for (int i = n - 1; i >= 0; i--) {
        uint16_t s = syms[i];
        const tv2_rans_table_t *t = tabs[i];
        uint32_t f = t->freq[s];
        uint32_t c = t->cum[s];
        uint32_t x_max = ((TV2_RANS_BYTE_L >> TV2_SCALE_BITS) << 8) * f;
        while (state >= x_max) {
            if (emitted >= sizeof(tmp)) return -1;
            tmp[emitted++] = (uint8_t)(state & 0xFFu);
            state >>= 8;
        }
        state = (state / f) * TV2_SCALE_TOTAL + (state % f) + c;
    }

    if (4 + emitted > out_cap) return -1;
    put_u32(out, state);
    for (size_t i = 0; i < emitted; i++) {
        out[4 + i] = tmp[emitted - 1 - i];
    }
    return (int)(4 + emitted);
}

static uint16_t rans_decode_step(
    uint32_t *state,
    size_t *pos,
    const uint8_t *data,
    size_t data_len,
    const tv2_rans_table_t *tab
) {
    uint32_t slot = (*state) & (TV2_SCALE_TOTAL - 1u);
    uint16_t sym = rans_find_sym(tab, slot);
    uint32_t f = tab->freq[sym];
    uint32_t c = tab->cum[sym];
    *state = f * ((*state) >> TV2_SCALE_BITS) + (slot - c);
    while (*state < TV2_RANS_BYTE_L && *pos < data_len) {
        *state = ((*state) << 8) | data[(*pos)++];
    }
    return sym;
}

/* ---- Exact 3-State mask + n-bit partial pedal packer ---- */
static int pack_3state(const float *vals_0_100, int seq_len, int nbits, uint8_t *out, size_t cap) {
    uint8_t states[TV2_MAX_SEQ_LEN];
    uint8_t chg_idx[TV2_MAX_SEQ_LEN];
    uint8_t chg_val[TV2_MAX_SEQ_LEN];
    int n_chg = 0;

    for (int i = 0; i < seq_len; i++) {
        float t = clampf(vals_0_100[i], 0.0f, 100.0f);
        uint8_t st = (t <= 0.5f) ? 0u : ((t >= 99.5f) ? 2u : 1u);
        states[i] = st;
        if (i > 0 && st != states[i - 1]) {
            chg_idx[n_chg] = (uint8_t)i;
            chg_val[n_chg] = st;
            n_chg++;
        }
    }

    int n_val_bytes = (n_chg + 3) / 4;
    if ((size_t)(2 + n_chg + n_val_bytes) > cap) return -1;
    out[0] = states[0];
    out[1] = (uint8_t)n_chg;
    memcpy(out + 2, chg_idx, (size_t)n_chg);
    memset(out + 2 + n_chg, 0, (size_t)n_val_bytes);
    for (int i = 0; i < n_chg; i++) {
        out[2 + n_chg + (i / 4)] |= (uint8_t)((chg_val[i] & 0x03u) << (2 * (i % 4)));
    }
    size_t off = (size_t)(2 + n_chg + n_val_bytes);

    int levels = (1 << nbits) - 1;
    tv2_bw_t bw = { out + off, cap - off, 0, 0, 0 };
    int n_p = 0;
    for (int i = 0; i < seq_len; i++) {
        if (states[i] == 1u) {
            float t = clampf(vals_0_100[i], 0.0f, 100.0f);
            long long q = round_even((double)t / 100.0 * (double)levels);
            if (q < 0) q = 0;
            if (q > levels) q = levels;
            if (bw_write(&bw, (uint32_t)q, nbits) < 0) return -1;
            n_p++;
        }
    }
    if (n_p > 0) {
        int written = bw_finish(&bw);
        if (written < 0) return -1;
        off += (size_t)written;
    }
    return (int)off;
}

static int unpack_3state(const uint8_t *in, size_t in_len, size_t *off, int seq_len, int nbits, float *out) {
    if (*off + 2 > in_len) return -1;
    uint8_t cur = in[*off];
    uint8_t n_chg = in[*off + 1];
    *off += 2;
    int n_val_bytes = (n_chg + 3) / 4;
    if (*off + n_chg + n_val_bytes > in_len) return -1;
    const uint8_t *chg_idx = in + *off;
    *off += n_chg;
    const uint8_t *packed_vals = in + *off;
    *off += (size_t)n_val_bytes;

    uint8_t states[TV2_MAX_SEQ_LEN];
    int prev = 0;
    for (int i = 0; i < n_chg; i++) {
        int idx = chg_idx[i];
        if (idx > seq_len) return -1;
        memset(states + prev, cur, (size_t)(idx - prev));
        cur = (uint8_t)((packed_vals[i / 4] >> (2 * (i % 4))) & 0x03u);
        prev = idx;
    }
    memset(states + prev, cur, (size_t)(seq_len - prev));

    int n_p = 0;
    for (int i = 0; i < seq_len; i++) {
        if (states[i] == 0u) out[i] = 0.0f;
        else if (states[i] == 2u) out[i] = 100.0f;
        else n_p++;
    }
    if (n_p > 0) {
        size_t n_raw = (size_t)((n_p * nbits + 7) / 8);
        if (*off + n_raw > in_len) return -1;
        tv2_br_t br = { in + *off, n_raw, 0, 0, 0 };
        *off += n_raw;
        float inv = 100.0f / (float)((1 << nbits) - 1);
        for (int i = 0; i < seq_len; i++) {
            if (states[i] == 1u) {
                out[i] = clampf((float)br_read(&br, nbits) * inv, 0.0f, 100.0f);
            }
        }
    }
    return 0;
}

/* ---- Exact uint8 change-point event coding for nGear ---- */
static int pack_int_events(const float *gear, int seq_len, uint8_t *out, size_t cap) {
    uint8_t g[TV2_MAX_SEQ_LEN];
    uint8_t idx[TV2_MAX_SEQ_LEN];
    uint8_t val[TV2_MAX_SEQ_LEN];
    int n_chg = 0;

    for (int i = 0; i < seq_len; i++) {
        long long gi = round_even((double)gear[i]);
        if (gi < 0) gi = 0;
        if (gi > 255) gi = 255;
        g[i] = (uint8_t)gi;
        if (i > 0 && g[i] != g[i - 1]) {
            idx[n_chg] = (uint8_t)i;
            val[n_chg] = g[i];
            n_chg++;
        }
    }
    if ((size_t)(2 + 2 * n_chg) > cap) return -1;
    out[0] = g[0];
    out[1] = (uint8_t)n_chg;
    memcpy(out + 2, idx, (size_t)n_chg);
    memcpy(out + 2 + n_chg, val, (size_t)n_chg);
    return 2 + 2 * n_chg;
}

static int unpack_int_events(const uint8_t *in, size_t in_len, size_t *off, int seq_len, float *out) {
    if (*off + 2 > in_len) return -1;
    uint8_t cur = in[*off];
    uint8_t n_chg = in[*off + 1];
    *off += 2;
    if (*off + 2 * n_chg > in_len) return -1;
    const uint8_t *idx = in + *off;
    const uint8_t *val = in + *off + n_chg;
    *off += 2 * (size_t)n_chg;

    int prev = 0;
    for (int i = 0; i < n_chg; i++) {
        int pos = idx[i];
        if (pos > seq_len) return -1;
        for (int j = prev; j < pos; j++) out[j] = (float)cur;
        cur = val[i];
        prev = pos;
    }
    for (int j = prev; j < seq_len; j++) out[j] = (float)cur;
    return 0;
}

/* ---- GR-Delta1 causal predictor & context ---- */
static double gr_predict_and_ctx(
    const tv2_model_t *m,
    int g,
    int g_prev,
    double d_spd,
    double prev,
    double prev2,
    int *ctx_out
) {
    if (g >= 0 && g < TV2_MAX_GEARS && m->gear_valid[g]) {
        if (g == g_prev) {
            *ctx_out = (fabs(prev - prev2) < TV2_RPM_GR_ACCEL_TH) ? 0 : 1;
            return prev + m->gear_ratio[g] * d_spd;
        }
        *ctx_out = 3;
        return prev;
    }
    *ctx_out = 2;
    return prev;
}

int tv2_encode(
    const tv2_model_t *m,
    const float *speed,
    const float *rpm,
    const float *throttle,
    const float *brake,
    const float *gear,
    uint8_t *out,
    size_t out_cap
) {
    int L = m->seq_len;
    if (L < 2 || L > TV2_MAX_SEQ_LEN || m->k_speed < 1 || m->k_speed > TV2_MAX_K || out_cap < 16) return -1;
    if ((m->rpm_flags & TV2_FLAG_MODE_MASK) == 0) return -1; /* GR-D1 / D1 modes supported in C port */

    tv2_band_t bands_s[TV2_MAX_BANDS];
    int n_bands_s = get_default_bands(m->k_speed, bands_s);
    uint16_t dc_s16 = 0;
    uint16_t sc_s16[TV2_MAX_BANDS];
    uint16_t syms[TV2_MAX_RANS_SYMS];
    const tv2_rans_table_t *tabs[TV2_MAX_RANS_SYMS];
    int n_spd_syms = 0;

    quantize_speed_banded(speed, L, m->k_speed, bands_s, n_bands_s, &dc_s16, sc_s16, syms, &n_spd_syms);
    int sp = 0;
    for (int b = 0; b < n_bands_s; b++) {
        const tv2_rans_table_t *t = get_dct_table(m, bands_s[b].nbits);
        for (int j = bands_s[b].start; j < bands_s[b].end_excl; j++) {
            tabs[sp++] = t;
        }
    }

    int use_gr = (m->rpm_flags & TV2_FLAG_MODE_MASK) == TV2_FLAG_RPM_GR_D1;
    uint16_t esc[TV2_MAX_SEQ_LEN];
    int n_esc = 0;
    long long r0_ll = round_even((double)rpm[0]);
    if (r0_ll < 0) r0_ll = 0;
    if (r0_ll > 65535) r0_ll = 65535;
    uint16_t r0 = (uint16_t)r0_ll;
    double prev = clampd((double)r0, TV2_RPM_MIN, TV2_RPM_MAX);
    double prev2 = prev;
    int total_syms = n_spd_syms;
    int q_step = m->rpm_q_step;

    if (use_gr) {
        float speed_dec[TV2_MAX_SEQ_LEN];
        reconstruct_speed_exact(dc_s16, sc_s16, n_bands_s, bands_s, syms, L, m->k_speed, speed_dec);
        long long spd_c[TV2_MAX_SEQ_LEN];
        for (int i = 0; i < L; i++) spd_c[i] = round_even((double)speed_dec[i] * 100.0);
        for (int i = 1; i < L; i++) {
            int g = (int)round_even((double)gear[i]);
            int gp = (int)round_even((double)gear[i - 1]);
            int ctx = 0;
            double pred = gr_predict_and_ctx(m, g, gp, (double)(spd_c[i] - spd_c[i - 1]) * 0.01, prev, prev2, &ctx);
            long long pred_i = round_even(pred);
            double val = (double)rpm[i];
            long long k = round_even((val - (double)pred_i) / (double)q_step);
            double cur;
            if (k >= -TV2_RPM_GR_MAX_SYM && k <= TV2_RPM_GR_MAX_SYM) {
                syms[total_syms] = (uint16_t)(k + TV2_RPM_GR_MAX_SYM);
                cur = clampd((double)(pred_i + k * q_step), TV2_RPM_MIN, TV2_RPM_MAX);
            } else {
                syms[total_syms] = TV2_RPM_GR_ESC_SYM;
                long long ev = round_even(val);
                if (ev < 0) ev = 0;
                if (ev > 65535) ev = 65535;
                esc[n_esc++] = (uint16_t)ev;
                cur = clampd((double)ev, TV2_RPM_MIN, TV2_RPM_MAX);
            }
            tabs[total_syms] = &m->tab_gr[ctx];
            total_syms++;
            prev2 = prev;
            prev = cur;
        }
    } else {
        for (int i = 1; i < L; i++) {
            double val = (double)rpm[i];
            long long k = round_even((val - prev) / (double)q_step);
            double cur;
            if (k >= -TV2_RPM_D1_MAX_SYM && k <= TV2_RPM_D1_MAX_SYM) {
                syms[total_syms] = (uint16_t)(k + TV2_RPM_D1_MAX_SYM);
                cur = clampd(prev + (double)(k * q_step), TV2_RPM_MIN, TV2_RPM_MAX);
            } else {
                syms[total_syms] = TV2_RPM_D1_ESC_SYM;
                long long ev = round_even(val);
                if (ev < 0) ev = 0;
                if (ev > 65535) ev = 65535;
                esc[n_esc++] = (uint16_t)ev;
                cur = clampd((double)ev, TV2_RPM_MIN, TV2_RPM_MAX);
            }
            tabs[total_syms] = &m->tab_d1;
            total_syms++;
            prev = cur;
        }
    }

    uint8_t rans_buf[TV2_MAX_RANS_BUF];
    int rans_len = rans_encode_seq(syms, tabs, total_syms, rans_buf, sizeof(rans_buf));
    if (rans_len < 0) return -1;

    /* Header (6 B) */
    size_t off = 0;
    put_u16(out + off, (uint16_t)L); off += 2;
    out[off++] = m->k_speed;
    out[off++] = m->rpm_q_step;
    out[off++] = (uint8_t)(((m->throttle_bits & 0x0Fu) << 4) | (m->brake_bits & 0x0Fu));
    out[off++] = (uint8_t)(use_gr ? TV2_FLAG_RPM_GR_D1 : TV2_FLAG_RPM_D1);

    /* Speed meta + r0 */
    if (off + 3 + 2 * (size_t)n_bands_s + 2 > out_cap) return -1;
    put_u16(out + off, dc_s16); off += 2;
    out[off++] = (uint8_t)n_bands_s;
    for (int b = 0; b < n_bands_s; b++) {
        put_u16(out + off, sc_s16[b]); off += 2;
    }
    put_u16(out + off, r0); off += 2;

    /* GR-Delta1 places lossless nGear BEFORE rans_block for causal context */
    if (use_gr) {
        int gl = pack_int_events(gear, L, out + off, out_cap - off);
        if (gl < 0) return -1;
        off += (size_t)gl;
    }

    /* rANS block + escapes */
    if (off + 2 + (size_t)rans_len + 2 * (size_t)n_esc > out_cap) return -1;
    put_u16(out + off, (uint16_t)rans_len); off += 2;
    memcpy(out + off, rans_buf, (size_t)rans_len); off += (size_t)rans_len;
    for (int i = 0; i < n_esc; i++) {
        put_u16(out + off, esc[i]); off += 2;
    }

    /* 3-State pedals (Brake scaled 0..1 -> 0..100) */
    int tl = pack_3state(throttle, L, m->throttle_bits, out + off, out_cap - off);
    if (tl < 0) return -1;
    off += (size_t)tl;

    float brk100[TV2_MAX_SEQ_LEN];
    for (int i = 0; i < L; i++) brk100[i] = brake[i] * 100.0f;
    int bl = pack_3state(brk100, L, m->brake_bits, out + off, out_cap - off);
    if (bl < 0) return -1;
    off += (size_t)bl;

    if (!use_gr) {
        int gl = pack_int_events(gear, L, out + off, out_cap - off);
        if (gl < 0) return -1;
        off += (size_t)gl;
    }
    return (int)off;
}

int tv2_decode(
    const tv2_model_t *m,
    const uint8_t *in,
    size_t in_len,
    float *speed,
    float *rpm,
    float *throttle,
    float *brake,
    float *gear,
    uint16_t *out_seq_len
) {
    if (in_len < 12) return -1;
    uint16_t L = get_u16(in);
    uint8_t k_s = in[2];
    uint8_t q_step = in[3];
    uint8_t t_bits = (uint8_t)((in[4] >> 4) & 0x0Fu);
    uint8_t b_bits = (uint8_t)(in[4] & 0x0Fu);
    uint8_t mode_flag = (uint8_t)(in[5] & TV2_FLAG_MODE_MASK);
    int use_gr = (mode_flag == TV2_FLAG_RPM_GR_D1);
    int use_d1 = (mode_flag == TV2_FLAG_RPM_D1);
    if ((!use_gr && !use_d1) || L < 2 || L > TV2_MAX_SEQ_LEN) return -2;

    size_t off = 6;
    if (off + 3 > in_len) return -3;
    uint16_t dc_s16 = get_u16(in + off); off += 2;
    int n_bands_s = in[off++];
    if (n_bands_s > TV2_MAX_BANDS || off + 2 * (size_t)n_bands_s + 2 > in_len) return -4;
    uint16_t sc_s16[TV2_MAX_BANDS];
    for (int b = 0; b < n_bands_s; b++) {
        sc_s16[b] = get_u16(in + off); off += 2;
    }
    uint16_t r0 = get_u16(in + off); off += 2;

    if (use_gr) {
        if (unpack_int_events(in, in_len, &off, L, gear) < 0) return -5;
    }

    if (off + 2 > in_len) return -6;
    uint16_t rans_len = get_u16(in + off); off += 2;
    if (off + rans_len > in_len || rans_len < 4) return -7;
    const uint8_t *rans_bytes = in + off;
    size_t esc_off = off + rans_len;

    tv2_band_t bands_s[TV2_MAX_BANDS];
    int nb_check = get_default_bands(k_s, bands_s);
    if (nb_check != n_bands_s) return -8;

    uint32_t state = get_u32(rans_bytes);
    size_t pos = 4;
    uint16_t syms_s[TV2_MAX_K];
    int sp = 0;
    for (int b = 0; b < n_bands_s; b++) {
        const tv2_rans_table_t *t = get_dct_table(m, bands_s[b].nbits);
        for (int j = bands_s[b].start; j < bands_s[b].end_excl; j++) {
            syms_s[sp++] = rans_decode_step(&state, &pos, rans_bytes, rans_len, t);
        }
    }
    reconstruct_speed_exact(dc_s16, sc_s16, n_bands_s, bands_s, syms_s, L, k_s, speed);

    double prev = clampd((double)r0, TV2_RPM_MIN, TV2_RPM_MAX);
    double prev2 = prev;
    rpm[0] = (float)prev;
    int e_i = 0;

    if (use_gr) {
        long long spd_c[TV2_MAX_SEQ_LEN];
        for (int i = 0; i < L; i++) spd_c[i] = round_even((double)speed[i] * 100.0);
        for (int i = 1; i < L; i++) {
            int g = (int)round_even((double)gear[i]);
            int gp = (int)round_even((double)gear[i - 1]);
            int ctx = 0;
            double pred = gr_predict_and_ctx(m, g, gp, (double)(spd_c[i] - spd_c[i - 1]) * 0.01, prev, prev2, &ctx);
            uint16_t sym = rans_decode_step(&state, &pos, rans_bytes, rans_len, &m->tab_gr[ctx]);
            double cur;
            if (sym == TV2_RPM_GR_ESC_SYM) {
                if (esc_off + 2 * (size_t)(e_i + 1) > in_len) return -9;
                cur = clampd((double)get_u16(in + esc_off + 2 * (size_t)e_i), TV2_RPM_MIN, TV2_RPM_MAX);
                e_i++;
            } else {
                long long pred_i = round_even(pred);
                cur = clampd((double)(pred_i + ((int)sym - TV2_RPM_GR_MAX_SYM) * (int)q_step), TV2_RPM_MIN, TV2_RPM_MAX);
            }
            rpm[i] = (float)cur;
            prev2 = prev;
            prev = cur;
        }
    } else {
        for (int i = 1; i < L; i++) {
            uint16_t sym = rans_decode_step(&state, &pos, rans_bytes, rans_len, &m->tab_d1);
            double cur;
            if (sym == TV2_RPM_D1_ESC_SYM) {
                if (esc_off + 2 * (size_t)(e_i + 1) > in_len) return -9;
                cur = clampd((double)get_u16(in + esc_off + 2 * (size_t)e_i), TV2_RPM_MIN, TV2_RPM_MAX);
                e_i++;
            } else {
                cur = clampd(prev + (double)(((int)sym - TV2_RPM_D1_MAX_SYM) * (int)q_step), TV2_RPM_MIN, TV2_RPM_MAX);
            }
            rpm[i] = (float)cur;
            prev = cur;
        }
    }

    off = esc_off + 2 * (size_t)e_i;
    if (unpack_3state(in, in_len, &off, L, t_bits, throttle) < 0) return -10;
    float brk100[TV2_MAX_SEQ_LEN];
    if (unpack_3state(in, in_len, &off, L, b_bits, brk100) < 0) return -11;
    for (int i = 0; i < L; i++) brake[i] = brk100[i] / 100.0f;

    if (!use_gr) {
        if (unpack_int_events(in, in_len, &off, L, gear) < 0) return -12;
    }

    if (out_seq_len) *out_seq_len = L;
    return 0;
}
