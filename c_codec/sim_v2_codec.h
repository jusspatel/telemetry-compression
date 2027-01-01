#ifndef SIM_V2_CODEC_H
#define SIM_V2_CODEC_H

/*
 * Standalone zero-allocation C99 port of v2 Telemetry Compressor (GR-Delta1 4ctx).
 * Wire-compatible with Python src/sim_v2_codec.py:
 *   - 6-byte header (seq_len, k_speed, rpm_param, pedal_bits, flags)
 *   - Speed     : JPEG-DCT banded quantization + rANS (float16 DC/scales)
 *   - RPM       : GR-Delta1 4ctx + rANS (default), D1 + rANS, or JPEG-DCT + rANS
 *   - Throttle  : Exact 3-State mask + direct n-bit partial (0..100%)
 *   - Brake     : Exact 3-State mask + direct n-bit partial (0..1 continuous)
 *   - nGear     : Exact uint8 change-point event coding (lossless)
 *
 * Dependencies: C99 stdint.h, stddef.h, string.h, math.h only. Zero malloc().
 * RAM footprint: ~3.3 KB model tables (can live in Flash/ROM as const) + ~5 KB stack.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TV2_MAX_SEQ_LEN      256
#define TV2_MAX_K            64
#define TV2_MAX_BANDS        4
#define TV2_MAX_GEARS        9   /* indices 0..8 */

#define TV2_SCALE_BITS       12
#define TV2_SCALE_TOTAL      (1u << TV2_SCALE_BITS) /* 4096 */
#define TV2_RANS_BYTE_L      (1u << 23)

#define TV2_FLAG_RPM_D1      (1u << 0)
#define TV2_FLAG_RPM_GR_D1   (1u << 1)
#define TV2_FLAG_MODE_MASK   (TV2_FLAG_RPM_D1 | TV2_FLAG_RPM_GR_D1)

#define TV2_RPM_D1_MAX_SYM   25
#define TV2_RPM_D1_ESC_SYM   (2 * TV2_RPM_D1_MAX_SYM + 1) /* 51 */
#define TV2_RPM_GR_MAX_SYM   64
#define TV2_RPM_GR_ESC_SYM   (2 * TV2_RPM_GR_MAX_SYM + 1) /* 129 */
#define TV2_RPM_GR_ACCEL_TH  35.0
#define TV2_RPM_MIN          0.0f
#define TV2_RPM_MAX          18000.0f

typedef struct {
    const uint16_t *freq;   /* length n_syms, sums strictly to 4096 */
    const uint16_t *cum;    /* length n_syms, prefix sum of freq */
    uint16_t n_syms;
} tv2_rans_table_t;

typedef struct {
    uint16_t seq_len;       /* e.g. 128 or 256 (<= TV2_MAX_SEQ_LEN) */
    uint8_t  k_speed;       /* e.g. 14 */
    uint8_t  k_rpm;         /* used only in legacy DCT mode */
    uint8_t  throttle_bits; /* e.g. 5 (1..15) */
    uint8_t  brake_bits;    /* e.g. 5 (1..15) */
    uint8_t  rpm_flags;     /* 0=DCT, TV2_FLAG_RPM_D1, TV2_FLAG_RPM_GR_D1 */
    uint8_t  rpm_q_step;    /* e.g. 80, 20, or 10 (1..255) */

    /* Median RPM/Speed ratio per gear; valid iff gear_valid[g] != 0 */
    double   gear_ratio[TV2_MAX_GEARS];
    uint8_t  gear_valid[TV2_MAX_GEARS];

    /* rANS probability tables (only needed ones must be populated) */
    tv2_rans_table_t tab_dct_8b;     /* 255 syms (always used for Speed) */
    tv2_rans_table_t tab_dct_5b;     /* 31 syms  (used if k_speed > 7) */
    tv2_rans_table_t tab_dct_3b;     /* 7 syms   (used if k_speed > 17) */
    tv2_rans_table_t tab_d1;         /* 52 syms  (used in D1 mode) */
    tv2_rans_table_t tab_gr[4];      /* 130 syms each (used in GR-Delta1 mode) */
} tv2_model_t;

/*
 * Encode a window of `model->seq_len` samples (SoA float32 arrays).
 *   speed    : km/h [0..400]
 *   rpm      : RPM  [0..18000]
 *   throttle : %    [0..100]
 *   brake    : frac [0..1]
 *   gear     : int  [0..255]
 * Returns encoded byte length, or -1 on error (e.g., buffer too small).
 */
int tv2_encode(
    const tv2_model_t *model,
    const float *speed,
    const float *rpm,
    const float *throttle,
    const float *brake,
    const float *gear,
    uint8_t *out,
    size_t out_cap
);

/*
 * Decode a payload produced by tv2_encode (or Python encode_sim_v2).
 * Uses zero-LUT binary search over cum[] (0 extra RAM).
 * Writes `out_seq_len` (if non-NULL) and fills the 5 float32 output arrays.
 * Returns 0 on success, or negative error code on failure.
 */
int tv2_decode(
    const tv2_model_t *model,
    const uint8_t *in,
    size_t in_len,
    float *speed,
    float *rpm,
    float *throttle,
    float *brake,
    float *gear,
    uint16_t *out_seq_len
);

#ifdef __cplusplus
}
#endif

#endif /* SIM_V2_CODEC_H */
