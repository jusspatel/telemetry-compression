/*
 * Parity & latency test for standalone C99 sim_v2_codec.
 * Build & run:
 *   gcc -O2 -Wall -Wextra -std=c99 c_codec/test_sim_v2.c c_codec/sim_v2_codec.c -lm -o test_sim_v2
 *   ./test_sim_v2
 */

#include "sim_v2_codec.h"
#include "sim_v2_model.h"
#include "test_vectors.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static int check_vector(
    const char *label,
    const float *spd,
    const float *rpm,
    const float *thr,
    const float *brk,
    const float *gear,
    const uint8_t *py_bytes,
    size_t py_len,
    const float *py_rec_rpm
) {
    uint8_t c_buf[512];
    int c_len = tv2_encode(&TV2_DEFAULT_MODEL, spd, rpm, thr, brk, gear, c_buf, sizeof(c_buf));
    if (c_len < 0) {
        printf("[FAIL] %s: tv2_encode returned %d\n", label, c_len);
        return 1;
    }

    float r_spd[128], r_rpm[128], r_thr[128], r_brk[128], r_gear[128];
    uint16_t dec_len = 0;
    int rc = tv2_decode(&TV2_DEFAULT_MODEL, py_bytes, py_len, r_spd, r_rpm, r_thr, r_brk, r_gear, &dec_len);
    if (rc != 0 || dec_len != 128) {
        printf("[FAIL] %s: tv2_decode(py_bytes) returned %d (len=%u)\n", label, rc, dec_len);
        return 1;
    }

    float max_rpm_diff_py = 0.0f;
    float max_rpm_err_orig = 0.0f;
    int gear_mismatch = 0;
    for (int i = 0; i < 128; i++) {
        float dp = fabsf(r_rpm[i] - py_rec_rpm[i]);
        float eo = fabsf(r_rpm[i] - rpm[i]);
        if (dp > 0.0f) {
            printf("       diff@i=%d: c=%.1f py=%.1f orig=%.1f gear=%.0f\n", i, r_rpm[i], py_rec_rpm[i], rpm[i], gear[i]);
        }
        if (dp > max_rpm_diff_py) max_rpm_diff_py = dp;
        if (eo > max_rpm_err_orig) max_rpm_err_orig = eo;
        if (r_gear[i] != gear[i]) gear_mismatch++;
    }

    int exact_bytes = (c_len == (int)py_len && memcmp(c_buf, py_bytes, py_len) == 0);
    printf(
        "[%s] %s | py=%zu B c=%d B | exact_bytes=%s | rpm_vs_py=%.3f | rpm_max_err=%.1f | gear_err=%d\n",
        (max_rpm_diff_py == 0.0f && gear_mismatch == 0) ? "PASS" : "WARN",
        label, py_len, c_len, exact_bytes ? "YES" : "NO",
        max_rpm_diff_py, max_rpm_err_orig, gear_mismatch
    );

    /* Benchmark 1000 encodes & decodes */
    const int iters = 1000;
    clock_t t0 = clock();
    for (int it = 0; it < iters; it++) {
        tv2_encode(&TV2_DEFAULT_MODEL, spd, rpm, thr, brk, gear, c_buf, sizeof(c_buf));
    }
    clock_t t1 = clock();
    for (int it = 0; it < iters; it++) {
        tv2_decode(&TV2_DEFAULT_MODEL, c_buf, (size_t)c_len, r_spd, r_rpm, r_thr, r_brk, r_gear, &dec_len);
    }
    clock_t t2 = clock();
    double enc_us = (double)(t1 - t0) / (double)CLOCKS_PER_SEC * 1e6 / iters;
    double dec_us = (double)(t2 - t1) / (double)CLOCKS_PER_SEC * 1e6 / iters;
    printf("       Latency: encode %.1f us (%.3f ms) | decode %.1f us (%.3f ms)\n",
           enc_us, enc_us / 1000.0, dec_us, dec_us / 1000.0);
    return (max_rpm_diff_py > 1e-3f || gear_mismatch > 0) ? 1 : 0;
}

int main(void) {
    int fails = 0;
    fails += check_vector("win_0",   TV0_SPD, TV0_RPM, TV0_THR, TV0_BRK, TV0_GEAR, TV0_PY_BYTES, sizeof(TV0_PY_BYTES), TV0_PY_REC_RPM);
    fails += check_vector("brake",   TV1_SPD, TV1_RPM, TV1_THR, TV1_BRK, TV1_GEAR, TV1_PY_BYTES, sizeof(TV1_PY_BYTES), TV1_PY_REC_RPM);
    fails += check_vector("win_282", TV2_SPD, TV2_RPM, TV2_THR, TV2_BRK, TV2_GEAR, TV2_PY_BYTES, sizeof(TV2_PY_BYTES), TV2_PY_REC_RPM);
    return fails;
}
