/*
 * Standalone CLI for the v2 GR-Delta1 telemetry codec (zero malloc, C99).
 *
 * Usage:
 *   tv2.exe compress   <input.csv> <output.tv2> [--model model.bin] [--throttle-scale 100|1]
 *   tv2.exe decompress <input.tv2> <output.csv> [--model model.bin] [--throttle-scale 100|1]
 *
 * Auto-locates columns by CSV header name:
 *   speed_kmh / Speed, rpms / RPM, throttle / Throttle, brake / Brake, gear / nGear
 * If --model is omitted, uses the built-in TV2_DEFAULT_MODEL (sim_v2_model.h).
 *
 * Build:
 *   gcc -O2 -Wall -Wextra -Werror -std=c99 c_codec/tv2_cli.c c_codec/sim_v2_codec.c -lm -o tv2.exe
 */

#include "sim_v2_codec.h"
#include "sim_v2_model.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define STREAM_MAGIC   "TV2S"
#define STREAM_VERSION 1u
#define MODEL_BIN_MAGIC "TV2B"
#define MODEL_BIN_VERSION 1u
#define LINE_BUF_SIZE  8192
#define MAX_TAB_DATA   2048

/* Static storage for optional runtime-loaded --model file (zero malloc) */
typedef struct {
    tv2_model_t model;
    uint16_t freq_pool[MAX_TAB_DATA];
    uint16_t cum_pool[MAX_TAB_DATA];
} loaded_model_t;

static loaded_model_t g_loaded;

static void write_u16_le(FILE *fp, uint16_t v) {
    uint8_t b[2] = { (uint8_t)(v & 0xFFu), (uint8_t)((v >> 8) & 0xFFu) };
    fwrite(b, 1, 2, fp);
}
static void write_u32_le(FILE *fp, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xFFu), (uint8_t)((v >> 8) & 0xFFu),
        (uint8_t)((v >> 16) & 0xFFu), (uint8_t)((v >> 24) & 0xFFu)
    };
    fwrite(b, 1, 4, fp);
}
static int read_u16_le(FILE *fp, uint16_t *out) {
    uint8_t b[2];
    if (fread(b, 1, 2, fp) != 2) return -1;
    *out = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
    return 0;
}
static int read_u32_le(FILE *fp, uint32_t *out) {
    uint8_t b[4];
    if (fread(b, 1, 4, fp) != 4) return -1;
    *out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 0;
}

static uint16_t buf_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static double buf_f64(const uint8_t *p) {
    double d;
    memcpy(&d, p, 8);
    return d;
}

static int load_model_bin(const char *path, loaded_model_t *lm) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "Error: cannot open model file '%s'\n", path);
        return -1;
    }
    uint8_t raw[128 + MAX_TAB_DATA * 2 + 64];
    size_t n = fread(raw, 1, sizeof(raw), fp);
    fclose(fp);

    if (n < 104 || memcmp(raw, MODEL_BIN_MAGIC, 4) != 0 || raw[4] != MODEL_BIN_VERSION) {
        fprintf(stderr, "Error: invalid TV2B model file '%s'\n", path);
        return -1;
    }

    memset(lm, 0, sizeof(*lm));
    size_t off = 5;
    lm->model.seq_len = buf_u16(raw + off); off += 2;
    lm->model.k_speed = raw[off++];
    lm->model.k_rpm = raw[off++];
    lm->model.throttle_bits = raw[off++];
    lm->model.brake_bits = raw[off++];
    lm->model.rpm_flags = raw[off++];
    lm->model.rpm_q_step = raw[off++];

    for (int g = 0; g < TV2_MAX_GEARS; g++) {
        lm->model.gear_ratio[g] = buf_f64(raw + off);
        off += 8;
    }
    for (int g = 0; g < TV2_MAX_GEARS; g++) {
        lm->model.gear_valid[g] = raw[off++];
    }

    uint8_t n_tabs = raw[off++];
    size_t pool_pos = 0;
    for (uint8_t t = 0; t < n_tabs; t++) {
        if (off + 3 > n) return -1;
        int8_t key = (int8_t)raw[off++];
        uint16_t n_syms = buf_u16(raw + off); off += 2;
        if (off + 2 * (size_t)n_syms > n || pool_pos + n_syms > MAX_TAB_DATA) {
            fprintf(stderr, "Error: model table overflow in '%s'\n", path);
            return -1;
        }
        uint16_t *freq = lm->freq_pool + pool_pos;
        uint16_t *cum = lm->cum_pool + pool_pos;
        uint32_t sum = 0;
        for (uint16_t s = 0; s < n_syms; s++) {
            uint16_t f = buf_u16(raw + off); off += 2;
            freq[s] = f;
            cum[s] = (uint16_t)sum;
            sum += f;
        }
        if (sum != TV2_SCALE_TOTAL) {
            fprintf(stderr, "Error: table key %d sum=%u != %u\n", (int)key, sum, TV2_SCALE_TOTAL);
            return -1;
        }
        tv2_rans_table_t tab = { freq, cum, n_syms };
        if (key == 8) lm->model.tab_dct_8b = tab;
        else if (key == 5) lm->model.tab_dct_5b = tab;
        else if (key == 3) lm->model.tab_dct_3b = tab;
        else if (key == -1) lm->model.tab_d1 = tab;
        else if (key <= -10 && key >= -13) lm->model.tab_gr[(-10) - key] = tab;
        pool_pos += n_syms;
    }
    return 0;
}

/* Strip trailing CR/LF/whitespace in place */
static void chomp(char *s) {
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == '\n' || s[len - 1] == '\r' || s[len - 1] == ' ' || s[len - 1] == '\t')) {
        s[--len] = '\0';
    }
}

static int parse_header_cols(char *line, int idx[5], int *thr_is_frac) {
    for (int i = 0; i < 5; i++) idx[i] = -1;
    *thr_is_frac = 1;
    int col = 0;
    char *p = line;
    while (p && *p) {
        char *comma = strchr(p, ',');
        if (comma) *comma = '\0';
        chomp(p);
        while (*p == ' ' || *p == '\t') p++;

        if (strcmp(p, "speed_kmh") == 0 || strcmp(p, "Speed") == 0) idx[0] = col;
        else if (strcmp(p, "rpms") == 0 || strcmp(p, "RPM") == 0) idx[1] = col;
        else if (strcmp(p, "throttle") == 0) { idx[2] = col; *thr_is_frac = 1; }
        else if (strcmp(p, "Throttle") == 0) { idx[2] = col; *thr_is_frac = 0; }
        else if (strcmp(p, "brake") == 0 || strcmp(p, "Brake") == 0) idx[3] = col;
        else if (strcmp(p, "gear") == 0 || strcmp(p, "nGear") == 0) idx[4] = col;

        col++;
        p = comma ? (comma + 1) : NULL;
    }
    for (int i = 0; i < 5; i++) {
        if (idx[i] < 0) return -1;
    }
    return 0;
}

static int parse_row(char *line, const int idx[5], float vals[5]) {
    int max_idx = idx[0];
    for (int i = 1; i < 5; i++) if (idx[i] > max_idx) max_idx = idx[i];

    int found = 0;
    int col = 0;
    char *p = line;
    while (p && col <= max_idx) {
        char *comma = strchr(p, ',');
        if (comma) *comma = '\0';
        for (int i = 0; i < 5; i++) {
            if (col == idx[i]) {
                if (*p == '\0') return -1;
                char *end = NULL;
                double v = strtod(p, &end);
                if (end == p) return -1;
                vals[i] = (float)v;
                found++;
            }
        }
        col++;
        p = comma ? (comma + 1) : NULL;
    }
    return (found == 5) ? 0 : -1;
}

static int cmd_compress(const char *in_csv, const char *out_tv2, const tv2_model_t *m, float thr_scale_override) {
    FILE *fin = fopen(in_csv, "r");
    if (!fin) {
        fprintf(stderr, "Error: cannot open input CSV '%s'\n", in_csv);
        return 1;
    }
    static char line[LINE_BUF_SIZE];
    if (!fgets(line, sizeof(line), fin)) {
        fprintf(stderr, "Error: empty CSV '%s'\n", in_csv);
        fclose(fin);
        return 1;
    }
    int col_idx[5];
    int thr_is_frac = 1;
    if (parse_header_cols(line, col_idx, &thr_is_frac) < 0) {
        fprintf(stderr, "Error: CSV must have columns speed_kmh/Speed, rpms/RPM, throttle/Throttle, brake/Brake, gear/nGear\n");
        fclose(fin);
        return 1;
    }
    float thr_scale = (thr_scale_override > 0.0f) ? thr_scale_override : (thr_is_frac ? 100.0f : 1.0f);

    FILE *fout = fopen(out_tv2, "wb");
    if (!fout) {
        fprintf(stderr, "Error: cannot create output '%s'\n", out_tv2);
        fclose(fin);
        return 1;
    }
    /* Placeholder header; orig_rows patched at end */
    fwrite(STREAM_MAGIC, 1, 4, fout);
    uint8_t ver = STREAM_VERSION;
    fwrite(&ver, 1, 1, fout);
    write_u32_le(fout, 0u);
    write_u16_le(fout, m->seq_len);

    const int L = m->seq_len;
    float spd[TV2_MAX_SEQ_LEN], rpm[TV2_MAX_SEQ_LEN], thr[TV2_MAX_SEQ_LEN], brk[TV2_MAX_SEQ_LEN], gear[TV2_MAX_SEQ_LEN];
    uint8_t pkt[1024];

    int fill = 0;
    uint32_t total_rows = 0;
    uint32_t skipped_rows = 0;
    uint32_t windows = 0;
    uint64_t comp_bytes = 11; /* header */
    double enc_sec = 0.0;

    while (fgets(line, sizeof(line), fin)) {
        float v[5];
        if (parse_row(line, col_idx, v) < 0) {
            skipped_rows++;
            continue;
        }
        spd[fill] = v[0];
        rpm[fill] = v[1];
        thr[fill] = v[2] * thr_scale;
        brk[fill] = v[3];
        gear[fill] = v[4];
        fill++;
        total_rows++;

        if (fill == L) {
            clock_t t0 = clock();
            int plen = tv2_encode(m, spd, rpm, thr, brk, gear, pkt, sizeof(pkt));
            enc_sec += (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
            if (plen < 0) {
                fprintf(stderr, "Error: tv2_encode failed at window %u\n", windows);
                fclose(fin); fclose(fout);
                return 1;
            }
            write_u16_le(fout, (uint16_t)plen);
            fwrite(pkt, 1, (size_t)plen, fout);
            comp_bytes += 2 + (uint64_t)plen;
            windows++;
            fill = 0;
        }
    }
    fclose(fin);

    /* Pad final partial window by repeating last sample */
    if (fill > 0) {
        for (int i = fill; i < L; i++) {
            spd[i] = spd[fill - 1];
            rpm[i] = rpm[fill - 1];
            thr[i] = thr[fill - 1];
            brk[i] = brk[fill - 1];
            gear[i] = gear[fill - 1];
        }
        clock_t t0 = clock();
        int plen = tv2_encode(m, spd, rpm, thr, brk, gear, pkt, sizeof(pkt));
        enc_sec += (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
        if (plen < 0) {
            fprintf(stderr, "Error: tv2_encode failed on final partial window\n");
            fclose(fout);
            return 1;
        }
        write_u16_le(fout, (uint16_t)plen);
        fwrite(pkt, 1, (size_t)plen, fout);
        comp_bytes += 2 + (uint64_t)plen;
        windows++;
    }

    /* Patch total_rows into stream header */
    fseek(fout, 5, SEEK_SET);
    write_u32_le(fout, total_rows);
    fclose(fout);

    uint64_t raw_fp32 = (uint64_t)total_rows * 5u * 4u;
    double cr_fp32 = (comp_bytes > 0) ? (double)raw_fp32 / (double)comp_bytes : 0.0;
    double avg_us = (windows > 0) ? (enc_sec * 1e6 / (double)windows) : 0.0;
    printf("Compressed '%s' -> '%s'\n", in_csv, out_tv2);
    printf("  Rows      : %u (skipped %u) | Windows: %u (L=%d)\n", total_rows, skipped_rows, windows, L);
    printf("  Raw FP32  : %llu B (INT8: %llu B)\n", (unsigned long long)raw_fp32, (unsigned long long)(raw_fp32 / 4u));
    printf("  Output    : %llu B | CR vs FP32: %.2fx | vs INT8: %.2fx\n",
           (unsigned long long)comp_bytes, cr_fp32, cr_fp32 / 4.0);
    printf("  Encode    : %.1f us/window (total %.2f ms)\n", avg_us, enc_sec * 1e3);
    return 0;
}

static int cmd_decompress(const char *in_tv2, const char *out_csv, const tv2_model_t *m, float thr_scale_override) {
    FILE *fin = fopen(in_tv2, "rb");
    if (!fin) {
        fprintf(stderr, "Error: cannot open '%s'\n", in_tv2);
        return 1;
    }
    uint8_t magic[5];
    uint32_t total_rows = 0;
    uint16_t seq_len = 0;
    if (fread(magic, 1, 5, fin) != 5 || memcmp(magic, STREAM_MAGIC, 4) != 0 || magic[4] != STREAM_VERSION ||
        read_u32_le(fin, &total_rows) < 0 || read_u16_le(fin, &seq_len) < 0) {
        fprintf(stderr, "Error: invalid TV2S stream '%s'\n", in_tv2);
        fclose(fin);
        return 1;
    }

    FILE *fout = fopen(out_csv, "w");
    if (!fout) {
        fprintf(stderr, "Error: cannot create '%s'\n", out_csv);
        fclose(fin);
        return 1;
    }
    float thr_div = (thr_scale_override > 0.0f) ? thr_scale_override : 100.0f;
    fprintf(fout, "speed_kmh,rpms,throttle,brake,gear\n");

    uint8_t pkt[1024];
    float spd[TV2_MAX_SEQ_LEN], rpm[TV2_MAX_SEQ_LEN], thr[TV2_MAX_SEQ_LEN], brk[TV2_MAX_SEQ_LEN], gear[TV2_MAX_SEQ_LEN];
    uint32_t written = 0;
    uint32_t windows = 0;
    double dec_sec = 0.0;

    while (written < total_rows) {
        uint16_t plen = 0;
        if (read_u16_le(fin, &plen) < 0 || plen > sizeof(pkt) || fread(pkt, 1, plen, fin) != plen) {
            fprintf(stderr, "Error: truncated stream at window %u\n", windows);
            fclose(fin); fclose(fout);
            return 1;
        }
        uint16_t dec_len = 0;
        clock_t t0 = clock();
        int rc = tv2_decode(m, pkt, plen, spd, rpm, thr, brk, gear, &dec_len);
        dec_sec += (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
        if (rc != 0) {
            fprintf(stderr, "Error: tv2_decode failed (%d) at window %u\n", rc, windows);
            fclose(fin); fclose(fout);
            return 1;
        }
        uint32_t take = dec_len;
        if (written + take > total_rows) take = total_rows - written;
        for (uint32_t i = 0; i < take; i++) {
            fprintf(fout, "%.3f,%.1f,%.4f,%.4f,%.0f\n", spd[i], rpm[i], thr[i] / thr_div, brk[i], gear[i]);
        }
        written += take;
        windows++;
    }
    fclose(fin);
    fclose(fout);

    double avg_us = (windows > 0) ? (dec_sec * 1e6 / (double)windows) : 0.0;
    printf("Decompressed '%s' -> '%s'\n", in_tv2, out_csv);
    printf("  Rows      : %u | Windows: %u (L=%u)\n", written, windows, seq_len);
    printf("  Decode    : %.1f us/window (total %.2f ms)\n", avg_us, dec_sec * 1e3);
    return 0;
}

static void print_usage(const char *prog) {
    printf("Usage:\n"
        "  %s compress   <input.csv> <output.tv2> [options]\n"
        "  %s decompress <input.tv2> <output.csv> [options]\n"
        "Options:\n"
        "  --model <file.bin>      Load TV2B runtime model (no recompilation)\n"
        "  --seq-len <128|256>     Override window length (2..256)\n"
        "  --k-speed <K>           Override Speed DCT modes (1..64)\n"
        "  --q-step <Q>            Override RPM step (MaxErr <= Q/2, 1..255)\n"
        "  --throttle-bits <B>     Override Throttle 3-State bits (1..15)\n"
        "  --brake-bits <B>        Override Brake 3-State bits (1..15)\n"
        "  --pedal-bits <B>        Override both Throttle & Brake bits (1..15)\n"
        "  --mode <gr_d1|d1>       Override RPM codec mode\n"
        "  --throttle-scale <S>    Input throttle multiplier (100 for 0..1, 1 for 0..100)\n",
        prog, prog
    );
}

int main(int argc, char **argv) {
    if (argc < 4) {
        print_usage(argv[0]);
        return 1;
    }
    const char *cmd = argv[1];
    const char *in_path = argv[2];
    const char *out_path = argv[3];
    const char *model_path = NULL;
    float thr_scale = -1.0f;
    int opt_seq_len = -1, opt_k_speed = -1, opt_q_step = -1;
    int opt_t_bits = -1, opt_b_bits = -1, opt_mode = -1;

    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--throttle-scale") == 0 && i + 1 < argc) {
            thr_scale = (float)strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--seq-len") == 0 && i + 1 < argc) {
            opt_seq_len = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--k-speed") == 0 && i + 1 < argc) {
            opt_k_speed = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--q-step") == 0 && i + 1 < argc) {
            opt_q_step = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--throttle-bits") == 0 && i + 1 < argc) {
            opt_t_bits = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--brake-bits") == 0 && i + 1 < argc) {
            opt_b_bits = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--pedal-bits") == 0 && i + 1 < argc) {
            int pb = (int)strtol(argv[++i], NULL, 10);
            opt_t_bits = pb;
            opt_b_bits = pb;
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *ms = argv[++i];
            if (strcmp(ms, "gr_d1") == 0) opt_mode = (int)TV2_FLAG_RPM_GR_D1;
            else if (strcmp(ms, "d1") == 0) opt_mode = (int)TV2_FLAG_RPM_D1;
            else {
                fprintf(stderr, "Error: unknown --mode '%s' (use gr_d1 or d1)\n", ms);
                return 1;
            }
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    tv2_model_t active = TV2_DEFAULT_MODEL;
    if (model_path) {
        if (load_model_bin(model_path, &g_loaded) < 0) return 1;
        active = g_loaded.model;
    }
    if (opt_seq_len >= 2 && opt_seq_len <= TV2_MAX_SEQ_LEN) active.seq_len = (uint16_t)opt_seq_len;
    else if (opt_seq_len != -1) { fprintf(stderr, "Error: --seq-len must be 2..%d\n", TV2_MAX_SEQ_LEN); return 1; }
    if (opt_k_speed >= 1 && opt_k_speed <= TV2_MAX_K) {
        if (opt_k_speed > 17 && active.tab_dct_3b.n_syms == 0) {
            fprintf(stderr, "Error: --k-speed > 17 requires a model exported with 3-bit DCT table (use export_model_bin.py --k-speed %d)\n", opt_k_speed);
            return 1;
        }
        active.k_speed = (uint8_t)opt_k_speed;
    } else if (opt_k_speed != -1) { fprintf(stderr, "Error: --k-speed must be 1..%d\n", TV2_MAX_K); return 1; }
    if (opt_q_step >= 1 && opt_q_step <= 255) active.rpm_q_step = (uint8_t)opt_q_step;
    else if (opt_q_step != -1) { fprintf(stderr, "Error: --q-step must be 1..255\n"); return 1; }
    if (opt_t_bits >= 1 && opt_t_bits <= 15) active.throttle_bits = (uint8_t)opt_t_bits;
    else if (opt_t_bits != -1) { fprintf(stderr, "Error: --throttle-bits must be 1..15\n"); return 1; }
    if (opt_b_bits >= 1 && opt_b_bits <= 15) active.brake_bits = (uint8_t)opt_b_bits;
    else if (opt_b_bits != -1) { fprintf(stderr, "Error: --brake-bits must be 1..15\n"); return 1; }
    if (opt_mode != -1) {
        if (opt_mode == (int)TV2_FLAG_RPM_D1 && active.tab_d1.n_syms == 0) {
            fprintf(stderr, "Error: --mode d1 requires a model exported with --mode d1\n");
            return 1;
        }
        active.rpm_flags = (uint8_t)opt_mode;
    }

    if (strcmp(cmd, "compress") == 0) {
        return cmd_compress(in_path, out_path, &active, thr_scale);
    }
    if (strcmp(cmd, "decompress") == 0) {
        return cmd_decompress(in_path, out_path, &active, thr_scale);
    }
    print_usage(argv[0]);
    return 1;
}
