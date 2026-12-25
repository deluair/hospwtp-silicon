/* Matched NEON-Intrinsics C baseline for hospwtp-silicon (Capps-Dranove-Satterthwaite WTP + Diversion + HHI).
 * Compiled with `-O3 -mcpu=native -Wall -Wextra -Werror`.
 * Uses identical 2-wide FP64 NEON (`float64x2_t`) custom branch-free `ln_2d`, exact same
 * hash table, validation/exit codes, and hardware timer boundaries as `dist/hospwtp_arm64`.
 */

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static const uint64_t IN_MAGIC_U64 = 0x4950545750534F48ULL;
static const uint64_t OUT_MAGIC_U64 = 0x4F50545750534F48ULL;

static const uint32_t MAX_H = 1000000U;
static const uint32_t MAX_Z = 1000000U;
static const uint32_t MAX_M = 20000000U;
static const uint32_t MAX_C = 8U;
static const uint32_t MAX_LN_M = 10000000U;
static const uint64_t MAX_E = 50000000ULL;

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t H;
    uint32_t Z;
    uint32_t M;
    uint32_t C;
    double wtp_thresh_pct;
    double hhi_post_thresh;
    double dhhi_thresh;
    uint64_t reserved;
} InHeader;

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t H;
    uint32_t Z;
    uint32_t M;
    uint32_t C;
    uint64_t P;
    uint64_t E;
    uint64_t ticks;
    uint64_t cntfrq_hz;
    uint64_t n_ftc_flagged;
    uint64_t n_wtp_flagged;
    uint64_t n_both_flagged;
    uint64_t n_mono_zips;
    double total_discharges;
    uint64_t hosp_stride;
    uint64_t pair_stride;
    uint64_t reserved;
} OutHeader;

typedef struct {
    uint64_t key;
    uint32_t idx;
    uint32_t pad;
} HashSlot;

static inline int is_finite_f64(double x) {
    uint64_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

static void check_all_finite_or_exit(const double *arr, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (!is_finite_f64(arr[i])) exit(7);
    }
}

static inline uint64_t read_ticks(void) {
    uint64_t val = 0;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(val) :: "memory");
    return val;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t val = 0;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(val));
    return val;
}

static inline uint64_t ticks_to_ns(uint64_t ticks, uint64_t freq) {
    if (freq == 0) return 0;
    return (ticks / freq) * 1000000000ULL + ((ticks % freq) * 1000000000ULL) / freq;
}

static inline __attribute__((always_inline)) float64x2_t neon_ln_2d(float64x2_t x) {
    const int64x2_t magic = vdupq_n_s64(0x3FE6A09E667F3BCDLL);
    const int64x2_t mask = vdupq_n_s64(0x000FFFFFFFFFFFFFLL);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t two54 = vdupq_n_f64(18014398509481984.0); /* 2^54 */
    const int64x2_t sub_exp = vdupq_n_s64(54LL << 52);
    const float64x2_t ln2_hi = vreinterpretq_f64_u64(vdupq_n_u64(0x3FE62E42FEFA3800ULL));
    const float64x2_t ln2_lo = vdupq_n_f64(5.497923018708371e-14);

    /* Branchless 2^54 subnormal normalization: exponent == 0 iff 0 < x < 2^-1022 */
    uint64x2_t is_sub = vceqzq_s64(vshrq_n_s64(vreinterpretq_s64_f64(x), 52));
    float64x2_t x_norm = vbslq_f64(is_sub, vmulq_f64(x, two54), x);
    int64x2_t exp_adj = vandq_s64(vreinterpretq_s64_u64(is_sub), sub_exp);

    int64x2_t u = vsubq_s64(vreinterpretq_s64_f64(x_norm), magic);
    int64x2_t k = vshrq_n_s64(vsubq_s64(u, exp_adj), 52);
    float64x2_t m = vreinterpretq_f64_s64(vaddq_s64(vandq_s64(u, mask), magic));

    float64x2_t z = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t w = vmulq_f64(z, z);

    float64x2_t p = vdupq_n_f64(1.0 / 19.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 17.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), p, w);

    float64x2_t z2 = vaddq_f64(z, z);
    float64x2_t ln_m = vfmaq_f64(z2, vmulq_f64(z2, w), p);
    float64x2_t kf = vcvtq_f64_s64(k);
    float64x2_t res = vfmaq_f64(ln_m, kf, ln2_lo);
    res = vfmaq_f64(res, kf, ln2_hi);
    return res;
}

static void *alloc_anon(size_t bytes) {
    if (bytes == 0) bytes = 4096;
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) exit(6);
    return p;
}

static void write_all_checked_or_exit(
    const char *path,
    const void *buf,
    size_t len,
    dev_t in_dev,
    ino_t in_ino
) {
    int fd = open(path, O_WRONLY | O_CREAT, 0644);
    if (fd < 0) exit(4);
    struct stat st_out;
    if (fstat(fd, &st_out) != 0) {
        close(fd);
        exit(4);
    }
    if (st_out.st_dev == in_dev && st_out.st_ino == in_ino) {
        close(fd);
        exit(4);
    }
    if (S_ISREG(st_out.st_mode)) {
        if (ftruncate(fd, 0) != 0) {
            close(fd);
            exit(5);
        }
    }
    const uint8_t *ptr = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = write(fd, ptr, rem);
        if (n <= 0) {
            close(fd);
            exit(5);
        }
        ptr += (size_t)n;
        rem -= (size_t)n;
    }
    if (close(fd) != 0) exit(5);
}

static inline __attribute__((always_inline)) uint32_t ht_find_or_insert(
    HashSlot * restrict ht,
    uint64_t mask,
    unsigned shift,
    uint64_t key,
    uint32_t * restrict pair_ids_out,
    uint64_t * restrict P_ptr
) {
    uint64_t h = (key ^ (key >> 32)) * 0x9E3779B97F4A7C15ULL;
    uint64_t slot = h >> shift;
    for (;;) {
        uint64_t k = ht[slot].key;
        if (k == key) {
            return ht[slot].idx;
        }
        if (k == 0) {
            uint32_t pid = (uint32_t)(*P_ptr);
            (*P_ptr)++;
            ht[slot].key = key;
            ht[slot].idx = pid;
            pair_ids_out[2ULL * pid] = (uint32_t)(key >> 32);
            pair_ids_out[2ULL * pid + 1ULL] = (uint32_t)(key & 0xFFFFFFFFULL);
            return pid;
        }
        slot = (slot + 1ULL) & mask;
    }
}

static void run_screen_neon(
    uint64_t H,
    uint64_t Z,
    uint64_t M,
    uint64_t C,
    uint64_t hosp_stride,
    uint64_t pair_stride,
    uint64_t ht_mask,
    unsigned ht_shift,
    double wtp_thresh_pct,
    double hhi_post_thresh,
    double dhhi_thresh,
    const double * restrict s_cap,
    const uint32_t * restrict zip_off,
    const uint32_t * restrict row_hosp,
    const double * restrict row_cases,
    double * restrict row_N,
    double * restrict row_s,
    double * restrict hosp_hhi_num,
    double * restrict hosp_out,
    HashSlot * restrict ht,
    uint32_t * restrict pair_ids,
    uint64_t * restrict pair_flags,
    double * restrict pair_out,
    uint64_t * restrict out_P,
    uint64_t * restrict out_n_ftc,
    uint64_t * restrict out_n_wtp,
    uint64_t * restrict out_n_both,
    uint64_t * restrict out_n_mono_zips,
    double * restrict out_total_discharges
) {
    const float64x2_t v_one = vdupq_n_f64(1.0);
    const float64x2_t v_20k = vdupq_n_f64(20000.0);

    /* Pass 1A: ZIP totals, shares, ZIP HHI, hospital Q_h and HHI_num_h */
    double total_discharges = 0.0;
    uint64_t n_mono_zips = 0;
    for (uint64_t z = 0; z < Z; z++) {
        uint32_t s0 = zip_off[z];
        uint32_t s1 = zip_off[z + 1U];
        if (s1 - s0 == 1U) n_mono_zips++;
        float64x2_t v_Nacc = vdupq_n_f64(0.0);
        uint32_t m = s0;
        for (; m + 1U < s1; m += 2U) {
            v_Nacc = vaddq_f64(v_Nacc, vld1q_f64(row_cases + m));
        }
        double N_z = vaddvq_f64(v_Nacc);
        if (m < s1) N_z += row_cases[m];
        total_discharges += N_z;

        double inv_N = 1.0 / N_z;
        float64x2_t v_Nz = vdupq_n_f64(N_z);
        float64x2_t v_invN = vdupq_n_f64(inv_N);
        float64x2_t v_s2 = vdupq_n_f64(0.0);
        m = s0;
        for (; m + 1U < s1; m += 2U) {
            float64x2_t vq = vld1q_f64(row_cases + m);
            float64x2_t vs = vmulq_f64(vq, v_invN);
            vst1q_f64(row_N + m, v_Nz);
            vst1q_f64(row_s + m, vs);
            v_s2 = vfmaq_f64(v_s2, vs, vs);
        }
        double sum_s2 = vaddvq_f64(v_s2);
        if (m < s1) {
            double s = row_cases[m] * inv_N;
            row_N[m] = N_z;
            row_s[m] = s;
            sum_s2 += s * s;
        }
        double hhi_z = 10000.0 * sum_s2;
        for (m = s0; m < s1; m++) {
            uint32_t h = row_hosp[m];
            double q = row_cases[m];
            hosp_out[h * hosp_stride + 0ULL] += q;
            hosp_hhi_num[h] += q * hhi_z;
        }
    }
    for (uint64_t h = 0; h < H; h++) {
        double qh = hosp_out[h * hosp_stride + 0ULL];
        hosp_out[h * hosp_stride + 1ULL] = (qh > 0.0) ? (hosp_hhi_num[h] / qh) : 0.0;
    }

    /* Pass 1B: Vectorized 2-wide NEON Standalone Hospital WTP across all C caps */
    for (uint64_t c = 0; c < C; c++) {
        float64x2_t v_sc = vdupq_n_f64(s_cap[c]);
        double * restrict hosp_wtp = hosp_out + 2ULL + c;
        uint64_t m = 0;
        for (; m + 1ULL < M; m += 2ULL) {
            float64x2_t vs = vld1q_f64(row_s + m);
            float64x2_t vN = vld1q_f64(row_N + m);
            float64x2_t vseff = vminq_f64(vs, v_sc);
            float64x2_t vln = neon_ln_2d(vsubq_f64(v_one, vseff));
            float64x2_t vwtp = vnegq_f64(vmulq_f64(vN, vln));
            hosp_wtp[row_hosp[m] * hosp_stride] += vgetq_lane_f64(vwtp, 0);
            hosp_wtp[row_hosp[m + 1ULL] * hosp_stride] += vgetq_lane_f64(vwtp, 1);
        }
        if (m < M) {
            double sc = s_cap[c];
            double seff = (row_s[m] < sc) ? row_s[m] : sc;
            float64x2_t vx = {1.0 - seff, 1.0};
            double ln0 = vgetq_lane_f64(neon_ln_2d(vx), 0);
            hosp_wtp[row_hosp[m] * hosp_stride] += -row_N[m] * ln0;
        }
    }

    /* Pass 2A: All-overlapping-pairs ZIP-by-ZIP co-occurrence 2-wide NEON sweep */
    uint64_t P = 0;
    for (uint64_t z = 0; z < Z; z++) {
        uint32_t s0 = zip_off[z];
        uint32_t s1 = zip_off[z + 1U];
        if (s1 - s0 < 2U) continue;
        double N_z = row_N[s0];
        double neg_N = -N_z;
        float64x2_t v_Nz = vdupq_n_f64(N_z);
        float64x2_t v_negN = vdupq_n_f64(neg_N);

        for (uint32_t i = s0; i + 1U < s1; i++) {
            uint32_t a = row_hosp[i];
            double qa = row_cases[i];
            double sa = row_s[i];
            double inv_1msa = 1.0 / (1.0 - sa);
            uint64_t key_hi = ((uint64_t)a) << 32;

            float64x2_t v_qa = vdupq_n_f64(qa);
            float64x2_t v_sa = vdupq_n_f64(sa);
            float64x2_t v_inv1msa = vdupq_n_f64(inv_1msa);

            uint32_t j = i + 1U;
            for (; j + 1U < s1; j += 2U) {
                uint32_t b0 = row_hosp[j];
                uint32_t b1 = row_hosp[j + 1U];
                uint32_t pid0 = ht_find_or_insert(ht, ht_mask, ht_shift, key_hi | (uint64_t)b0, pair_ids, &P);
                uint32_t pid1 = ht_find_or_insert(ht, ht_mask, ht_shift, key_hi | (uint64_t)b1, pair_ids, &P);
                /* b0 < b1 within each ZIP guarantees pid0 != pid1 -> po0 and po1 are strictly disjoint */
                double * restrict po0 = pair_out + (uint64_t)pid0 * pair_stride;
                double * restrict po1 = pair_out + (uint64_t)pid1 * pair_stride;

                float64x2_t v_qb = vld1q_f64(row_cases + j);
                float64x2_t v_sb = vld1q_f64(row_s + j);
                float64x2_t v_prod = vmulq_f64(v_sa, v_sb);
                float64x2_t v_Nprod = vmulq_f64(v_Nz, v_prod);
                float64x2_t v_dab = vmulq_f64(v_Nprod, v_inv1msa);
                float64x2_t v_dba = vdivq_f64(v_Nprod, vsubq_f64(v_one, v_sb));
                float64x2_t v_dhhi = vmulq_f64(vaddq_f64(v_qa, v_qb), vmulq_f64(v_20k, v_prod));

                float64x2_t v_d0 = vzip1q_f64(v_dab, v_dba);
                float64x2_t v_d1 = vzip2q_f64(v_dab, v_dba);
                vst1q_f64(po0, vaddq_f64(vld1q_f64(po0), v_d0));
                vst1q_f64(po1, vaddq_f64(vld1q_f64(po1), v_d1));
                po0[3] += vgetq_lane_f64(v_dhhi, 0);
                po1[3] += vgetq_lane_f64(v_dhhi, 1);
                po0[5] += 1.0;
                po1[5] += 1.0;

                float64x2_t v_sum = vaddq_f64(v_sa, v_sb);
                for (uint64_t c = 0; c < C; c++) {
                    float64x2_t v_sc = vdupq_n_f64(s_cap[c]);
                    float64x2_t v_sum_eff = vminq_f64(v_sum, v_sc);
                    float64x2_t v_sa_eff = vminq_f64(v_sa, v_sc);
                    float64x2_t v_sb_eff = vminq_f64(v_sb, v_sc);
                    float64x2_t v_num = vsubq_f64(v_one, v_sum_eff);
                    float64x2_t v_den = vmulq_f64(vsubq_f64(v_one, v_sa_eff), vsubq_f64(v_one, v_sb_eff));
                    float64x2_t v_dw = vmulq_f64(v_negN, neon_ln_2d(vdivq_f64(v_num, v_den)));
                    po0[6ULL + c] += vgetq_lane_f64(v_dw, 0);
                    po1[6ULL + c] += vgetq_lane_f64(v_dw, 1);
                }
            }
            if (j < s1) {
                uint32_t b = row_hosp[j];
                uint32_t pid = ht_find_or_insert(ht, ht_mask, ht_shift, key_hi | (uint64_t)b, pair_ids, &P);
                double * restrict po = pair_out + (uint64_t)pid * pair_stride;

                double qb = row_cases[j];
                double sb = row_s[j];
                double prod = sa * sb;
                double N_prod = N_z * prod;
                po[0] += N_prod * inv_1msa;
                po[1] += N_prod / (1.0 - sb);
                po[3] += (qa + qb) * (20000.0 * prod);
                po[5] += 1.0;

                double sum_s = sa + sb;
                for (uint64_t c = 0; c < C; c++) {
                    double sc = s_cap[c];
                    double sum_eff = (sum_s < sc) ? sum_s : sc;
                    double sa_eff = (sa < sc) ? sa : sc;
                    double sb_eff = (sb < sc) ? sb : sc;
                    double ratio = (1.0 - sum_eff) / ((1.0 - sa_eff) * (1.0 - sb_eff));
                    float64x2_t vx = {ratio, 1.0};
                    po[6ULL + c] += neg_N * vgetq_lane_f64(neon_ln_2d(vx), 0);
                }
            }
        }
    }

    /* Pass 2B: Finalize all P pairs + FTC/DOJ 2023 Merger Guidelines screening flags */
    uint64_t n_ftc = 0;
    uint64_t n_wtp = 0;
    uint64_t n_both = 0;
    uint64_t c_ref = (C > 1ULL) ? 1ULL : 0ULL;

    for (uint64_t p = 0; p < P; p++) {
        uint32_t a = pair_ids[2ULL * p];
        uint32_t b = pair_ids[2ULL * p + 1ULL];
        const double * restrict ha = hosp_out + (uint64_t)a * hosp_stride;
        const double * restrict hb = hosp_out + (uint64_t)b * hosp_stride;
        double * restrict po = pair_out + p * pair_stride;

        double Qa = ha[0];
        double Qb = hb[0];
        double Qab = Qa + Qb;
        po[0] /= Qa;
        po[1] /= Qb;
        double pre_hhi = (hosp_hhi_num[a] + hosp_hhi_num[b]) / Qab;
        double dhhi = po[3] / Qab;
        double post_hhi = pre_hhi + dhhi;
        po[2] = pre_hhi;
        po[3] = dhhi;
        po[4] = post_hhi;

        for (uint64_t c = 0; c < C; c++) {
            double denom_wtp = ha[2ULL + c] + hb[2ULL + c];
            po[6ULL + C + c] = (denom_wtp > 0.0) ? (100.0 * po[6ULL + c] / denom_wtp) : 0.0;
        }

        uint64_t f_ftc = (post_hhi > hhi_post_thresh && dhhi > dhhi_thresh) ? 1ULL : 0ULL;
        uint64_t f_wtp = (po[6ULL + C + c_ref] >= wtp_thresh_pct) ? 1ULL : 0ULL;
        uint64_t f_both = (f_ftc & f_wtp);
        n_ftc += f_ftc;
        n_wtp += f_wtp;
        n_both += f_both;
        pair_flags[p] = f_ftc | (f_wtp << 1) | (f_both << 2);
    }

    *out_P = P;
    *out_n_ftc = n_ftc;
    *out_n_wtp = n_wtp;
    *out_n_both = n_both;
    *out_n_mono_zips = n_mono_zips;
    *out_total_discharges = total_discharges;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const char *in_path = argv[1];
    const char *out_path = argv[2];

    int fd = open(in_path, O_RDONLY);
    if (fd < 0) return 2;
    struct stat st_in;
    if (fstat(fd, &st_in) != 0) {
        close(fd);
        return 2;
    }
    off_t fsize_off = lseek(fd, 0, SEEK_END);
    if (fsize_off < (off_t)sizeof(InHeader)) {
        close(fd);
        return 2;
    }
    size_t fsize = (size_t)fsize_off;

    /* Fast-fail exact path check; authoritative TOCTOU-free fstat(out_fd) happens before ftruncate */
    if (strcmp(in_path, out_path) == 0) {
        close(fd);
        return 4;
    }

    const uint8_t *in_buf = (const uint8_t *)mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (in_buf == MAP_FAILED) {
        close(fd);
        return 2;
    }

    InHeader hdr;
    memcpy(&hdr, in_buf, sizeof(InHeader));
    if (hdr.magic != IN_MAGIC_U64 || hdr.version != 1U || hdr.reserved != 0ULL) return 3;

    uint64_t freq = read_cntfrq();

    if (hdr.mode == 1U) {
        if (hdr.H != 0U || hdr.Z != 0U || hdr.C != 0U || hdr.M == 0U || hdr.M > MAX_LN_M) return 3;
        size_t expected = sizeof(InHeader) + (size_t)hdr.M * sizeof(double);
        if (fsize != expected) return 3;
        const double *x = (const double *)(in_buf + sizeof(InHeader));
        for (uint32_t m = 0; m < hdr.M; m++) {
            if (!is_finite_f64(x[m]) || !(x[m] > 0.0)) return 7;
        }
        size_t out_bytes = sizeof(OutHeader) + (size_t)hdr.M * sizeof(double);
        uint8_t *out_buf = (uint8_t *)alloc_anon(out_bytes);
        double *y = (double *)(out_buf + sizeof(OutHeader));

        uint64_t t0 = read_ticks();
        uint32_t m = 0;
        for (; m + 1U < hdr.M; m += 2U) {
            float64x2_t vx = vld1q_f64(x + m);
            vst1q_f64(y + m, neon_ln_2d(vx));
        }
        if (m < hdr.M) {
            float64x2_t vx = {x[m], 1.0};
            y[m] = vgetq_lane_f64(neon_ln_2d(vx), 0);
        }
        uint64_t t1 = read_ticks();
        uint64_t ticks = t1 - t0;

        check_all_finite_or_exit(y, hdr.M);

        OutHeader oh;
        memset(&oh, 0, sizeof(oh));
        oh.magic = OUT_MAGIC_U64;
        oh.version = 1U;
        oh.mode = 1U;
        oh.M = hdr.M;
        oh.ticks = ticks;
        oh.cntfrq_hz = freq;
        memcpy(out_buf, &oh, sizeof(oh));
        write_all_checked_or_exit(out_path, out_buf, out_bytes, st_in.st_dev, st_in.st_ino);
        close(fd);
        printf("hospwtp_ln_ok M=%u ticks=%llu cntfrq=%llu ns=%llu\n",
               hdr.M, (unsigned long long)ticks, (unsigned long long)freq,
               (unsigned long long)ticks_to_ns(ticks, freq));
        return 0;
    }

    if (hdr.mode != 0U) return 3;
    if (hdr.H == 0U || hdr.H > MAX_H || hdr.Z == 0U || hdr.Z > MAX_Z ||
        hdr.M == 0U || hdr.M > MAX_M || hdr.C == 0U || hdr.C > MAX_C) {
        return 3;
    }

    size_t zip_off_bytes = (((size_t)hdr.Z + 1U) * 4U + 7U) & ~7ULL;
    size_t row_hosp_bytes = ((size_t)hdr.M * 4U + 7U) & ~7ULL;
    size_t expected = sizeof(InHeader) + (size_t)hdr.C * 8U + zip_off_bytes + row_hosp_bytes + (size_t)hdr.M * 8U;
    if (fsize != expected) return 3;

    if (!is_finite_f64(hdr.wtp_thresh_pct) || !(hdr.wtp_thresh_pct >= 0.0) ||
        !is_finite_f64(hdr.hhi_post_thresh) || !(hdr.hhi_post_thresh >= 0.0) ||
        !is_finite_f64(hdr.dhhi_thresh) || !(hdr.dhhi_thresh >= 0.0)) {
        return 7;
    }

    size_t off = sizeof(InHeader);
    const double *s_cap = (const double *)(in_buf + off);
    off += (size_t)hdr.C * 8U;
    const uint32_t *zip_off = (const uint32_t *)(in_buf + off);
    off += zip_off_bytes;
    const uint32_t *row_hosp = (const uint32_t *)(in_buf + off);
    off += row_hosp_bytes;
    const double *row_cases = (const double *)(in_buf + off);

    for (uint32_t c = 0; c < hdr.C; c++) {
        if (!is_finite_f64(s_cap[c]) || !(s_cap[c] > 0.0) || !(s_cap[c] < 1.0)) return 7;
    }
    if (zip_off[0] != 0U || zip_off[hdr.Z] != hdr.M) return 7;

    uint64_t E = 0;
    for (uint32_t z = 0; z < hdr.Z; z++) {
        uint32_t s0 = zip_off[z];
        uint32_t s1 = zip_off[z + 1U];
        if (s1 <= s0 || s1 > hdr.M) return 7;
        uint64_t k = (uint64_t)(s1 - s0);
        E += (k * (k - 1ULL)) / 2ULL;
        if (E > MAX_E) return 3;
        uint32_t prev_h = 0;
        for (uint32_t m = s0; m < s1; m++) {
            uint32_t h = row_hosp[m];
            if (h >= hdr.H) return 7;
            if (m > s0 && h <= prev_h) return 7;
            prev_h = h;
            double q = row_cases[m];
            if (!is_finite_f64(q) || !(q > 0.0)) return 7;
        }
    }

    uint64_t H = hdr.H;
    uint64_t Z = hdr.Z;
    uint64_t M = hdr.M;
    uint64_t C = hdr.C;
    uint64_t hosp_stride = 2ULL + C;
    uint64_t pair_stride = 6ULL + 2ULL * C;

    uint64_t max_pairs_h = (H * (H - 1ULL)) / 2ULL;
    uint64_t P_cap = (E < max_pairs_h) ? E : max_pairs_h;
    uint64_t T = 16ULL;
    unsigned log2_T = 4U;
    uint64_t target_T = (P_cap * 2ULL > 16ULL) ? (P_cap * 2ULL) : 16ULL;
    while (T < target_T) {
        T <<= 1;
        log2_T++;
    }
    uint64_t ht_mask = T - 1ULL;
    unsigned ht_shift = 64U - log2_T;

    double *row_N = (double *)alloc_anon(M * sizeof(double));
    double *row_s = (double *)alloc_anon(M * sizeof(double));
    double *hosp_hhi_num = (double *)alloc_anon(H * sizeof(double));
    double *hosp_out = (double *)alloc_anon(H * hosp_stride * sizeof(double));
    HashSlot *ht = (HashSlot *)alloc_anon(T * sizeof(HashSlot));
    uint32_t *pair_ids = (uint32_t *)alloc_anon((P_cap > 0 ? P_cap : 1ULL) * 2ULL * sizeof(uint32_t));
    uint64_t *pair_flags = (uint64_t *)alloc_anon((P_cap > 0 ? P_cap : 1ULL) * sizeof(uint64_t));
    double *pair_out = (double *)alloc_anon((P_cap > 0 ? P_cap : 1ULL) * pair_stride * sizeof(double));

    /* ================= TIMED COMPUTE REGION ================= */
    uint64_t P = 0;
    uint64_t n_ftc = 0;
    uint64_t n_wtp = 0;
    uint64_t n_both = 0;
    uint64_t n_mono_zips = 0;
    double total_discharges = 0.0;

    uint64_t t0 = read_ticks();
    run_screen_neon(
        H,
        Z,
        M,
        C,
        hosp_stride,
        pair_stride,
        ht_mask,
        ht_shift,
        hdr.wtp_thresh_pct,
        hdr.hhi_post_thresh,
        hdr.dhhi_thresh,
        s_cap,
        zip_off,
        row_hosp,
        row_cases,
        row_N,
        row_s,
        hosp_hhi_num,
        hosp_out,
        ht,
        pair_ids,
        pair_flags,
        pair_out,
        &P,
        &n_ftc,
        &n_wtp,
        &n_both,
        &n_mono_zips,
        &total_discharges
    );
    uint64_t t1 = read_ticks();
    uint64_t ticks = t1 - t0;
    /* ================= END TIMED COMPUTE REGION ================= */

    /* Post-compute IEEE-754 finiteness audit before serialization (exit 7 on any Inf/NaN) */
    if (!is_finite_f64(total_discharges)) return 7;
    check_all_finite_or_exit(hosp_out, (size_t)(H * hosp_stride));
    check_all_finite_or_exit(pair_out, (size_t)(P * pair_stride));

    size_t hosp_bytes = (size_t)(H * hosp_stride) * sizeof(double);
    size_t pids_bytes = (size_t)(P * 2ULL) * sizeof(uint32_t);
    size_t pflg_bytes = (size_t)P * sizeof(uint64_t);
    size_t pout_bytes = (size_t)(P * pair_stride) * sizeof(double);
    size_t total_out = sizeof(OutHeader) + hosp_bytes + pids_bytes + pflg_bytes + pout_bytes;

    uint8_t *out_buf = (uint8_t *)alloc_anon(total_out);
    OutHeader oh;
    memset(&oh, 0, sizeof(oh));
    oh.magic = OUT_MAGIC_U64;
    oh.version = 1U;
    oh.mode = 0U;
    oh.H = (uint32_t)H;
    oh.Z = (uint32_t)Z;
    oh.M = (uint32_t)M;
    oh.C = (uint32_t)C;
    oh.P = P;
    oh.E = E;
    oh.ticks = ticks;
    oh.cntfrq_hz = freq;
    oh.n_ftc_flagged = n_ftc;
    oh.n_wtp_flagged = n_wtp;
    oh.n_both_flagged = n_both;
    oh.n_mono_zips = n_mono_zips;
    oh.total_discharges = total_discharges;
    oh.hosp_stride = hosp_stride;
    oh.pair_stride = pair_stride;

    size_t woff = 0;
    memcpy(out_buf + woff, &oh, sizeof(oh));
    woff += sizeof(oh);
    memcpy(out_buf + woff, hosp_out, hosp_bytes);
    woff += hosp_bytes;
    if (pids_bytes > 0) {
        memcpy(out_buf + woff, pair_ids, pids_bytes);
        woff += pids_bytes;
        memcpy(out_buf + woff, pair_flags, pflg_bytes);
        woff += pflg_bytes;
        memcpy(out_buf + woff, pair_out, pout_bytes);
    }

    write_all_checked_or_exit(out_path, out_buf, total_out, st_in.st_dev, st_in.st_ino);
    close(fd);
    printf("hospwtp_ok H=%llu Z=%llu M=%llu P=%llu ftc=%llu wtp=%llu ticks=%llu cntfrq=%llu ns=%llu\n",
           (unsigned long long)H, (unsigned long long)Z, (unsigned long long)M,
           (unsigned long long)P, (unsigned long long)n_ftc, (unsigned long long)n_wtp,
           (unsigned long long)ticks, (unsigned long long)freq,
           (unsigned long long)ticks_to_ns(ticks, freq));
    return 0;
}
