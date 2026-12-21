// c12_kernels.cl - RTX 4060 OpenCL Full-2^32 PRNG Sweep Kernels for Cicada 3301 LP2 (Challenge C12)
// Register-optimized (in-place state buffer + uchar E[64]) and bit-exact IEEE-754 / 64-bit integer arithmetic.

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

#define NR 64
#define MIN_LOG_RUN 10

typedef struct {
    uint seed;
    uint packed_meta; // [0..7]=m, [8..11]=red, [12]=direct, [13]=atbash, [14..17]=subgen, [18..25]=run_len
    int  pos;
    int  emitted_len;
} HitRecord;

inline uint code5_u8(const uchar *e) {
    return ((((uint)e[0] * 29u + (uint)e[1]) * 29u + (uint)e[2]) * 29u + (uint)e[3]) * 29u + (uint)e[4];
}

inline void check_emitted(
    uint seed, int subgen, int m, int red, int direct,
    const uchar *E, int n,
    __global const uchar *bits,
    __global const int *head,
    __global const int *nxt,
    __global const int *T,
    int TN,
    __global volatile int *hit_count,
    __global volatile int *max_run_out,
    __global volatile uint *prefilter_lo,
    __global HitRecord *hits,
    int max_hits
) {
    if (n < 5) return;
    uint c = code5_u8(E);
    if (!(bits[c >> 3] & (uchar)(1u << (c & 7u)))) return;

    atomic_inc(prefilter_lo);

    for (int atb = 0; atb < 2; atb++) {
        uchar a5[5];
        for (int j = 0; j < 5; j++) a5[j] = atb ? (uchar)(28 - (int)E[j]) : E[j];
        uint ca = code5_u8(a5);
        for (int p = head[ca]; p >= 0; p = nxt[p]) {
            int k = 0;
            while (k < n && (p + k) < TN) {
                int tv = atb ? (28 - T[p + k]) : T[p + k];
                if (tv != (int)E[k]) break;
                k++;
            }
            if (k > *max_run_out) {
                atomic_max(max_run_out, k);
            }
            if (k >= MIN_LOG_RUN) {
                int idx = atomic_inc(hit_count);
                if (idx < max_hits) {
                    HitRecord rec;
                    rec.seed = seed;
                    rec.packed_meta = ((uint)m & 0xFFu)
                                    | (((uint)red & 0xFu) << 8)
                                    | (((uint)direct & 1u) << 12)
                                    | (((uint)atb & 1u) << 13)
                                    | (((uint)subgen & 0xFu) << 14)
                                    | (((uint)k & 0xFFu) << 18);
                    rec.pos = p;
                    rec.emitted_len = n;
                    hits[idx] = rec;
                }
            }
        }
    }
}

// ---------------- KERNEL 0: Standard MT19937 init_genrand(seed) ----------------
__kernel void kernel_mt19937_std(
    ulong seed_base,
    ulong seed_count,
    __global const uchar *bits,
    __global const int *head,
    __global const int *nxt,
    __global const int *T,
    int TN,
    __global volatile int *hit_count,
    __global volatile int *max_run_out,
    __global volatile uint *prefilter_lo,
    __global HitRecord *hits,
    int max_hits
) {
    ulong gid = get_global_id(0);
    if (gid >= seed_count) return;
    uint seed = (uint)(seed_base + gid);

    uint buf[NR + 1];
    buf[0] = seed;
    uint prev = seed;
    for (int i = 1; i <= NR; i++) {
        prev = 1812433253u * (prev ^ (prev >> 30)) + (uint)i;
        buf[i] = prev;
    }
    for (int i = NR + 1; i < 397; i++) {
        prev = 1812433253u * (prev ^ (prev >> 30)) + (uint)i;
    }
    for (int kk = 0; kk < NR; kk++) {
        prev = 1812433253u * (prev ^ (prev >> 30)) + (uint)(397 + kk);
        uint y = (buf[kk] & 0x80000000u) | (buf[kk + 1] & 0x7fffffffu);
        uint z = prev ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        z ^= (z >> 11);
        z ^= (z << 7) & 0x9d2c5680u;
        z ^= (z << 15) & 0xefc60000u;
        z ^= (z >> 18);
        buf[kk] = z; // overwrite in-place: buf[kk+1] has not been overwritten yet!
    }

    uchar E[NR];
    for (int m = 29; m <= 37; m++) {
        uint mask = (m <= 32) ? 31u : 63u;
        for (int red = 0; red < 3; red++) {
            int n = 0, last = -1, k = 0;
            while (k < NR && n < 5) {
                uint r = buf[k++];
                int x;
                if (red == 0) x = (int)(r % (uint)m);
                else if (red == 1) x = (int)(((ulong)r * (ulong)m) >> 32);
                else { x = (int)(r & mask); if (x >= m) continue; }
                if (x == last) continue;
                last = x;
                if (x < 29) E[n++] = (uchar)x;
            }
            if (n == 5) {
                uint c = code5_u8(E);
                if (bits[c >> 3] & (uchar)(1u << (c & 7u))) {
                    while (k < NR) {
                        uint r = buf[k++];
                        int x;
                        if (red == 0) x = (int)(r % (uint)m);
                        else if (red == 1) x = (int)(((ulong)r * (ulong)m) >> 32);
                        else { x = (int)(r & mask); if (x >= m) continue; }
                        if (x == last) continue;
                        last = x;
                        if (x < 29) E[n++] = (uchar)x;
                    }
                    check_emitted(seed, 0, m, red, 0, E, n, bits, head, nxt, T, TN, hit_count, max_run_out, prefilter_lo, hits, max_hits);
                }
            }
            if (m == 29) {
                int nd = 0, kd = 0;
                while (kd < NR && nd < 5) {
                    uint r = buf[kd++];
                    int x;
                    if (red == 0) x = (int)(r % 29u);
                    else if (red == 1) x = (int)(((ulong)r * 29ul) >> 32);
                    else { x = (int)(r & 31u); if (x >= 29) continue; }
                    E[nd++] = (uchar)x;
                }
                if (nd == 5) {
                    uint c2 = code5_u8(E);
                    if (bits[c2 >> 3] & (uchar)(1u << (c2 & 7u))) {
                        while (kd < NR) {
                            uint r = buf[kd++];
                            int x;
                            if (red == 0) x = (int)(r % 29u);
                            else if (red == 1) x = (int)(((ulong)r * 29ul) >> 32);
                            else { x = (int)(r & 31u); if (x >= 29) continue; }
                            E[nd++] = (uchar)x;
                        }
                        check_emitted(seed, 0, 29, red, 1, E, nd, bits, head, nxt, T, TN, hit_count, max_run_out, prefilter_lo, hits, max_hits);
                    }
                }
            }
        }
    }
}

// ---------------- KERNEL 1: PHP mt_rand (legacy broken twist & 31-bit standard twist) ----------------
__kernel void kernel_php_mt(
    ulong seed_base,
    ulong seed_count,
    __global const uchar *bits,
    __global const int *head,
    __global const int *nxt,
    __global const int *T,
    int TN,
    __global volatile int *hit_count,
    __global volatile int *max_run_out,
    __global volatile uint *prefilter_lo,
    __global HitRecord *hits,
    int max_hits
) {
    ulong gid = get_global_id(0);
    if (gid >= seed_count) return;
    uint seed = (uint)(seed_base + gid);

    uint low[NR + 1];
    low[0] = seed;
    uint prev = seed;
    for (int i = 1; i <= NR; i++) {
        prev = 1812433253u * (prev ^ (prev >> 30)) + (uint)i;
        low[i] = prev;
    }
    for (int i = NR + 1; i < 397; i++) {
        prev = 1812433253u * (prev ^ (prev >> 30)) + (uint)i;
    }
    uint r31_php[NR], r31_std[NR];
    for (int kk = 0; kk < NR; kk++) {
        prev = 1812433253u * (prev ^ (prev >> 30)) + (uint)(397 + kk);
        uint u = low[kk], v = low[kk + 1];
        uint y = (u & 0x80000000u) | (v & 0x7fffffffu);

        uint zp = prev ^ (y >> 1) ^ ((u & 1u) ? 0x9908b0dfu : 0u);
        zp ^= (zp >> 11); zp ^= (zp << 7) & 0x9d2c5680u; zp ^= (zp << 15) & 0xefc60000u; zp ^= (zp >> 18);
        r31_php[kk] = zp >> 1;

        uint zs = prev ^ (y >> 1) ^ ((v & 1u) ? 0x9908b0dfu : 0u);
        zs ^= (zs >> 11); zs ^= (zs << 7) & 0x9d2c5680u; zs ^= (zs << 15) & 0xefc60000u; zs ^= (zs >> 18);
        r31_std[kk] = zs >> 1;
    }

    uchar E[NR];
    for (int mode = 0; mode < 2; mode++) {
        const uint *arr = (mode == 0) ? r31_php : r31_std;
        for (int m = 29; m <= 37; m++) {
            for (int red = 0; red < 2; red++) {
                int n = 0, last = -1, k = 0;
                while (k < NR && n < 5) {
                    uint r = arr[k++];
                    int x = (red == 0) ? (int)(r % (uint)m) : (int)(((ulong)r * (ulong)m) >> 31);
                    if (x == last) continue;
                    last = x;
                    if (x < 29) E[n++] = (uchar)x;
                }
                if (n == 5) {
                    uint c = code5_u8(E);
                    if (bits[c >> 3] & (uchar)(1u << (c & 7u))) {
                        while (k < NR) {
                            uint r = arr[k++];
                            int x = (red == 0) ? (int)(r % (uint)m) : (int)(((ulong)r * (ulong)m) >> 31);
                            if (x == last) continue;
                            last = x;
                            if (x < 29) E[n++] = (uchar)x;
                        }
                        check_emitted(seed, 1 + mode, m, red, 0, E, n, bits, head, nxt, T, TN, hit_count, max_run_out, prefilter_lo, hits, max_hits);
                    }
                }
                if (m == 29) {
                    for (int j = 0; j < 5; j++) {
                        uint r = arr[j];
                        E[j] = (uchar)((red == 0) ? (r % 29u) : (((ulong)r * 29ul) >> 31));
                    }
                    uint c2 = code5_u8(E);
                    if (bits[c2 >> 3] & (uchar)(1u << (c2 & 7u))) {
                        for (int j = 5; j < NR; j++) {
                            uint r = arr[j];
                            E[j] = (uchar)((red == 0) ? (r % 29u) : (((ulong)r * 29ul) >> 31));
                        }
                        check_emitted(seed, 1 + mode, 29, red, 1, E, NR, bits, head, nxt, T, TN, hit_count, max_run_out, prefilter_lo, hits, max_hits);
                    }
                }
            }
        }
    }
}

// ---------------- KERNEL 2: CPython 3 random.seed(int) + randrange(m) ----------------
__kernel void kernel_cpython3(
    ulong seed_base,
    ulong seed_count,
    __constant const uint *MTBASE,
    __global const uchar *bits,
    __global const int *head,
    __global const int *nxt,
    __global const int *T,
    int TN,
    __global volatile int *hit_count,
    __global volatile int *max_run_out,
    __global volatile uint *prefilter_lo,
    __global HitRecord *hits,
    int max_hits
) {
    ulong gid = get_global_id(0);
    if (gid >= seed_count) return;
    uint seed = (uint)(seed_base + gid);

    uint mt[624];
    for (int idx = 0; idx < 624; idx++) mt[idx] = MTBASE[idx];
    int i = 1;
    for (int k = 624; k > 0; k--) {
        mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525u)) + seed;
        if (++i >= 624) { mt[0] = mt[623]; i = 1; }
    }
    for (int k = 623; k > 0; k--) {
        mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941u)) - (uint)i;
        if (++i >= 624) { mt[0] = mt[623]; i = 1; }
    }
    mt[0] = 0x80000000u;

    uint raw[NR];
    for (int kk = 0; kk < NR; kk++) {
        uint y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
        uint z = mt[kk + 397] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        z ^= (z >> 11);
        z ^= (z << 7) & 0x9d2c5680u;
        z ^= (z << 15) & 0xefc60000u;
        z ^= (z >> 18);
        raw[kk] = z;
    }

    uchar E[NR];
    for (int m = 29; m <= 37; m++) {
        uint shift = (m < 32) ? 27u : 26u;
        int n = 0, last = -1, k = 0;
        while (k < NR && n < 5) {
            int x = (int)(raw[k++] >> shift);
            if (x >= m) continue;
            if (x == last) continue;
            last = x;
            if (x < 29) E[n++] = (uchar)x;
        }
        if (n == 5) {
            uint c = code5_u8(E);
            if (bits[c >> 3] & (uchar)(1u << (c & 7u))) {
                while (k < NR) {
                    int x = (int)(raw[k++] >> shift);
                    if (x >= m) continue;
                    if (x == last) continue;
                    last = x;
                    if (x < 29) E[n++] = (uchar)x;
                }
                check_emitted(seed, 3, m, 0, 0, E, n, bits, head, nxt, T, TN, hit_count, max_run_out, prefilter_lo, hits, max_hits);
            }
        }
        if (m == 29) {
            int nd = 0, kd = 0;
            while (kd < NR && nd < 5) {
                int x = (int)(raw[kd++] >> 27u);
                if (x >= 29) continue;
                E[nd++] = (uchar)x;
            }
            if (nd == 5) {
                uint c2 = code5_u8(E);
                if (bits[c2 >> 3] & (uchar)(1u << (c2 & 7u))) {
                    while (kd < NR) {
                        int x = (int)(raw[kd++] >> 27u);
                        if (x >= 29) continue;
                        E[nd++] = (uchar)x;
                    }
                    check_emitted(seed, 3, 29, 0, 1, E, nd, bits, head, nxt, T, TN, hit_count, max_run_out, prefilter_lo, hits, max_hits);
                }
            }
        }
    }
}

