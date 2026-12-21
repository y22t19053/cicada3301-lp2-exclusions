// ---------------- KERNEL 3: TeX/PGF (a=69621) + lcg.sty + random.tex (full 2^31) ----------------
__kernel void kernel_tex_lehmer(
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
    if (seed >= 2147483647u) return;

    int pgf_r[NR], pm_r[NR];
    int z = (int)seed;
    for (int k = 0; k < NR; k++) {
        int hi = z / 30845;
        int lo = z - 30845 * hi;
        int zz = 69621 * lo - 23902 * hi;
        if (zz < 0) zz += 2147483647;
        z = zz;
        pgf_r[k] = z;
    }
    int zp = (int)seed;
    for (int k = 0; k < NR; k++) {
        int hi = zp / 127773;
        int lo = zp - 127773 * hi;
        int zz = 16807 * lo - 2836 * hi;
        if (zz < 0) zz += 2147483647;
        zp = zz;
        pm_r[k] = zp;
    }

    uchar E[NR];
    for (int m = 29; m <= 37; m++) {
        int lim_lcg = m * (2147483647 / m);
        int B_rtex = 2147483645 / m;
        for (int red = 0; red < 4; red++) {
            int n = 0, last = -1, k = 0;
            while (k < NR && n < 5) {
                int x;
                if (red == 0) {
                    x = pgf_r[k++] % m;
                } else if (red == 1) {
                    long t = (long)(pgf_r[k++] % 100001);
                    long sp = (t * 65536L + 50000L) / 100000L;
                    x = (int)((sp * (long)m) / 65536L);
                    if (x >= m) x = m - 1;
                } else if (red == 2) {
                    int r = pm_r[k++];
                    if (r > lim_lcg) continue;
                    x = r % m;
                } else {
                    int r = pm_r[k++];
                    if (r <= 0) continue;
                    x = (r - 1) / B_rtex;
                    if (x >= m) continue;
                }
                if (x == last) continue;
                last = x;
                if (x < 29) E[n++] = (uchar)x;
            }
            if (n == 5) {
                uint c = code5_u8(E);
                if (bits[c >> 3] & (uchar)(1u << (c & 7u))) {
                    while (k < NR) {
                        int x;
                        if (red == 0) x = pgf_r[k++] % m;
                        else if (red == 1) {
                            long t = (long)(pgf_r[k++] % 100001);
                            long sp = (t * 65536L + 50000L) / 100000L;
                            x = (int)((sp * (long)m) / 65536L);
                            if (x >= m) x = m - 1;
                        } else if (red == 2) {
                            int r = pm_r[k++]; if (r > lim_lcg) continue; x = r % m;
                        } else {
                            int r = pm_r[k++]; if (r <= 0) continue; x = (r - 1) / B_rtex; if (x >= m) continue;
                        }
                        if (x == last) continue;
                        last = x;
                        if (x < 29) E[n++] = (uchar)x;
                    }
                    check_emitted(seed, 4, m, red, 0, E, n, bits, head, nxt, T, TN, hit_count, max_run_out, prefilter_lo, hits, max_hits);
                }
            }
            if (m == 29) {
                int nd = 0, kd = 0;
                while (kd < NR && nd < 5) {
                    int x;
                    if (red == 0) x = pgf_r[kd++] % 29;
                    else if (red == 1) {
                        long t = (long)(pgf_r[kd++] % 100001);
                        long sp = (t * 65536L + 50000L) / 100000L;
                        x = (int)((sp * 29L) / 65536L);
                        if (x >= 29) x = 28;
                    } else if (red == 2) {
                        int r = pm_r[kd++]; if (r > lim_lcg) continue; x = r % 29;
                    } else {
                        int r = pm_r[kd++]; if (r <= 0) continue; x = (r - 1) / B_rtex; if (x >= 29) continue;
                    }
                    E[nd++] = (uchar)x;
                }
                if (nd == 5) {
                    uint c2 = code5_u8(E);
                    if (bits[c2 >> 3] & (uchar)(1u << (c2 & 7u))) {
                        while (kd < NR) {
                            int x;
                            if (red == 0) x = pgf_r[kd++] % 29;
                            else if (red == 1) {
                                long t = (long)(pgf_r[kd++] % 100001);
                                long sp = (t * 65536L + 50000L) / 100000L;
                                x = (int)((sp * 29L) / 65536L);
                                if (x >= 29) x = 28;
                            } else if (red == 2) {
                                int r = pm_r[kd++]; if (r > lim_lcg) continue; x = r % 29;
                            } else {
                                int r = pm_r[kd++]; if (r <= 0) continue; x = (r - 1) / B_rtex; if (x >= 29) continue;
                            }
                            E[nd++] = (uchar)x;
                        }
                        check_emitted(seed, 4, 29, red, 1, E, nd, bits, head, nxt, T, TN, hit_count, max_run_out, prefilter_lo, hits, max_hits);
                    }
                }
            }
        }
    }
}

// ---------------- KERNEL 4: pdfTeX \pdfuniformdeviate (Knuth 55-lag, full 2^28) ----------------
inline void pdftex_step(int *r) {
    for (int k = 0; k < 24; k++) {
        int x = r[k] - r[k + 31];
        if (x < 0) x += (1 << 28);
        r[k] = x;
    }
    for (int k = 24; k < 55; k++) {
        int x = r[k] - r[k - 24];
        if (x < 0) x += (1 << 28);
        r[k] = x;
    }
}

__kernel void kernel_tex_pdftex(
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
    if (seed >= (1u << 28)) return;

    int r[55];
    int j = (int)seed;
    int k = 1;
    for (int i = 0; i < 55; i++) {
        int jj = k;
        k = j - k;
        j = jj;
        if (k < 0) k += (1 << 28);
        r[(i * 21) % 55] = j;
    }
    pdftex_step(r);
    pdftex_step(r);
    pdftex_step(r);

    int raw[NR];
    int jr = 54;
    for (int t = 0; t < NR; t++) {
        if (jr == 0) { pdftex_step(r); jr = 54; }
        else { jr--; }
        raw[t] = r[jr];
    }

    uchar E[NR];
    for (int m = 29; m <= 37; m++) {
        int n = 0, last = -1;
        for (int t = 0; t < NR; t++) {
            int y = (int)(((long)m * (long)raw[t] + (1L << 27)) >> 28);
            if (y == m) y = 0;
            if (y == last) continue;
            last = y;
            if (y < 29) E[n++] = (uchar)y;
        }
        check_emitted(seed, 5, m, 0, 0, E, n, bits, head, nxt, T, TN, hit_count, max_run_out, prefilter_lo, hits, max_hits);
        if (m == 29) {
            for (int t = 0; t < NR; t++) {
                int y = (int)(((long)29 * (long)raw[t] + (1L << 27)) >> 28);
                if (y == 29) y = 0;
                E[t] = (uchar)y;
            }
            check_emitted(seed, 5, 29, 0, 1, E, NR, bits, head, nxt, T, TN, hit_count, max_run_out, prefilter_lo, hits, max_hits);
        }
    }
}

// ---------------- KERNEL 5: Lua (5.1/5.2 glibc), LuaJIT TW223, mawk/gawk (full 2^32) ----------------
inline ulong luajit_step(ulong *u) {
    ulong z, r = 0;
    z = u[0]; z = (((z << 31) ^ z) >> 45) ^ ((z & 0xfffffffffffffffeUL) << 18); r ^= z; u[0] = z;
    z = u[1]; z = (((z << 19) ^ z) >> 30) ^ ((z & 0xffffffffffffffc0UL) << 28); r ^= z; u[1] = z;
    z = u[2]; z = (((z << 24) ^ z) >> 48) ^ ((z & 0xfffffffffffffe00UL) <<  7); r ^= z; u[2] = z;
    z = u[3]; z = (((z << 21) ^ z) >> 39) ^ ((z & 0xfffffffffffe0000UL) <<  8); r ^= z; u[3] = z;
    return (r & 0x000fffffffffffffUL) | 0x3ff0000000000000UL;
}

__kernel void kernel_lua_awk(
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

    ulong lj_u[4];
    {
        uint rmask = 0x11090601u;
        double d = (double)seed;
        for (int i = 0; i < 4; i++) {
            uint mbit = 1u << (rmask & 255u);
            rmask >>= 8;
            d = d * 3.14159265358979323846 + 2.7182818284590452354;
            ulong u64 = as_ulong(d);
            if (u64 < (ulong)mbit) u64 += (ulong)mbit;
            lj_u[i] = u64;
        }
        for (int i = 0; i < 10; i++) luajit_step(lj_u);
    }
    double lj_d[NR];
    for (int k = 0; k < NR; k++) {
        lj_d[k] = as_double(luajit_step(lj_u)) - 1.0;
    }

    uint mawk_r[NR];
    {
        ulong s = seed % 2147483647u;
        if (s == 0) s = 1;
        for (int k = 0; k < NR; k++) {
            s = (s * 16807ul) % 2147483647ul;
            mawk_r[k] = (uint)s;
        }
    }

    uint gl_r[NR];
    {
        uint s = (seed == 0) ? 1u : seed;
        int buf[34];
        int word = (int)s;
        buf[0] = word;
        for (int i = 1; i < 31; i++) {
            int hi = word / 127773;
            int lo = word - hi * 127773;
            word = 16807 * lo - 2836 * hi;
            if (word < 0) word += 2147483647;
            buf[i] = word;
        }
        buf[31] = buf[0]; buf[32] = buf[1]; buf[33] = buf[2];
        int p31 = 3, p3 = 31, pw = 0;
        for (int i = 34; i < 344 + NR; i++) {
            uint v = (uint)buf[p31] + (uint)buf[p3];
            buf[pw] = (int)v;
            if (i >= 344) gl_r[i - 344] = v >> 1;
            if (++p31 == 34) p31 = 0;
            if (++p3 == 34) p3 = 0;
            if (++pw == 34) pw = 0;
        }
    }

    uchar E[NR];
    for (int m = 29; m <= 37; m++) {
        for (int red = 0; red < 4; red++) {
            int n = 0, last = -1, k = 0;
            while (k < NR && n < 5) {
                int x;
                if (red == 0) x = (int)(lj_d[k++] * (double)m);
                else if (red == 1) { x = (int)(((double)mawk_r[k++] / 2147483647.0) * (double)m); if (x >= m) x = 0; }
                else if (red == 2) { uint rr = gl_r[k++] % 2147483647u; x = (int)(((double)rr / 2147483647.0) * (double)m); }
                else x = (int)(((ulong)gl_r[k++] * (ulong)m) >> 31);
                if (x == last) continue;
                last = x;
                if (x < 29) E[n++] = (uchar)x;
            }
            if (n == 5) {
                uint c = code5_u8(E);
                if (bits[c >> 3] & (uchar)(1u << (c & 7u))) {
                    while (k < NR) {
                        int x;
                        if (red == 0) x = (int)(lj_d[k++] * (double)m);
                        else if (red == 1) { x = (int)(((double)mawk_r[k++] / 2147483647.0) * (double)m); if (x >= m) x = 0; }
                        else if (red == 2) { uint rr = gl_r[k++] % 2147483647u; x = (int)(((double)rr / 2147483647.0) * (double)m); }
                        else x = (int)(((ulong)gl_r[k++] * (ulong)m) >> 31);
                        if (x == last) continue;
                        last = x;
                        if (x < 29) E[n++] = (uchar)x;
                    }
                    check_emitted(seed, 6, m, red, 0, E, n, bits, head, nxt, T, TN, hit_count, max_run_out, prefilter_lo, hits, max_hits);
                }
            }
            if (m == 29) {
                for (int j = 0; j < 5; j++) {
                    int x;
                    if (red == 0) x = (int)(lj_d[j] * 29.0);
                    else if (red == 1) { x = (int)(((double)mawk_r[j] / 2147483647.0) * 29.0); if (x >= 29) x = 0; }
                    else if (red == 2) { uint rr = gl_r[j] % 2147483647u; x = (int)(((double)rr / 2147483647.0) * 29.0); }
                    else x = (int)(((ulong)gl_r[j] * 29ul) >> 31);
                    E[j] = (uchar)x;
                }
                uint c2 = code5_u8(E);
                if (bits[c2 >> 3] & (uchar)(1u << (c2 & 7u))) {
                    for (int j = 5; j < NR; j++) {
                        int x;
                        if (red == 0) x = (int)(lj_d[j] * 29.0);
                        else if (red == 1) { x = (int)(((double)mawk_r[j] / 2147483647.0) * 29.0); if (x >= 29) x = 0; }
                        else if (red == 2) { uint rr = gl_r[j] % 2147483647u; x = (int)(((double)rr / 2147483647.0) * 29.0); }
                        else x = (int)(((ulong)gl_r[j] * 29ul) >> 31);
                        E[j] = (uchar)x;
                    }
                    check_emitted(seed, 6, 29, red, 1, E, NR, bits, head, nxt, T, TN, hit_count, max_run_out, prefilter_lo, hits, max_hits);
                }
            }
        }
    }
}
