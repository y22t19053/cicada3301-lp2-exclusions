"""Stage-2 Multi-Register & Exact Hidden-Imputation 4-Gram Beam Adjudicator (Track 1A & 1B).

1. Refines any Stage-1 Top-K hit against its local key slice using an exact hidden-rune 4-gram beam:
   - On V-DELETE (`d_hidden >= 1`), marginalizes over all 29 deleted runes `q in 0..28` via
     `logsumexp_q [log P4(q | h3) + log P4(p | h2, q)]` and carries forward the MAP imputed 3-gram!
   - On V-SILENT (`M in 35..37`), restricts hidden symbols at silent position `j-1` strictly to the
     5..7 algebraically possible pre-images `{dec_M(c_sil, K[j-1]) < 30 : c_sil in 29..M-1}`!
2. Adjudicates refined plaintext via:
   - Official 12-register `panel-R36` (`verify_solution.py` / `adjudicate.adjudicate` + `bars_v3.bar_v3`),
   - Official English quadgram scorer (`lp.score.default()` + `benchmark/null.py::threshold_for`),
   - Calibrated East-Asian / Sanskrit phonetic 4-gram scorer (`ea_z`),
   - Joint generative channel-prior z-gate (`stage1_z_full >= z1_bonf_bar`).
"""
import bisect
import json
import math
import os
import sys

import numpy as np

PRIV = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.abspath(os.path.join(PRIV, ".."))
REPO = os.path.join(SCRATCH, "liber-primus-war-room", "cicada3301")
LP_ROOT = os.path.join(REPO, "liber-primus")

for sub in (
    LP_ROOT,
    os.path.join(LP_ROOT, "src"),
    os.path.join(LP_ROOT, "benchmark"),
    os.path.join(LP_ROOT, "analysis", "round11"),
    os.path.join(LP_ROOT, "analysis", "campaign18_skip"),
    os.path.join(LP_ROOT, "analysis", "round34", "I1-v3-null"),
    os.path.join(LP_ROOT, "analysis", "round33", "I1-register-aware-beam"),
):
    if sub not in sys.path:
        sys.path.insert(0, sub)

import verify_solution as VS   # noqa: E402
import null as BNULL           # noqa: E402
from lp import gematria as gp  # noqa: E402
from lp import score as lpscore  # noqa: E402

GP_PRIMES = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
    53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109,
]
TRANS = [gp.IDX_TO_TRANS[i] for i in range(29)]
QUAD_EN = lpscore.default()


class Rune4GramTable:
    """Fast flat rune 1/2/3/4-gram conditional log-probability tables with 1-step & 2-step hidden marginalization."""

    def __init__(self, seq: np.ndarray, alpha_smooth: float = 0.15):
        B = 29
        if len(seq) > 3_500_000:
            seq = seq[:3_500_000]
        k4 = ((seq[:-3] * B + seq[1:-2]) * B + seq[2:-1]) * B + seq[3:]
        cnt4 = np.bincount(k4, minlength=B**4).astype(np.float64) + alpha_smooth
        self.mat4 = np.log(cnt4.reshape(B**3, B) / cnt4.reshape(B**3, B).sum(axis=1, keepdims=True)).astype(np.float32)
        self.logp4 = self.mat4.reshape(-1)

        k3 = (seq[:-2] * B + seq[1:-1]) * B + seq[2:]
        cnt3 = np.bincount(k3, minlength=B**3).astype(np.float64) + 0.3
        self.mat3 = np.log(cnt3.reshape(B**2, B) / cnt3.reshape(B**2, B).sum(axis=1, keepdims=True)).astype(np.float32)

        k2 = seq[:-1] * B + seq[1:]
        c2 = np.bincount(k2, minlength=B**2).astype(np.float64) + 0.5
        p2_cond = c2.reshape(B, B) / c2.reshape(B, B).sum(axis=1, keepdims=True)
        self.logp2 = np.log(p2_cond).astype(np.float32)
        # Exact Markov powers: T^2 (1 hidden), T^3 (2 hidden), T^4 (3 hidden), T^5 (4 hidden)
        t2 = p2_cond @ p2_cond
        t3 = t2 @ p2_cond
        t4 = t3 @ p2_cond
        t5 = t4 @ p2_cond
        self.logp_pow = [
            self.logp2,
            np.log(np.maximum(t2, 1e-12)).astype(np.float32),
            np.log(np.maximum(t3, 1e-12)).astype(np.float32),
            np.log(np.maximum(t4, 1e-12)).astype(np.float32),
            np.log(np.maximum(t5, 1e-12)).astype(np.float32),
        ]

        c1 = np.bincount(seq, minlength=B).astype(np.float64) + 1.0
        self.logp1 = np.log(c1 / c1.sum()).astype(np.float32)
        self._q_idx = np.arange(29, dtype=np.int32)

        rng = np.random.default_rng(330199)
        rnd = rng.integers(0, 29, size=(512, 200), dtype=np.int64)
        rk = ((rnd[:, :-3] * B + rnd[:, 1:-2]) * B + rnd[:, 2:-1]) * B + rnd[:, 3:]
        vals = self.logp4[rk].mean(axis=1)
        self.null_mean = float(vals.mean())
        self.sigma1 = float(vals.std() * math.sqrt(197.0))

    def step_lp(self, h3: int, depth: int, p: int) -> float:
        if depth <= 0:
            return float(self.logp1[p])
        if depth == 1:
            return float(self.logp2[h3 % 29, p])
        if depth == 2:
            return float(self.mat3[h3 % 841, p])
        return float(self.mat4[h3, p])

    def impute_1del(self, h3: int, depth: int, p: int, allowed_q: list[int] | None = None) -> tuple[float, int, int]:
        """Marginalize 1 hidden rune `q` between context `(h3, depth)` and printed rune `p`.
        Returns `(marginal_logp, best_new_h3, new_depth)`.
        """
        if depth <= 0:
            return float(self.logp1[p]), p, 1
        h2 = h3 % 841
        h1 = h3 % 29
        if allowed_q is None:
            lp1 = self.mat4[h3] if depth >= 3 else (self.mat3[h2] if depth == 2 else self.logp2[h1])
            lp2 = self.mat4[h2 * 29 + self._q_idx, p] if depth >= 2 else self.mat3[h1 * 29 + self._q_idx, p]
            tot = lp1 + lp2
            qb = int(tot.argmax())
            mx = float(tot[qb])
            # Exact log-sum-exp marginal probability across all 29 hidden runes
            lse = mx + math.log(float(np.exp(tot - mx).sum()))
            new_h3 = ((h1 * 29 + qb) * 29 + p) % 24389
            return lse, new_h3, min(3, depth + 2)
        else:
            if not allowed_q:
                return -30.0, (h2 * 29 + p) % 24389, min(3, depth + 1)
            qa = np.asarray(allowed_q, dtype=np.int32)
            lp1 = self.mat4[h3, qa] if depth >= 3 else (self.mat3[h2, qa] if depth == 2 else self.logp2[h1, qa])
            lp2 = self.mat4[h2 * 29 + qa, p] if depth >= 2 else self.mat3[h1 * 29 + qa, p]
            # Subtract log(29 / len(qa))? No: uniform key conditional on silent c_sil in 29..M-1 already gives P(q) restricted to qa!
            tot = lp1 + lp2
            idx_b = int(tot.argmax())
            qb = int(qa[idx_b])
            mx = float(tot[idx_b])
            lse = mx + math.log(float(np.exp(tot - mx).sum()))
            new_h3 = ((h1 * 29 + qb) * 29 + p) % 24389
            return lse, new_h3, min(3, depth + 2)

    def score_and_z(self, plain_idx: list[int]) -> tuple[float, float]:
        p = [x for x in plain_idx if 0 <= x < 29]
        if len(p) < 8:
            return -9.9, -5.0
        arr = np.asarray(p, dtype=np.int64)
        B = 29
        k4 = ((arr[:-3] * B + arr[1:-2]) * B + arr[2:-1]) * B + arr[3:]
        sc = float(self.logp4[k4].mean())
        sd = max(1e-4, self.sigma1 / math.sqrt(max(1, len(p) - 3)))
        return sc, (sc - self.null_mean) / sd


class Stage2Adjudicator:
    def __init__(self, corp_path: str, index_path: str):
        self.V, self.BR, self.pan = VS.load_instruments(quiet=True)
        self.A = self.V.A
        self.blob = open(corp_path, "rb").read()
        self.idx_meta = json.load(open(index_path, "r", encoding="utf-8"))
        self.streams = self.idx_meta["streams"]
        self.st_offsets = [st["offset"] for st in self.streams]

        import skipdecode as sk
        arm19 = os.path.join(LP_ROOT, "data", "keys", "armada19")
        en_chunks = []
        for fn in ("aesop_fables.txt", "bacon_novum_organum.txt", "bunyan_pilgrims_progress.txt", "plato_symposium.txt"):
            p = os.path.join(arm19, fn)
            if os.path.exists(p):
                en_chunks.append(np.asarray(sk.eng_to_idx(open(p, encoding="utf-8", errors="ignore").read()), dtype=np.int64))
        self.en_4g = Rune4GramTable(np.concatenate(en_chunks))

        lat_chunks = []
        lat_p = os.path.join(REPO, "challenges", "examples", "c7_latin_aeneid", "source.txt")
        if os.path.exists(lat_p):
            lat_chunks.append(np.asarray(sk.eng_to_idx(open(lat_p, encoding="utf-8", errors="ignore").read()), dtype=np.int64))
        th_p = os.path.join(LP_ROOT, "data", "panels", "testhalves-r36.npz")
        if os.path.exists(th_p):
            lat_chunks.append(np.load(th_p)["LATIN"].astype(np.int64))
        for st in self.streams:
            if "umbris" in st["name"].lower() and not st["name"].endswith(":REV"):
                arr = np.frombuffer(self.blob, dtype=np.uint8, count=st["length"], offset=st["offset"])
                lat_chunks.append(arr[arr < 29].astype(np.int64))
        self.lat_4g = Rune4GramTable(np.concatenate(lat_chunks)) if lat_chunks else self.en_4g

        ea_chunks = []
        for st in self.streams:
            if st["category"] in ("east_asian_rare", "sutra_koan") and not st["name"].endswith(":REV"):
                take = min(int(st["length"] * 0.70), 150_000)
                if take >= 1000:
                    arr = np.frombuffer(self.blob, dtype=np.uint8, count=take, offset=st["offset"])
                    ea_chunks.append(arr[arr < 29].astype(np.int64))
        self.ea_4g = Rune4GramTable(np.concatenate(ea_chunks))

    def stream_containing(self, abs_offset: int) -> dict | None:
        idx = bisect.bisect_right(self.st_offsets, abs_offset) - 1
        if 0 <= idx < len(self.streams):
            st = self.streams[idx]
            if st["offset"] <= abs_offset < st["offset"] + st["length"]:
                return st
        return None

    def refine_beam_4gram(self, cipher: list[int], abs_key_offset: int, ctype: int, M: int,
                          kmap: int, rel: int, atbash: int, profile: int, f_arc: int, beam_w: int = 96) -> list[int]:
        if profile == 1:
            return self._refine_with_lm(cipher, abs_key_offset, ctype, M, kmap, rel, atbash, self.ea_4g, f_arc, beam_w)
        p_en = self._refine_with_lm(cipher, abs_key_offset, ctype, M, kmap, rel, atbash, self.en_4g, f_arc, beam_w)
        p_la = self._refine_with_lm(cipher, abs_key_offset, ctype, M, kmap, rel, atbash, self.lat_4g, f_arc, beam_w)
        p_en29 = [x for x in p_en if 0 <= x < 29]
        p_la29 = [x for x in p_la if 0 <= x < 29]
        if len(p_la29) < 16:
            return p_en
        if len(p_en29) < 16:
            return p_la
        pm_en = float(self.A.adjudicate(p_en29, pan=self.pan)["pmax"])
        pm_la = float(self.A.adjudicate(p_la29, pan=self.pan)["pmax"])
        return p_la if pm_la > pm_en else p_en

    def _refine_with_lm(self, cipher: list[int], abs_key_offset: int, ctype: int, M: int,
                        kmap: int, rel: int, atbash: int, lm: Rune4GramTable, f_arc: int, beam_w: int = 96) -> list[int]:
        """Exact hidden-rune 4-gram beam refinement around Stage-1 key_offset."""
        st = self.stream_containing(abs_key_offset)
        if st is None:
            return []
        st_s, st_e = st["offset"], st["offset"] + st["length"]
        L = len(cipher)
        k_lo = max(st_s, abs_key_offset - 12)
        k_hi = min(st_e, abs_key_offset + int(L * 1.65) + 56)
        K_raw = [int(x) for x in self.blob[k_lo:k_hi]]
        if len(K_raw) < 16:
            return []
        K = [(GP_PRIMES[x] % M) if (ctype == 4 and kmap == 1) else x for x in K_raw]
        KL = len(K)
        A = 30 if ctype == 4 else 29

        def dec_raw_cp(cp: int, k: int) -> int:
            if rel == 0:
                return (cp + M - k) % M
            if rel == 1:
                return (cp + k) % M
            return (k + M - cp) % M

        def dec(c_orig: int, k: int) -> int:
            return dec_raw_cp((28 - c_orig) if atbash else c_orig, k)

        # Precompute admissible silent plaintext symbols {q < 30 : enc_M(q, K[j]) in 29..M-1} at every key pos j!
        silent_preimages = []
        if ctype == 4:
            for kj in K:
                qs = [dec_raw_cp(cs, kj) for cs in range(29, M)]
                has_sp = (29 in qs)
                lets = [q for q in qs if q < 29]
                silent_preimages.append((has_sp, lets))

        q_drop = ((M - 29.0) / M) if ctype == 4 else 0.187
        p_keep = math.log(1.0 - q_drop)
        # Note: when we sum over hidden q via logsumexp_q P(q)*P(p|q), P(q) already sums to ~1 (or ~7/30 on V-SILENT),
        # so the geometric step prior is exact `d * log(q_drop) + log(1 - q_drop)` (for V-DELETE) and `log(1 - q_drop)` on V-SILENT!
        p_del_vdel = [p_keep,
                      math.log(q_drop * (1.0 - q_drop)),
                      math.log((q_drop**2) * (1.0 - q_drop)),
                      math.log((q_drop**3) * (1.0 - q_drop)),
                      math.log((q_drop**4) * (1.0 - q_drop))]
        space_lp = math.log(0.175)
        let_scale_lp = math.log(0.825)

        start_rel = abs_key_offset - k_lo
        beam = []
        for j0 in range(max(2, start_rel - 8), min(KL - 2, start_rel + 10)):
            p = dec(cipher[0], K[j0])
            if p < A:
                if p == 29:
                    beam.append((space_lp, j0, 0, 0, -1, 29))
                else:
                    beam.append((lm.step_lp(0, 0, p) + (let_scale_lp if ctype == 4 else 0.0), j0, p, 1, -1, p))
        if not beam:
            return []

        parents = [[x[4] for x in beam]]
        emits = [[x[5] for x in beam]]
        impute_cache: dict[tuple[int, int, int], tuple[float, int, int]] = {}

        for i in range(1, L):
            c_cur = cipher[i]
            c_prv = cipher[i - 1]
            is_dbl = ((28 - c_cur if atbash else c_cur) == (28 - c_prv if atbash else c_prv))
            f_here = (f_arc != 0) and (c_cur == 0)
            cand_map: dict[tuple[int, int], tuple[float, int, int, int]] = {}

            def push(j_new: int, h3_new: int, dep_new: int, sc_new: float, b_idx: int, sym: int):
                key = (j_new, h3_new if dep_new >= 2 else (dep_new * 1000 + h3_new))
                old = cand_map.get(key)
                if old is None or sc_new > old[0]:
                    cand_map[key] = (sc_new, dep_new, b_idx, sym)

            for bi, (sc, j_prv, h3, dep, _, _) in enumerate(beam):
                if f_here:
                    push(j_prv, (h3 * 29 + 0) % 24389, min(3, dep + 1), sc + lm.step_lp(h3, dep, 0) - 0.25, bi, 0)
                    push(j_prv, h3, dep, sc - 0.35, bi, 30)

                if ctype == 0:
                    steps = [(1, 0.0)]
                    if j_prv + 2 < KL:
                        p2 = dec(c_cur, K[j_prv + 2])
                        if p2 < 29 and dec(c_prv, K[j_prv + 1]) == p2:
                            steps.append((2, -0.207))
                            if j_prv + 3 < KL:
                                p3 = dec(c_cur, K[j_prv + 3])
                                if p3 < 29 and dec(c_prv, K[j_prv + 1]) == p3 and dec(c_prv, K[j_prv + 2]) == p3:
                                    steps.append((3, -0.414))
                    for dj, pen in steps:
                        jn = j_prv + dj
                        if jn < KL:
                            p = dec(c_cur, K[jn])
                            if p < 29:
                                push(jn, (h3 * 29 + p) % 24389, min(3, dep + 1), sc + lm.step_lp(h3, dep, p) + pen, bi, p)
                elif ctype == 1:
                    for dj, pen in ((1, 0.0), (3, -0.207), (5, -0.414)):
                        jn = j_prv + dj
                        if jn >= KL:
                            continue
                        p = dec(c_cur, K[jn])
                        if p >= 29:
                            continue
                        if dj == 3 and dec(c_prv, K[jn - 2]) != p:
                            continue
                        if dj == 5 and (dec(c_prv, K[jn - 4]) != p or dec(c_prv, K[jn - 2]) != p):
                            continue
                        push(jn, (h3 * 29 + p) % 24389, min(3, dep + 1), sc + lm.step_lp(h3, dep, p) + pen, bi, p)
                elif ctype == 2:
                    for dj, pen in ((1, 0.0), (0, -0.207), (-1, -0.414)):
                        jn = j_prv + dj
                        if jn < 0 or jn >= KL:
                            continue
                        p = dec(c_cur, K[jn])
                        if p >= 29:
                            continue
                        if dj <= 0 and (j_prv + 1 >= KL or dec(c_prv, K[j_prv + 1]) != p):
                            continue
                        if dj == -1 and dec(c_prv, K[j_prv]) != p:
                            continue
                        push(jn, (h3 * 29 + p) % 24389, min(3, dep + 1), sc + lm.step_lp(h3, dep, p) + pen, bi, p)
                elif ctype == 3:  # V-DELETE with exact 4-gram hidden-rune marginalization!
                    for dj in (1, 2, 3, 4, 5):
                        jn = j_prv + dj
                        if jn >= KL:
                            continue
                        p = dec(c_cur, K[jn])
                        if p >= 29:
                            continue
                        if dj == 1:
                            if is_dbl:
                                continue
                            push(jn, (h3 * 29 + p) % 24389, min(3, dep + 1), sc + lm.step_lp(h3, dep, p) + p_keep, bi, p)
                        elif dj == 2 and (not is_dbl) and dec(c_prv, K[jn - 1]) == p:
                            push(jn, (h3 * 29 + p) % 24389, min(3, dep + 1), sc + lm.step_lp(h3, dep, p) + p_keep, bi, p)
                        elif dj == 2:
                            ck = (h3, dep, p)
                            imp = impute_cache.get(ck)
                            if imp is None:
                                imp = lm.impute_1del(h3, dep, p, None)
                                if len(impute_cache) < 200_000:
                                    impute_cache[ck] = imp
                            push(jn, imp[1], imp[2], sc + imp[0] + p_del_vdel[1], bi, p)
                        else:
                            d_hid = min(4, dj - 1)
                            lp_nd = float(lm.logp_pow[d_hid][h3 % 29, p]) if dep >= 1 else lm.step_lp(0, 0, p)
                            push(jn, p, 1, sc + lp_nd + p_del_vdel[d_hid], bi, p)
                else:  # V-SILENT (ctype == 4) with exact silent pre-image constraint at j-1!
                    for dj in (1, 2, 3, 4, 5):
                        jn = j_prv + dj
                        if jn >= KL:
                            continue
                        p = dec(c_cur, K[jn])
                        if p >= 30:
                            continue
                        if dj == 1:
                            if is_dbl:
                                continue
                            if p == 29:
                                push(jn, h3, dep, sc + space_lp + p_keep, bi, 29)
                            else:
                                push(jn, (h3 * 29 + p) % 24389, min(3, dep + 1), sc + let_scale_lp + lm.step_lp(h3, dep, p) + p_keep, bi, p)
                        elif dj == 2:
                            if (not is_dbl) and dec(c_prv, K[jn - 1]) == p:
                                if p == 29:
                                    push(jn, h3, dep, sc + space_lp + p_keep, bi, 29)
                                else:
                                    push(jn, (h3 * 29 + p) % 24389, min(3, dep + 1), sc + let_scale_lp + lm.step_lp(h3, dep, p) + p_keep, bi, p)
                            has_sp, allowed_lets = silent_preimages[jn - 1]
                            if not has_sp and not allowed_lets:
                                continue
                            # Conditional on silent at jn-1, probability of silent step + printed step is q_drop * (1 - q_drop) = p_del_vdel[1],
                            # and since allowed_lets+space has ~6/30 of mass, normalize by +log(30 / max(1, len(allowed_lets) + int(has_sp)))!
                            n_adm = len(allowed_lets) + (1 if has_sp else 0)
                            norm_sil = p_del_vdel[1] + math.log(30.0 / max(1, n_adm))
                            if p == 29:
                                if allowed_lets:
                                    qa = np.asarray(allowed_lets, dtype=np.int32)
                                    lp1 = lm.mat4[h3, qa] if dep >= 3 else (lm.mat3[h3 % 841, qa] if dep == 2 else lm.logp2[h3 % 29, qa])
                                    ib = int(lp1.argmax())
                                    qb = int(qa[ib])
                                    lse = float(lp1[ib]) + math.log(float(np.exp(lp1 - lp1[ib]).sum()))
                                    push(jn, ((h3 % 841) * 29 + qb) % 24389, min(3, dep + 1), sc + let_scale_lp + lse + space_lp + norm_sil, bi, 29)
                            else:
                                best_sc_sil = -1e30
                                best_h3_sil = (h3 * 29 + p) % 24389
                                best_dep_sil = min(3, dep + 1)
                                sc_sp = -1e30
                                if has_sp:
                                    sc_sp = sc + space_lp + let_scale_lp + lm.step_lp(h3, dep, p) + norm_sil
                                    best_sc_sil = sc_sp
                                if allowed_lets:
                                    lse, nh3, ndep = lm.impute_1del(h3, dep, p, allowed_lets)
                                    sc_lt = sc + 2.0 * let_scale_lp + lse + norm_sil
                                    if best_sc_sil > -1e20:
                                        mx = max(best_sc_sil, sc_lt)
                                        best_sc_sil = mx + math.log(math.exp(best_sc_sil - mx) + math.exp(sc_lt - mx))
                                        if sc_lt > sc_sp:
                                            best_h3_sil, best_dep_sil = nh3, ndep
                                    else:
                                        best_sc_sil, best_h3_sil, best_dep_sil = sc_lt, nh3, ndep
                                if best_sc_sil > -1e20:
                                    push(jn, best_h3_sil, best_dep_sil, best_sc_sil, bi, p)
                        else:
                            d_hid = min(4, dj - 1)
                            if p == 29:
                                push(jn, h3, dep, sc + space_lp + p_del_vdel[d_hid], bi, 29)
                            else:
                                lp_nd = float(lm.logp_pow[d_hid][h3 % 29, p]) if dep >= 1 else lm.step_lp(0, 0, p)
                                push(jn, p, 1, sc + let_scale_lp + lp_nd + p_del_vdel[d_hid], bi, p)

            if not cand_map:
                return []
            items = sorted(
                ((v[0], k[0], k[1] % 24389 if v[1] >= 2 else (k[1] % 1000), v[1], v[2], v[3]) for k, v in cand_map.items()),
                key=lambda x: x[0],
                reverse=True,
            )[:beam_w]
            beam = items
            parents.append([x[4] for x in beam])
            emits.append([x[5] for x in beam])

        out = []
        cur = 0
        for i in range(L - 1, -1, -1):
            sym = emits[i][cur]
            if sym < 30:
                out.append(sym)
            cur = parents[i][cur]
            if cur < 0:
                cur = 0
        out.reverse()
        return out

    def idx_to_translit(self, plain_idx: list[int]) -> str:
        out = []
        for x in plain_idx:
            if 0 <= x < 29:
                out.append(TRANS[x])
            elif x == 29:
                out.append(" ")
        return "".join(out)

    def english_quad_score(self, plain_idx: list[int]) -> float:
        p29 = [x for x in plain_idx if 0 <= x < 29]
        if len(p29) < 8:
            return -99.0
        return float(QUAD_EN.score_norm("".join(TRANS[x] for x in p29)))

    def adjudicate_plain(self, plain_idx: list[int], n_trials: int, ctype: int = 0,
                         stage1_z: float = 99.0) -> dict:
        p29 = [int(x) for x in plain_idx if 0 <= x < 29]
        L = len(p29)
        if L < 16:
            return {
                "L29": L, "pmax": -99.0, "preg": "NONE", "panel_bar_1key": 99.0,
                "panel_bar_bonf": 99.0, "panel_margin_bonf": -99.0,
                "en_quad": -99.0, "en_null_thresh": 0.0, "ea_quad": -99.0, "ea_z": -9.0,
                "z1_bar": 8.0, "clears_bonferroni": False, "translit_head": "",
            }
        res = self.A.adjudicate(p29, pan=self.pan)
        pm = float(res["pmax"])
        preg = str(self.pan.registers[int(res["preg"])])
        bar_1 = float(self.BR.bar_v3(1, min(L, 240), "keyskip1", alpha=0.01, family="lp2"))
        free_pad = (3.30 if L >= 100 else 0.0) if ctype >= 3 else 0.0
        bar_bonf = float(self.BR.bar_v3(max(1, int(n_trials)), min(L, 240), "keyskip1", alpha=0.01, family="lp2")) + free_pad

        en_q = self.english_quad_score(p29)
        en_pad = (0.42 if L >= 100 else 0.0) if ctype >= 3 else 0.0
        en_th = float(BNULL.threshold_for(max(1, int(n_trials)), L, alpha=0.01)) + en_pad

        ea_q, ea_z = self.ea_4g.score_and_z(p29)
        p_tail = min(0.1, 0.01 / max(1.0, float(n_trials)))
        ea_zbar = math.sqrt(2.0 * abs(math.log(max(1e-300, p_tail)))) + (1.40 if ctype >= 3 else 0.45)

        z1_bar = 7.05 if L < 100 else 8.05
        lang_ok = (pm >= bar_bonf) or (en_q >= en_th) or (ea_z >= ea_zbar)
        clears = (stage1_z >= z1_bar) and lang_ok

        return {
            "L29": L,
            "pmax": round(pm, 4),
            "preg": preg,
            "panel_bar_1key": round(bar_1, 4),
            "panel_bar_bonf": round(bar_bonf, 4),
            "panel_margin_bonf": round(pm - bar_bonf, 4),
            "en_quad": round(en_q, 4),
            "en_null_thresh": round(en_th, 4),
            "ea_quad": round(ea_q, 4),
            "ea_z": round(ea_z, 4),
            "ea_zbar_bonf": round(ea_zbar, 4),
            "stage1_z": round(stage1_z, 3),
            "z1_bar": round(z1_bar, 3),
            "clears_bonferroni": bool(clears),
            "translit_head": self.idx_to_translit(plain_idx)[:160],
        }
