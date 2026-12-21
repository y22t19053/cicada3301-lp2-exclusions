"""Blade-2 Neural Variable-Length F-Interrupter Aligner (`roberta-large` Masked PLL + `gpt2-xl` + Key Segmenter).

Eliminates cumulative +/-1 block-index drift on Tier E (and LP2 F-interrupter candidates) by comparing
tight (`--f-rate 0.020`) vs loose (`--f-rate 0.065`) F-Epsilon WFST trajectories plus all F-bearing slots
with rare/short words, adjudicating `SKIP_F (length L-1)` vs `KEEP_F (length L)` on BOTH Plaintext P
and De-Skipped Key K before running full Blade-1 Dual-Engine + 16G Neural Polish.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, r"<LOCAL_PATH>")

import blade1_heavy_judge as HJ  # noqa: E402
import skipdecode as sk          # noqa: E402
from lp import gematria as gp    # noqa: E402


def parse_orig_slots(cipher_text: str):
    """Returns (C_orig, slots) where each slot is dict(start, len, ss, per)."""
    C = []
    slots = []
    cur_s, cur_l, next_ss, cur_ss = 0, 0, 1, 1
    for line in cipher_text.splitlines():
        if line.startswith("#"):
            continue
        for ch in line:
            if ch in gp.RUNE_TO_IDX:
                if cur_l == 0:
                    cur_s = len(C)
                    cur_ss = next_ss
                C.append(gp.RUNE_TO_IDX[ch])
                cur_l += 1
            elif ch in "-.":
                if cur_l > 0:
                    slots.append({"start": cur_s, "len": cur_l, "ss": cur_ss, "per": 1 if ch == "." else 0})
                    cur_l = 0
                next_ss = 1 if ch == "." else 0
    if cur_l > 0:
        slots.append({"start": cur_s, "len": cur_l, "ss": cur_ss, "per": 1})
    return C, slots


def build_len_lexicon(homo_data: dict) -> tuple[dict[int, list[tuple[tuple[int, ...], str, float]]], dict[tuple[int, ...], tuple[str, float]]]:
    by_len: dict[int, list[tuple[tuple[int, ...], str, float]]] = {}
    lookup: dict[tuple[int, ...], tuple[str, float]] = {}
    tot = sum(sum(f[1] for f in e.get("forms", [])) + 0.5 for e in homo_data["gp_words"])
    for e in homo_data["gp_words"]:
        forms = e.get("forms", [])
        if not forms or not forms[0][0]:
            continue
        surf = forms[0][0]
        cnt = sum(f[1] for f in forms)
        lp = math.log((cnt + 0.5) / max(1.0, tot))
        r_tup = tuple(sk.eng_to_idx(surf.replace("'", "")))
        L = len(r_tup)
        if 1 <= L <= 20:
            prev = lookup.get(r_tup)
            if prev is None or lp > prev[1]:
                lookup[r_tup] = (surf, lp)
    for r_tup, (surf, lp) in lookup.items():
        by_len.setdefault(len(r_tup), []).append((r_tup, surf, lp))
    for L in by_len:
        by_len[L].sort(key=lambda x: x[2], reverse=True)
        # Keep top 8,000 words per length for fast exact local slot search
        by_len[L] = by_len[L][:8000]
    return by_len, lookup


def align_f_interrupters_neural(
    cipher_text: str,
    meta_tight: dict,
    meta_loose: dict,
    judge: HJ.HeavyDualStreamJudge,
    seg: HJ.ExactKeySegmenter,
    homo_data: dict,
    supp: float = 0.8074246,
) -> tuple[str, list[int]]:
    """Adjudicate every disputed/ambiguous F-interrupter site using roberta-large + gpt2-xl + Key Segmenter."""
    C_orig, slots = parse_orig_slots(cipher_text)
    T_orig = len(C_orig)
    M = len(slots)
    by_len, lookup = build_len_lexicon(homo_data)

    skip_tight = set(meta_tight["skipped_f_indices"])
    skip_loose = set(meta_loose["skipped_f_indices"])
    # Start from `skip_tight` (--f-rate 0.020, zero false-positive skips!) and adjudicate ONLY disputed sites (skip_tight ^ skip_loose)
    cur_skips = set(skip_tight)

    # Reconstruct per-slot plaintext runes from meta_tight["clean_P"]
    clean_p = list(meta_tight["clean_P"])
    slot_p: list[list[int]] = []
    slot_w: list[str] = []
    pos = 0
    for sl in slots:
        kept_len = sum(1 for j in range(sl["len"]) if (sl["start"] + j) not in cur_skips)
        rp = clean_p[pos : pos + kept_len]
        pos += kept_len
        slot_p.append(rp)
        info = lookup.get(tuple(rp))
        slot_w.append(info[0] if info else "".join(HJ.GP_TOKENS[x] for x in rp).lower())

    # Adjudicate strictly the disputed F positions in symmetric difference (skip_tight ^ skip_loose)
    disputed = skip_tight ^ skip_loose
    suspect_t: list[tuple[int, int]] = []
    for m, sl in enumerate(slots):
        for j in range(sl["len"]):
            t = sl["start"] + j
            if t in disputed:
                suspect_t.append((m, t))

    def best_words_for_slot_cipher(m_idx: int, test_skips: set[int], top_n: int = 3):
        sl = slots[m_idx]
        c_slot = [C_orig[sl["start"] + j] for j in range(sl["len"]) if (sl["start"] + j) not in test_skips]
        Lm = len(c_slot)
        if Lm == 0 or Lm not in by_len:
            return []
        # Build local cipher & plain context [m_idx - 5 .. m_idx + 6] for key-segmentation pre-filter
        m_lo, m_hi = max(0, m_idx - 5), min(M, m_idx + 6)
        c_left, p_left, c_right, p_right = [], [], [], []
        for mk in range(m_lo, m_idx):
            sk_m = slots[mk]
            c_left.extend(C_orig[sk_m["start"] + j] for j in range(sk_m["len"]) if (sk_m["start"] + j) not in test_skips)
            p_left.extend(slot_p[mk])
        for mk in range(m_idx + 1, m_hi):
            sk_m = slots[mk]
            c_right.extend(C_orig[sk_m["start"] + j] for j in range(sk_m["len"]) if (sk_m["start"] + j) not in test_skips)
            p_right.extend(slot_p[mk])

        # Fast key-22 character transition filter on Top-1200 dictionary words of length Lm
        pool = by_len[Lm][:1200]
        # Include current slot_p[m_idx] if its length matches Lm!
        if len(slot_p[m_idx]) == Lm:
            cur_t = tuple(slot_p[m_idx])
            inf = lookup.get(cur_t)
            if inf and all(x[0] != cur_t for x in pool[:60]):
                pool = [(cur_t, inf[0], inf[1])] + pool

        scored = []
        for r_tup, surf, w_lp in pool[:260]:
            c_win = c_left + c_slot + c_right
            p_win = p_left + list(r_tup) + p_right
            _, _, _, _, k_sc = seg.reconstruct_key_parts(
                c_win, p_win, 0, len(c_win), len(c_left), len(c_left) + Lm, supp
            )
            scored.append((w_lp + 0.55 * k_sc, list(r_tup), surf, k_sc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_n]

    # Adjudicate each suspect F site sequentially with neural batch scoring
    for m_idx, t_f in suspect_t:
        sk_keep = cur_skips - {t_f}
        sk_skip = cur_skips | {t_f}
        # Ensure slot length stays >= 1
        kept_if_skip = sum(1 for j in range(slots[m_idx]["len"]) if (slots[m_idx]["start"] + j) not in sk_skip)
        if kept_if_skip < 1:
            continue

        cands_keep = best_words_for_slot_cipher(m_idx, sk_keep, top_n=3)
        cands_skip = best_words_for_slot_cipher(m_idx, sk_skip, top_n=3)
        if not cands_keep or not cands_skip:
            continue

        win_lo, win_hi = max(0, m_idx - 16), min(M, m_idx + 17)
        p_fulls, p_trips, k_fulls, k_trips, meta_c = [], [], [], [], []

        for mode_flag, tset, clist in [("KEEP", sk_keep, cands_keep), ("SKIP", sk_skip, cands_skip)]:
            # Build local 80-rune key window under `tset`
            c_k_left, p_k_left, c_k_right, p_k_right = [], [], [], []
            for mk in range(max(0, m_idx - 9), m_idx):
                slk = slots[mk]
                c_k_left.extend(C_orig[slk["start"] + j] for j in range(slk["len"]) if (slk["start"] + j) not in tset)
                p_k_left.extend(slot_p[mk])
            for mk in range(m_idx + 1, min(M, m_idx + 10)):
                slk = slots[mk]
                c_k_right.extend(C_orig[slk["start"] + j] for j in range(slk["len"]) if (slk["start"] + j) not in tset)
                p_k_right.extend(slot_p[mk])
            c_m_now = [C_orig[slots[m_idx]["start"] + j] for j in range(slots[m_idx]["len"]) if (slots[m_idx]["start"] + j) not in tset]

            for prior_sc, r_vec, surf, k_seg_sc in clist:
                # Render plaintext sentence window
                lp_w, mp_w, rp_w = [], [], []
                for wi in range(win_lo, win_hi):
                    w_str = surf if wi == m_idx else slot_w[wi]
                    if slots[wi]["ss"] == 1:
                        w_str = w_str.capitalize()
                    if slots[wi]["per"] == 1:
                        w_str = w_str + "."
                    if wi < m_idx:
                        lp_w.append(w_str)
                    elif wi == m_idx:
                        mp_w.append(w_str)
                    else:
                        rp_w.append(w_str)
                l_s, m_s, r_s = " ".join(lp_w), " ".join(mp_w), " ".join(rp_w)
                p_fulls.append(" ".join(x for x in (l_s, m_s, r_s) if x))
                p_trips.append((l_s, m_s, r_s))

                c_all = c_k_left + c_m_now + c_k_right
                p_all = p_k_left + r_vec + p_k_right
                kf, kl, km, kr, k_norm = seg.reconstruct_key_parts(
                    c_all, p_all, 0, len(c_all), len(c_k_left), len(c_k_left) + len(c_m_now), supp
                )
                k_fulls.append(kf)
                k_trips.append((kl, km, kr))
                meta_c.append((mode_flag, r_vec, surf, k_norm, len(c_all)))

        xl_p = judge.score_causal(p_fulls)
        mlm_p = judge.score_masked_spans(p_trips)
        xl_k = judge.score_causal(k_fulls)

        best_keep = (-1e30, None, None)
        best_skip = (-1e30, None, None)
        for idx, (mflag, r_vec, surf, k_norm, n_kall) in enumerate(meta_c):
            # Strict per-rune length normalization of key window `c_all` (eliminates 1-rune length bias!)
            scale_k = 72.0 / max(1, n_kall)
            prior_adj = 0.52 if mflag == "KEEP" else 0.0
            tot = 0.36 * xl_p[idx] + 0.34 * mlm_p[idx] + 0.22 * (xl_k[idx] * scale_k) + 0.50 * (k_norm * scale_k) + prior_adj
            if mflag == "KEEP" and tot > best_keep[0]:
                best_keep = (tot, r_vec, surf)
            elif mflag == "SKIP" and tot > best_skip[0]:
                best_skip = (tot, r_vec, surf)

        currently_skipped = t_f in cur_skips
        if currently_skipped and best_keep[0] > best_skip[0] + 0.85:
            cur_skips.remove(t_f)
            slot_p[m_idx] = best_keep[1]
            slot_w[m_idx] = best_keep[2]
        elif (not currently_skipped) and best_skip[0] > best_keep[0] + 0.85:
            cur_skips.add(t_f)
            slot_p[m_idx] = best_skip[1]
            slot_w[m_idx] = best_skip[2]

    # Emit final phase-locked de-interrupted cipher text
    out_words = []
    for sl in slots:
        wc = [HJ.GP_RUNES[C_orig[sl["start"] + j]] for j in range(sl["len"]) if (sl["start"] + j) not in cur_skips]
        if wc:
            out_words.append("".join(wc) + ("." if sl["per"] == 1 else "-"))
    deint_text = "\n".join("".join(out_words[i : i + 12]) for i in range(0, len(out_words), 12)) + "\n"
    return deint_text, sorted(cur_skips)
