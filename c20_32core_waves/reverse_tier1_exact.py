#!/usr/bin/env python3
"""Inspect why Tier 1 sign=-1 sc=-2.384 had 0 aligned blocks and check sliding 100-rune hashes!"""
import struct
import sys
from pathlib import Path

ROOT = Path(r"<LOCAL_PATH>")
CICADA = ROOT / "cicada3301"
sys.path.insert(0, str(CICADA / "challenges"))
import c20_mock_book as M20  # noqa: E402
from lp import gematria as gp  # noqa: E402

N = 29


def main():
    com = M20.load_commit()["tiers"]["1"]
    slots = set(com["block_hashes_padded"])
    raw = (CICADA / "challenges" / "c20" / "tier1.txt").read_text(encoding="utf-8")
    C1 = gp.runes_to_indices(raw)
    kw = gp.keyword_to_indices("MARIGOLD")

    with open(ROOT / "c20_32core" / "lm_gp29.bin", "rb") as f:
        uni = struct.unpack(f"<{N}f", f.read(4 * N))
        bi = struct.unpack(f"<{N*N}f", f.read(4 * N * N))
        tri = struct.unpack(f"<{N*N*N}f", f.read(4 * N * N * N))

    for ph in range(8):
        rot = kw[ph:] + kw[:ph]
        T = len(C1)
        # Strict filter rule check! Under strict/coin filter, dj > 1 ONLY occurs when (pv + rot[skipped]) % 29 == prev_c!!
        # Notice in our first script we DID NOT enforce the strict-filter clash condition on dj=2,3!
        beam = {}  # (r, p1, p2, prev_c) -> (sc, path)
        for dj in range(3):
            r = dj % 8
            pv = (C1[0] - rot[r]) % N
            if dj > 0:
                continue  # at t=0 prev_c is None so strict filter NEVER skips!
            beam[(r, 0, pv, C1[0])] = (uni[pv], [(pv, r, "P")])
        if C1[0] == 0:
            beam[(7, 0, 0, None)] = (-2.5, [(None, -1, "F")])

        for t in range(1, T):
            ct = C1[t]
            nxt = {}
            for (r, p1, p2, prev_c), (sc, path) in beam.items():
                if ct == 0:
                    # Wait: does F-interrupter update prev_c or leave prev_c unchanged? Let's allow F-interrupter!
                    k2 = (r, p1, p2, prev_c)
                    ns = sc - 2.3
                    if k2 not in nxt or nxt[k2][0] < ns:
                        nxt[k2] = (ns, path + [(None, r, "F")])
                for dj in (1, 2, 3):
                    nr = (r + dj) % 8
                    pv = (ct - rot[nr]) % N
                    if dj >= 2:
                        if prev_c is None:
                            continue
                        # every skipped key position must have clashed with prev_c!
                        ok_skip = True
                        for s in range(1, dj):
                            if (pv + rot[(r + s) % 8]) % N != prev_c:
                                ok_skip = False
                                break
                        if not ok_skip:
                            continue
                    lp = uni[pv] if prev_c is None else (bi[p2 * N + pv] if len(path) == 1 else tri[(p1 * N + p2) * N + pv])
                    pen = 0.0 if dj == 1 else (-0.2 * (dj - 1))
                    k2 = (nr, p2, pv, ct)
                    ns = sc + lp + pen
                    if k2 not in nxt or nxt[k2][0] < ns:
                        nxt[k2] = (ns, path + [(pv, nr, f"S{dj-1}")])
            beam = dict(sorted(nxt.items(), key=lambda kv: -kv[1][0])[:600])

        best_sc, best_path = max(beam.values(), key=lambda v: v[0])
        P = [x[0] for x in best_path if x[0] is not None]
        full, nb, ns = M20.score(P, com)
        slide_hits = [s for s in range(max(0, len(P) - 99)) if M20.sha(M20.serialize(P[s:s + 100])) in slots]
        print(f"phase={ph} rot={rot}: sc={best_sc/T:.3f} full={full} aligned={nb}/{ns} slide_hits={len(slide_hits)} {slide_hits[:10]} len(P)={len(P)}")
        if best_sc / T > -2.7:
            words_out = []
            idx = 0
            clean = raw.replace("\r", "").replace("\n", "").replace("/", "")
            for pg_i, pg in enumerate(clean.split("%")):
                pg_f = []
                for sent in pg.split("."):
                    if not sent:
                        continue
                    sw = []
                    for w in sent.split("-"):
                        if not w:
                            continue
                        wr = gp.runes_to_indices(w)
                        letters = []
                        for _ in wr:
                            if best_path[idx][2] == "F":
                                pg_f.append(idx)
                            else:
                                letters.append(gp.IDX_TO_TRANS[best_path[idx][0]])
                            idx += 1
                        sw.append("".join(letters))
                    words_out.append(" ".join(sw) + ".")
                print(f"  Page {pg_i+1} F-interrupters: {pg_f}")
            txt = " ".join(words_out)
            print("  TEXT[:550]:", txt[:550])
            print("  TEXT[-350:]:", txt[-350:])


if __name__ == "__main__":
    main()
