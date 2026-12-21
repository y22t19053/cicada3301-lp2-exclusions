#!/usr/bin/env python3
"""
prep_wave2b_plants.py — Generate synthetic planted controls for Wave 2B:
1. Keyed-Tableau (Kryptos / Quagmire III) Progressive Vigenere + coin filter (0.813) + 3 F-interrupters.
2. ACA Ragbaby-29 (Keyed Alphabet + word-index + rune-in-word) + coin filter (0.813) + 3 F-interrupters.
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(r"<LOCAL_PATH>")
CICADA = ROOT / "cicada3301"
OUT = ROOT / "c20_32core"

sys.path.insert(0, str(CICADA / "challenges"))
import _common as C          # noqa: E402,F401
import skipdecode as sk      # noqa: E402
import c20_mock_book as M20  # noqa: E402
from lp import gematria as gp  # noqa: E402

N = 29


def keyed_alphabet(kw_idx):
    A = []
    for x in list(kw_idx) + list(range(N)):
        if x not in A:
            A.append(x)
    pos = [0] * N
    for i, r in enumerate(A):
        pos[r] = i
    return A, pos


def main():
    moby = (CICADA / "liber-primus" / "data" / "keys" / "armada18" / "melville_moby_dick.txt").read_text(encoding="utf-8", errors="ignore")
    words_gp = [sk.eng_to_idx(m.group().lower()) for m in re.finditer(r"[A-Za-z]+", moby[260000:340000])]
    words_gp = [w for w in words_gp if w]

    # 1. Keyed-Tableau Progressive plant: KW = "SHADOWS" (or "MYSTERY"), c = A[(pos[p] + pos[KW[j%L]] + 3*j) % 29]
    kw1 = gp.keyword_to_indices("MYSTERY")
    A1, pos1 = keyed_alphabet(kw1)
    p1 = [r for w in words_gp[:105] for r in w][:430]
    rng1 = random.Random(202612153)
    c1, j, cp = [], 0, None
    for pv in p1:
        while True:
            cv = A1[(pos1[pv] + pos1[kw1[j % len(kw1)]] + 3 * j) % N]
            j += 1
            if cv == cp and rng1.random() < 0.813:
                continue
            cp = cv
            c1.append(cv)
            break
    for f_i in (55, 180, 320):
        c1.insert(f_i, 0)
    com1 = M20.make_commit(p1, nonce="plant_quagprog")
    (OUT / "plant_w2b_quagprog.json").write_text(json.dumps({
        "tier": 302,
        "printed_runes": c1,
        "plaintext_sha256": com1["plaintext_sha256"],
        "block_hashes_padded": com1["block_hashes_padded"],
    }, indent=2), encoding="utf-8")

    # 2. Ragbaby-29 plant: KW = "PILGRIMS", word w (0-based), step k inside word -> c = A[(pos[p] + 5 + w + k) % 29]
    # On doublet clash w.p. 0.813, k advances by +1 (keyskip inside the word's progressive counter!), plus 2 F-interrupters!
    kw2 = gp.keyword_to_indices("PILGRIMS")
    A2, pos2 = keyed_alphabet(kw2)
    sel_words = words_gp[120:225]
    p2 = [r for w in sel_words for r in w]
    rng2 = random.Random(202612154)
    c2, word_ends2, cp = [], [], None
    for w_idx, w in enumerate(sel_words):
        k_step = 0
        for pv in w:
            while True:
                cv = A2[(pos2[pv] + 5 + w_idx + k_step) % N]
                k_step += 1
                if cv == cp and rng2.random() < 0.813:
                    continue
                cp = cv
                c2.append(cv)
                break
        # Optional spliced F inside word 18 and word 62
        if w_idx in (18, 62):
            c2.append(0)
        word_ends2.append(len(c2))
    com2 = M20.make_commit(p2, nonce="plant_ragbaby")
    (OUT / "plant_w2b_ragbaby.json").write_text(json.dumps({
        "tier": 303,
        "printed_runes": c2,
        "word_ends": word_ends2,
        "plaintext_sha256": com2["plaintext_sha256"],
        "block_hashes_padded": com2["block_hashes_padded"],
    }, indent=2), encoding="utf-8")
    print(f"Prepared plant_w2b_quagprog ({len(c1)} runes) & plant_w2b_ragbaby ({len(c2)} runes, {len(word_ends2)} words).", flush=True)


if __name__ == "__main__":
    main()
