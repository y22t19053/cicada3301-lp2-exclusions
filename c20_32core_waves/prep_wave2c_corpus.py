#!/usr/bin/env python3
"""
prep_wave2c_corpus.py — Bounded Wave-2C non-overlapping Cicada/esoteric/Eastern/Nordic/Celtic/Python-stdlib
running-key bank + synthetic planted controls for Hill-2x2 + F-interrupters and Bifid-29 + F-interrupters.
"""
import concurrent.futures
import inspect
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"<LOCAL_PATH>")
CICADA = ROOT / "cicada3301"
OUT = ROOT / "c20_32core"
CACHE = OUT / "gutenberg_cache"
CACHE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CICADA / "challenges"))
import _common as C          # noqa: E402,F401
import skipdecode as sk      # noqa: E402
import c20_mock_book as M20  # noqa: E402
from lp import gematria as gp  # noqa: E402

N = 29
WORD_RE = re.compile(r"[A-Za-z]+")

# Strictly disjoint Wave-2C Cicada-canon / Eastern / Celtic / Norse / Esoteric / Math / Literature list
WAVE2C_PG = [
    ("cicada_tao_te_ching_legge", 216),
    ("cicada_dhammapada_muller", 2017),
    ("cicada_upanishads_paramananda", 3283),
    ("cicada_mabinogion_guest", 5160),
    ("cicada_prose_edda_brodeur", 18947),
    ("cicada_poetic_edda_bellows", 73536),
    ("cicada_volsunga_saga_morris", 1152),
    ("cicada_beowulf_gumummere", 16328),
    ("cicada_kalevala_crawford", 5186),
    ("cicada_gilgamesh_langdon", 11000),
    ("cicada_egyptian_book_of_dead_budge", 7145),
    ("cicada_blake_poems_complete", 574),
    ("cicada_blake_jerusalem_milton", 45315),
    ("cicada_agrippa_three_books_occult", 65213),
    ("cicada_mead_thrice_greatest_hermes_v2", 68792),
    ("cicada_levi_transcendental_magic", 58027),
    ("cicada_blavatsky_isis_unveiled_1", 49161),
    ("cicada_crowley_book_of_lies", 17635),
    ("cicada_gurdjieff_ouspensky_tertium_organum", 42404),
    ("cicada_joyce_ulysses", 4300),
    ("cicada_borges_adj_ciphers_trithemius_wilkins", 54087),
    ("cicada_euclid_elements_byrne", 21076),
    ("cicada_hardy_pure_mathematics", 38769),
    ("cicada_whitehead_introduction_math", 41568),
    ("cicada_boole_laws_of_thought", 15114),
    ("cicada_babbage_passages_philosopher", 57532),
    ("cicada_coleridge_kubla_ancient_mariner", 151),
    ("cicada_shelley_prometheus_unbound", 4695),
    ("cicada_yeats_wind_among_reeds", 33339),
    ("cicada_de_quincey_opium_eater", 2040),
]


def fetch_one(item):
    label, pg_id = item
    dest = CACHE / f"{label}.txt"
    if dest.exists() and dest.stat().st_size > 3000:
        return label, dest.stat().st_size
    url = f"https://www.gutenberg.org/cache/epub/{pg_id}/pg{pg_id}.txt"
    try:
        subprocess.run(
            ["curl.exe", "-sL", "--max-time", "20", "-A", "Mozilla/5.0", url, "-o", str(dest)],
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if dest.exists() and dest.stat().st_size > 3000:
            head = dest.read_bytes()[:400]
            if b"<!DOCTYPE html" not in head and b"<html" not in head:
                return label, dest.stat().st_size
    except Exception:
        pass
    dest.unlink(missing_ok=True)
    return label, 0


def text_to_gp_bytes(txt: str) -> bytes:
    s = txt.find("*** START OF")
    if s != -1:
        nl = txt.find("\n", s)
        if nl != -1:
            txt = txt[nl + 1:]
    e = txt.find("*** END OF")
    if e != -1:
        txt = txt[:e]
    out = bytearray()
    for m in WORD_RE.finditer(txt):
        out.extend(sk.eng_to_idx(m.group().lower()))
    return bytes(out)


def main():
    print(f"[1/3] Parallel fetch of {len(WAVE2C_PG)} Wave-2C Cicada/Esoteric/Nordic/Math classics...", flush=True)
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for _, sz in ex.map(fetch_one, WAVE2C_PG):
            if sz > 0:
                ok += 1
    print(f"  Fetched/cached: {ok}/{len(WAVE2C_PG)}", flush=True)

    blob = bytearray()
    idx = []

    def add_doc(name: str, b: bytes):
        if len(b) < 300:
            return
        off = len(blob)
        blob.extend(b)
        blob.extend(b"\xff" * 64)
        idx.append({"name": name, "offset": off, "length": len(b)})

    for label, _ in WAVE2C_PG:
        fp = CACHE / f"{label}.txt"
        if fp.exists():
            add_doc(f"w2c:{label}", text_to_gp_bytes(fp.read_text(encoding="utf-8", errors="ignore")))

    # Add Python stdlib RFC/documentation prose (http, urllib, email, ssl, hashlib, random, decimal, fractions)
    import decimal, email, fractions, hashlib, http.client, http.server, ssl, urllib.request
    py_docs = []
    for mod in (decimal, email, fractions, hashlib, http.client, http.server, ssl, urllib.request):
        try:
            py_docs.append(inspect.getsource(mod))
        except Exception:
            pass
    add_doc("stdlib:python_core_rfc_docs", text_to_gp_bytes("\n".join(py_docs)))

    # Add repo markdown docs outside data/keys (CHALLENGES.md, README.md, liber-primus/*.md) just in case!
    md_texts = []
    for md in CICADA.glob("*.md"):
        md_texts.append(md.read_text(encoding="utf-8", errors="ignore"))
    for md in (CICADA / "liber-primus").glob("*.md"):
        md_texts.append(md.read_text(encoding="utf-8", errors="ignore"))
    add_doc("meta:repo_top_markdowns", text_to_gp_bytes("\n".join(md_texts)))

    (OUT / "running_keys_wave2c_gp.bin").write_bytes(bytes(blob))
    (OUT / "running_keys_wave2c_index.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")
    print(f"[2/3] Packed Wave-2C running-key bank: {len(idx)} docs, {len(blob):,} GP runes.", flush=True)

    # [3/3] Generate 2 Wave-2C Tier-3 synthetic planted controls:
    # (A) Hill 2x2 mod 29 + doublet nudge/skip + 3 spliced F-interrupters (shifting parity!)
    # (B) Bifid-like / Playfair-29 Keyed Digraph ("CHRONICLE") + 3 spliced F-interrupters!
    moby = (CICADA / "liber-primus" / "data" / "keys" / "armada18" / "melville_moby_dick.txt").read_text(encoding="utf-8", errors="ignore")
    stream = list(text_to_gp_bytes(moby[350000:430000]))

    # Plant Hill 2x2: M = [[3, 10], [20, 9]] mod 29 (det = 27 - 200 = -173 = 1 mod 29, invertible!)
    p_hill = stream[:420]
    c_hill = []
    for i in range(0, len(p_hill), 2):
        x0, x1 = p_hill[i], p_hill[i + 1]
        c_hill.append((3 * x0 + 10 * x1) % N)
        c_hill.append((20 * x0 + 9 * x1) % N)
    for fi in (47, 155, 289):  # odd/even positions so parity flips 3 times!
        c_hill.insert(fi, 0)
    com_h = M20.make_commit(p_hill, nonce="plant_hill2x2")
    (OUT / "plant_w2c_hill2x2.json").write_text(json.dumps({
        "tier": 304,
        "printed_runes": c_hill,
        "plaintext_sha256": com_h["plaintext_sha256"],
        "block_hashes_padded": com_h["block_hashes_padded"],
    }, indent=2), encoding="utf-8")

    # Plant Bifid-style 2D / Fractionated mod-29 (period B=7, Keyed Alphabet "CHRONICLE", split into (row=pos//6, col=pos%6) or mod-29 pair mixing (u_k + v_k, u_k - v_k)!)
    # Wait: 29 is PRIME, so how do you build a 29-rune Bifid/Playfair by hand?!
    # Either:
    # (1) 5x6 = 30 grid (29 runes + 1 empty/space cell, or Playfair 5x6 / 6x5 ignoring 30th cell!), OR
    # (2) Playfair-29 on a 5x6 grid (29 runes in cells 0..28 of a 5 rows x 6 cols grid: same row wraps to col_len of that row — 6 for rows 0..3, 5 for row 4! — same col wraps to row_len of that col — 5 for cols 0..4, 4 for col 5! — rectangle swaps cols!!)!
    kw_pf = gp.keyword_to_indices("CHRONICLE")
    A_pf = []
    for x in list(kw_pf) + list(range(N)):
        if x not in A_pf:
            A_pf.append(x)
    pos_pf = {r: idx_p for idx_p, r in enumerate(A_pf)}

    def playfair29_enc_pair(a, b):
        if a == b:
            b = (b + 1) % N
        pa, pb = pos_pf[a], pos_pf[b]
        ra, ca = divmod(pa, 6)
        rb, cb = divmod(pb, 6)
        if ra == rb:
            w = 5 if ra == 4 else 6
            return A_pf[ra * 6 + (ca + 1) % w], A_pf[rb * 6 + (cb + 1) % w]
        if ca == cb:
            h = 4 if ca == 5 else 5
            return A_pf[((ra + 1) % h) * 6 + ca], A_pf[((rb + 1) % h) * 6 + cb]
        p1, p2 = ra * 6 + cb, rb * 6 + ca
        if p1 >= 29 or p2 >= 29:
            return a, b
        return A_pf[p1], A_pf[p2]

    p_pf = [x for i, x in enumerate(stream[1000:1420])]
    # Ensure no identical pair in plant input so Playfair is lossless on plant
    for i in range(0, len(p_pf), 2):
        if p_pf[i] == p_pf[i + 1]:
            p_pf[i + 1] = (p_pf[i + 1] + 1) % N
    c_pf = []
    for i in range(0, len(p_pf), 2):
        y0, y1 = playfair29_enc_pair(p_pf[i], p_pf[i + 1])
        c_pf.extend([y0, y1])
    for fi in (61, 198, 311):
        c_pf.insert(fi, 0)
    com_pf = M20.make_commit(p_pf, nonce="plant_playfair29")
    (OUT / "plant_w2c_playfair29.json").write_text(json.dumps({
        "tier": 305,
        "printed_runes": c_pf,
        "plaintext_sha256": com_pf["plaintext_sha256"],
        "block_hashes_padded": com_pf["block_hashes_padded"],
    }, indent=2), encoding="utf-8")
    print("[3/3] Wave-2C Hill-2x2+F and Playfair-29+F planted controls ready!", flush=True)


if __name__ == "__main__":
    main()
