#!/usr/bin/env python3
"""
prep_c20_assets.py — Prepare binary trigram GP-rune LM, classic public-domain running-key bank,
tier2/tier3 binary commitment bundles, and planted Tier 2 (V-DELETE) & Tier 3 (Gromark) controls.
"""
import hashlib
import json
import math
import os
import random
import re
import struct
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"<LOCAL_PATH>")
CICADA = ROOT / "cicada3301"
OUT = ROOT / "c20_32core"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CICADA / "challenges"))
import _common as C          # noqa: E402
import _heavy as H           # noqa: E402
import skipdecode as sk      # noqa: E402
import c20_mock_book as M20  # noqa: E402
from lp import gematria as gp  # noqa: E402

N = 29

# Classic public-domain Project Gutenberg texts (specifically covering C11 held-out authors + 4th-dimension / Cicada classics)
GUTENBERG_URLS = [
    ("voltaire_candide", "https://www.gutenberg.org/cache/epub/19942/pg19942.txt"),
    ("thucydides_crawley", "https://www.gutenberg.org/cache/epub/7142/pg7142.txt"),
    ("virgil_aeneid_dryden", "https://www.gutenberg.org/cache/epub/228/pg228.txt"),
    ("nietzsche_zarathustra", "https://www.gutenberg.org/cache/epub/1998/pg1998.txt"),
    ("nietzsche_bge", "https://www.gutenberg.org/cache/epub/4363/pg4363.txt"),
    ("carroll_alice", "https://www.gutenberg.org/cache/epub/11/pg11.txt"),
    ("carroll_looking_glass", "https://www.gutenberg.org/cache/epub/12/pg12.txt"),
    ("dickens_two_cities", "https://www.gutenberg.org/cache/epub/98/pg98.txt"),
    ("abbott_flatland", "https://www.gutenberg.org/cache/epub/201/pg201.txt"),
    ("wells_time_machine", "https://www.gutenberg.org/cache/epub/35/pg35.txt"),
    ("blake_songs_heaven_hell", "https://www.gutenberg.org/cache/epub/1934/pg1934.txt"),
    ("thoreau_walden", "https://www.gutenberg.org/cache/epub/205/pg205.txt"),
    ("marcus_aurelius_meditations", "https://www.gutenberg.org/cache/epub/2680/pg2680.txt"),
    ("plato_republic", "https://www.gutenberg.org/cache/epub/1497/pg1497.txt"),
    ("milton_paradise_lost", "https://www.gutenberg.org/cache/epub/26/pg26.txt"),
    ("chesterton_orthodoxy", "https://www.gutenberg.org/cache/epub/130/pg130.txt"),
    ("poe_raven_tales", "https://www.gutenberg.org/cache/epub/2147/pg2147.txt"),
]

WORD_RE = re.compile(r"[A-Za-z]+")


def text_to_gp_bytes(txt: str) -> bytes:
    # Strip Gutenberg header/footer if present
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
    # 1. Build GP trigram & bigram LM from Moby Dick + Self Reliance
    print("[1/4] Training 29x29x29 GP trigram & 29x29 bigram LM...", flush=True)
    train_files = [
        CICADA / "liber-primus" / "data" / "keys" / "armada18" / "melville_moby_dick.txt",
        CICADA / "liber-primus" / "data" / "keys" / "self_reliance.txt",
    ]
    stream = bytearray()
    for tf in train_files:
        if tf.exists():
            stream.extend(text_to_gp_bytes(tf.read_text(encoding="utf-8", errors="ignore")[:1500000]))
    print(f"  LM training runes: {len(stream)}", flush=True)

    uni = [1.0] * N
    bi = [[0.5] * N for _ in range(N)]
    tri = [[[0.2] * N for _ in range(N)] for _ in range(N)]
    for x in stream:
        uni[x] += 1.0
    for i in range(len(stream) - 1):
        bi[stream[i]][stream[i + 1]] += 1.0
    for i in range(len(stream) - 2):
        tri[stream[i]][stream[i + 1]][stream[i + 2]] += 1.0

    uni_tot = sum(uni)
    uni_ll = [math.log(u / uni_tot) for u in uni]
    bi_ll = []
    for a in range(N):
        t = sum(bi[a])
        bi_ll.extend(math.log(bi[a][b] / t) for b in range(N))
    tri_ll = []
    for a in range(N):
        for b in range(N):
            t = sum(tri[a][b])
            tri_ll.extend(math.log(tri[a][b][c] / t) for c in range(N))

    with open(OUT / "lm_gp29.bin", "wb") as f:
        f.write(struct.pack(f"<{N}f", *uni_ll))
        f.write(struct.pack(f"<{N*N}f", *bi_ll))
        f.write(struct.pack(f"<{N*N*N}f", *tri_ll))

    # 2. Collect local + Gutenberg classic public-domain running-key corpus bank
    print("[2/4] Building running-key corpus bank...", flush=True)
    cache_dir = OUT / "gutenberg_cache"
    cache_dir.mkdir(exist_ok=True)
    corpus_blob = bytearray()
    corpus_index = []

    def add_doc(name: str, data: bytes):
        if len(data) < 500:
            return
        off = len(corpus_blob)
        corpus_blob.extend(data)
        # 64-byte separator pad of 0xFF so windows don't cross documents
        corpus_blob.extend(b"\xff" * 64)
        corpus_index.append({"name": name, "offset": off, "length": len(data)})

    # Local repo texts first (fast sanity + reversed streams)
    for dp, _, fn in os.walk(CICADA / "liber-primus" / "data" / "keys"):
        for fname in sorted(fn):
            if fname.endswith(".txt"):
                p = Path(dp) / fname
                b = text_to_gp_bytes(p.read_text(encoding="utf-8", errors="ignore"))
                add_doc(f"repo:{fname}", b)

    # Fetch external Gutenberg classics
    for label, url in GUTENBERG_URLS:
        cp = cache_dir / f"{label}.txt"
        if not cp.exists():
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Research Corpus Builder)"})
                with urllib.request.urlopen(req, timeout=8) as resp:
                    raw_txt = resp.read().decode("utf-8", errors="ignore")
                if len(raw_txt) > 2000:
                    cp.write_text(raw_txt, encoding="utf-8")
                    print(f"  fetched {label}: {len(raw_txt)//1024} KB", flush=True)
            except Exception as ex:
                print(f"  skip {label} ({type(ex).__name__})", flush=True)
        if cp.exists():
            b = text_to_gp_bytes(cp.read_text(encoding="utf-8", errors="ignore"))
            add_doc(f"ext:{label}", b)

    (OUT / "running_keys_gp.bin").write_bytes(bytes(corpus_blob))
    (OUT / "running_keys_index.json").write_text(json.dumps(corpus_index, indent=2), encoding="utf-8")
    print(f"  Total running-key corpus: {len(corpus_index)} docs, {len(corpus_blob):,} GP runes", flush=True)

    # 3. Export Tier 2 & Tier 3 binary commitment bundles
    print("[3/4] Exporting Tier 2 & Tier 3 commitments...", flush=True)
    com = M20.load_commit()
    for t in ("2", "3"):
        tc = com["tiers"][t]
        raw = (CICADA / "challenges" / "c20" / tc["cipher_file"]).read_text(encoding="utf-8")
        runes = gp.runes_to_indices(raw)
        assert len(runes) == tc["printed_runes"]
        out_t = {
            "tier": int(t),
            "printed_runes": runes,
            "plaintext_sha256": tc["plaintext_sha256"],
            "block_hashes_padded": tc["block_hashes_padded"],
        }
        (OUT / f"tier{t}_bundle.json").write_text(json.dumps(out_t, indent=2), encoding="utf-8")

    # 4. Create synthetic planted Tier 2 (V-DELETE + running key) and Tier 3 (Gromark p=5 + strict filter + F interrupters)
    print("[4/4] Generating planted Tier 2 & Tier 3 controls with 30-slot SHA-256 commitments...", flush=True)
    rng = random.Random(20261215)
    # Plant Tier 2: 520 plaintext runes from Moby Dick slice enciphered under V-DELETE with a slice from corpus_blob!
    p2_plain = list(stream[25000:25520])
    # Pick a running key offset inside corpus_blob with no 0xFF
    valid_doc = next(d for d in corpus_index if d["length"] > 5000)
    k_off = valid_doc["offset"] + 1234
    K2 = list(corpus_blob[k_off:k_off + 3500])
    # V-DELETE encipher
    A2, j, cp = [], 0, None
    for p in p2_plain:
        while (p + K2[j]) % N == cp:
            j += 1
        cp = (p + K2[j]) % N
        A2.append(cp)
        j += 1
    keep2 = [rng.random() >= 0.187 for _ in A2]
    c2_plant = [c for c, k in zip(A2, keep2) if k]
    surv2 = [p for p, k in zip(p2_plain, keep2) if k]
    com2 = M20.make_commit(surv2, nonce="plant_t2")
    (OUT / "plant_tier2_vdelete.json").write_text(json.dumps({
        "tier": 200,
        "true_key_offset": k_off,
        "true_doc": valid_doc["name"],
        "printed_runes": c2_plant,
        "survivor_len": len(surv2),
        "plaintext_sha256": com2["plaintext_sha256"],
        "block_hashes_padded": com2["block_hashes_padded"],
    }, indent=2), encoding="utf-8")

    # Plant Tier 3: 430 plaintext runes enciphered under Gromark p=5 primer [3, 14, 15, 9, 2] + strict doublet filter + 2 F-interrupters!
    p3_plain = list(stream[31000:31430])
    primer = [3, 14, 15, 9, 2]
    K3 = list(primer)
    while len(K3) < 2500:
        K3.append((K3[-5] + K3[-4]) % N)
    c3_raw, j, cp = [], 0, None
    for p in p3_plain:
        while (p + K3[j]) % N == cp:
            j += 1
        cp = (p + K3[j]) % N
        c3_raw.append(cp)
        j += 1
    # Splice 2 F-interrupters at positions 75 and 240 (shifting block 1 & block 2 alignments!)
    c3_plant = c3_raw[:75] + [0] + c3_raw[75:240] + [0] + c3_raw[240:]
    com3 = M20.make_commit(p3_plain, nonce="plant_t3")
    (OUT / "plant_tier3_gromark.json").write_text(json.dumps({
        "tier": 300,
        "true_primer": primer,
        "f_interrupters": [75, 241],
        "printed_runes": c3_plant,
        "plaintext_len": len(p3_plain),
        "plaintext_sha256": com3["plaintext_sha256"],
        "block_hashes_padded": com3["block_hashes_padded"],
    }, indent=2), encoding="utf-8")
    print("ALL C20 ASSETS & PLANTED CONTROLS READY!", flush=True)


if __name__ == "__main__":
    main()
