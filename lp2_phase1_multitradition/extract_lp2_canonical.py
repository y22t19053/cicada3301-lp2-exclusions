"""Verify canonical LP2 12,956-rune stream & extract exact 55 unsolved segments + printed word structure
into our air-gapped private workspace cicada-catcher-phase1-private/lp2_canonical_segments.json."""
import hashlib
import json
import os
import sys

PRIV = r"<LOCAL_PATH>"
LP_ROOT = r"<LOCAL_PATH>"

sys.path.insert(0, os.path.join(LP_ROOT, "src"))
sys.path.insert(0, os.path.join(LP_ROOT, "analysis", "round11"))
sys.path.insert(0, os.path.join(LP_ROOT, "analysis", "campaign18_skip"))

import lib_numchannel as nc  # noqa: E402
from lp import gematria as gp  # noqa: E402

EXPECT_N = 12956
EXPECT_SHA = "023312066df471005264b9cbe7997cb77d2a9a6a2dc9b3316d22674023af1585"


def main():
    uns = list(nc.unsolved())
    sha = hashlib.sha256(",".join(map(str, uns)).encode()).hexdigest()
    assert len(uns) == EXPECT_N and sha == EXPECT_SHA, f"Mismatch: len={len(uns)} sha={sha}"

    segs = [list(s) for s in nc.segments()[:-2]]
    assert len(segs) == 55 and sum(len(s) for s in segs) == EXPECT_N, "Segment lengths do not sum to 12,956!"

    kris_path = os.path.join(LP_ROOT, "data", "krisyotam_runes.txt")
    raw_chunks = [c for c in open(kris_path, "r", encoding="utf-8").read().split("%") if gp.runes_to_indices(c)]
    assert len(raw_chunks) == 57
    unsolved_raw_chunks = raw_chunks[:-2]

    # Also inspect raw unsolved text / word marks from nc or data files
    lp_data_files = []
    for root, _, files in os.walk(os.path.join(LP_ROOT, "data")):
        for fn in sorted(files):
            if fn.endswith((".txt", ".json", ".md")):
                lp_data_files.append(os.path.relpath(os.path.join(root, fn), LP_ROOT))

    seg_records = []
    offset = 0
    for idx, s in enumerate(segs):
        L = len(s)
        dbl = sum(1 for a, b in zip(s, s[1:]) if a == b)
        f_cnt = sum(1 for r in s if r == 0)
        in_t7 = not (offset + L <= 2739 or offset >= 4388)
        seg_records.append({
            "seg_idx": idx,
            "stream_offset": offset,
            "length": L,
            "doublets": dbl,
            "f_rune_count": f_cnt,
            "overlaps_t7_2739_4388": in_t7,
            "raw_runic_text": unsolved_raw_chunks[idx].strip(),
            "runes": s,
        })
        offset += L

    out = {
        "canonical_total_runes": EXPECT_N,
        "canonical_sha256": sha,
        "num_unsolved_segments": len(seg_records),
        "total_doublets_within_segments": sum(r["doublets"] for r in seg_records),
        "total_stream_doublets": sum(1 for a, b in zip(uns, uns[1:]) if a == b),
        "total_f_runes": sum(1 for r in uns if r == 0),
        "t7_overlapping_segments": [r["seg_idx"] for r in seg_records if r["overlaps_t7_2739_4388"]],
        "lp_data_files_sample": lp_data_files[:40],
        "segments": seg_records,
    }
    out_p = os.path.join(PRIV, "lp2_canonical_segments.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"[LP2-CANONICAL-OK] {len(uns):,} runes | sha256={sha}")
    print(f"[LP2-SEGMENTS] {len(seg_records)} segments | stream doublets={out['total_stream_doublets']} | F-runes={out['total_f_runes']} ({100*out['total_f_runes']/EXPECT_N:.2f}%)")
    print(f"[LP2-SPECIAL] Seg 0 len={seg_records[0]['length']} | Seg 54 len={seg_records[-1]['length']} | T7 segs={out['t7_overlapping_segments']}")
    print("  Top 8 longest segments:", sorted([(r["length"], r["seg_idx"]) for r in seg_records], reverse=True)[:8])


if __name__ == "__main__":
    main()
