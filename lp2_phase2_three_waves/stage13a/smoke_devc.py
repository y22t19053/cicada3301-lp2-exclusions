"""Smoke calibration benchmark for tierc_subseq_engine.exe on dev-C seed 7."""
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "work_s1")
os.makedirs(WORK, exist_ok=True)
REPO = r"<LOCAL_PATH>"
sys.path.insert(0, os.path.join(REPO, "challenges"))
import c23_running_key as C23  # noqa: E402

HOMO_PATH = r"<LOCAL_PATH>"
V5_ORIG = r"<LOCAL_PATH>"


def ensure_extra_lex() -> str:
    extra_p = os.path.join(WORK, "extra_185k_gp.txt")
    if os.path.isfile(extra_p) and os.path.getsize(extra_p) > 10000:
        return extra_p
    homo = json.load(open(HOMO_PATH, encoding="utf-8"))
    tot = sum(sum(f[1] for f in e["forms"]) for e in homo["gp_words"]) + 1.0
    with open(extra_p, "w", encoding="utf-8") as f:
        for e in homo["gp_words"]:
            r = e["runes"]
            if 1 <= len(r) <= 20:
                c = max(1, sum(x[1] for x in e["forms"]))
                lu = math.log(c / tot)
                f.write(f"{len(r)} {lu:.4f} " + " ".join(map(str, r)) + "\n")
    return extra_p


def main():
    extra_p = ensure_extra_lex()
    txt, plain, _, _ = C23.dev_tier("C", 7)
    cip_p = os.path.join(WORK, "devC_s7_cip.txt")
    surv_p = os.path.join(WORK, "devC_s7_r0_surv.txt")
    lat_p = os.path.join(WORK, "devC_s7_r0_lat.json")
    open(cip_p, "w", encoding="utf-8").write(txt)

    t0 = time.time()
    subprocess.run(
        [os.path.join(HERE, "tierc_subseq_engine.exe"), V5_ORIG, cip_p, surv_p, lat_p, "--extra-lex", extra_p, "--rounds", "10"],
        check=True,
    )
    lat = json.load(open(lat_p, encoding="utf-8"))
    sc_f2 = C23.dev_score(lat["P_fwd2"], plain, "C")
    sc_r2 = C23.dev_score(lat["P_rev2"], plain, "C")
    sc = C23.dev_score(lat["survivor_P"], plain, "C")
    tot_b = sc["blocks_total"]
    print(f"  Fwd2: blocks={sc_f2['blocks']}/{tot_b} ({100*sc_f2['blocks']/tot_b:.2f}%), pos_acc={sc_f2['positional']:.4f}", flush=True)
    print(f"  Rev2: blocks={sc_r2['blocks']}/{tot_b} ({100*sc_r2['blocks']/tot_b:.2f}%), pos_acc={sc_r2['positional']:.4f}", flush=True)
    pct = 100.0 * sc["blocks"] / tot_b
    print(
        f"DEV-C s7 Pure-CPU Round-0 ({time.time()-t0:.1f}s): blocks={sc['blocks']}/{tot_b} ({pct:.2f}%), "
        f"pos_acc={sc['positional']:.4f}, lcs={sc['lcs']:.4f}, extra_lex={lat['extra_lex_added']}, flips={lat['polish_flips']}",
        flush=True,
    )
    # Also check oracle lattice ceiling (how many slots have the exact truth survivor runes in top-14 alts!)
    slot_top1, slot_oracle = 0, 0
    for sl in lat["slots"]:
        s, L = sl["start"], sl["len"]
        tru = plain[s : s + L]
        if sl["alts"][sl["chosen_idx"]]["surv"] == tru:
            slot_top1 += 1
        if any(a["surv"] == tru for a in sl["alts"]):
            slot_oracle += 1
    M = len(lat["slots"])
    print(f"Slot accuracy: top1={slot_top1}/{M} ({100*slot_top1/M:.2f}%), top18_oracle={slot_oracle}/{M} ({100*slot_oracle/M:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
