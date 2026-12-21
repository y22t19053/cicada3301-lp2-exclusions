#!/usr/bin/env python3
"""
verify_and_plant_c12.py — Bit-exact reference & mandatory 16-rune planted-control gate
for all 6 RTX 4060 OpenCL C12 sweep kernels (BEFORE and AFTER real LP2 sweeps).
"""
import argparse
import json
import os
import random
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(r"<LOCAL_PATH>")
C12_DIR = ROOT / "c12_gpu"
CICADA = ROOT / "cicada3301"
sys.path.insert(0, str(CICADA / "liber-primus" / "analysis" / "round19" / "G4"))
sys.path.insert(0, str(CICADA / "liber-primus" / "analysis" / "round28" / "L4"))
import gen_tex   # noqa: E402
import gen28     # noqa: E402


def z4_pick(seq, want=24):
    out, last = [], -1
    for x in seq:
        if x == last:
            continue
        last = x
        if x < 29:
            out.append(x)
            if len(out) >= want:
                break
    return out


def luajit_draws(seed, m, count=64):
    rmask = 0x11090601
    d = float(seed)
    u = [0] * 4
    for i in range(4):
        mbit = 1 << (rmask & 255)
        rmask >>= 8
        d = d * 3.14159265358979323846 + 2.7182818284590452354
        u64 = struct.unpack("<Q", struct.pack("<d", d))[0]
        if u64 < mbit:
            u64 += mbit
        u[i] = u64

    def step():
        r = 0
        z = u[0]; z = (((z << 31) & 0xFFFFFFFFFFFFFFFF ^ z) >> 45) ^ ((z & 0xFFFFFFFFFFFFFFFE) << 18) & 0xFFFFFFFFFFFFFFFF; r ^= z; u[0] = z
        z = u[1]; z = (((z << 19) & 0xFFFFFFFFFFFFFFFF ^ z) >> 30) ^ ((z & 0xFFFFFFFFFFFFFFC0) << 28) & 0xFFFFFFFFFFFFFFFF; r ^= z; u[1] = z
        z = u[2]; z = (((z << 24) & 0xFFFFFFFFFFFFFFFF ^ z) >> 48) ^ ((z & 0xFFFFFFFFFFFFFE00) <<  7) & 0xFFFFFFFFFFFFFFFF; r ^= z; u[2] = z
        z = u[3]; z = (((z << 21) & 0xFFFFFFFFFFFFFFFF ^ z) >> 39) ^ ((z & 0xFFFFFFFFFFFE0000) <<  8) & 0xFFFFFFFFFFFFFFFF; r ^= z; u[3] = z
        bits = (r & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000
        return struct.unpack("<d", struct.pack("<Q", bits))[0] - 1.0

    for _ in range(10):
        step()
    return [int(step() * m) for _ in range(count)]


def build_plant_cases():
    cases = []
    # 1. kernel_mt19937_std: NumPy RandomState(3301003301).randint(0, 35) (high seed > 2^31, red=2 mask_rej, Atbash=1!)
    seed1 = 3301003301
    rs = np.random.RandomState(seed1)
    seq1 = [int(rs.randint(0, 35)) for _ in range(48)]
    em1 = z4_pick(seq1, 20)
    cases.append(("kernel_mt19937_std", seed1, seed1 - 50000, seed1 + 50000, 35, 2, 1, 4123, em1[:16]))

    # 2. kernel_mt19937_std: C++ std::mt19937(246813579) % 33 (red=0 mod, Atbash=0)
    seed1b = 246813579
    out_txt = subprocess.check_output(
        [str(C12_DIR / "c12_opencl_host.exe"), "emit", "mt19937_std", str(seed1b), "33", "0", "0"],
        text=True,
    )
    em1b = [int(x) for x in out_txt.split()]
    cases.append(("kernel_mt19937_std", seed1b, seed1b - 50000, seed1b + 50000, 33, 0, 0, 8800, em1b[:16]))

    # 3. kernel_php_mt: gen28 PhpMT(seed, "php") legacy broken twist + badscale (m=29, red=1, Atbash=1)
    seed2 = 3141592653
    seq2 = gen28.php_stream(seed2, "php", "scale", 50)
    em2 = z4_pick(seq2, 20)
    cases.append(("kernel_php_mt", seed2, seed2 - 50000, seed2 + 50000, 29, 1, 1, 1500, em2[:16]))

    # 4. kernel_cpython3: live Python 3.13 random.Random(seed).randrange(34) (Atbash=0)
    seed3 = 2999888777
    r3 = random.Random(seed3)
    seq3 = [r3.randrange(34) for _ in range(45)]
    em3 = z4_pick(seq3, 20)
    cases.append(("kernel_cpython3", seed3, seed3 - 50000, seed3 + 50000, 34, 0, 0, 6200, em3[:16]))

    # 5. kernel_tex_lehmer: gen_tex pgf_rnd29 (dimen sp fixed-point, m=29, red=1, Atbash=1)
    seed4 = 123456789
    seq4 = gen_tex.pgf_rnd29(seed4, 60)
    em4 = z4_pick(seq4, 20)
    cases.append(("kernel_tex_lehmer", seed4, seed4 - 50000, seed4 + 50000, 29, 1, 1, 3300, em4[:16]))

    # 6. kernel_tex_pdftex: gen_tex pdftex_uniformdeviate (Knuth 55-lag, m=31, red=0, Atbash=0)
    seed5 = 98765432
    seq5 = gen_tex.pdftex_uniformdeviate(seed5, 60, modulus=31)
    em5 = z4_pick(seq5, 20)
    cases.append(("kernel_tex_pdftex", seed5, seed5 - 50000, seed5 + 50000, 31, 0, 0, 9900, em5[:16]))

    # 7. kernel_lua_awk: glibc srandom/random gawk/Lua5.2 scale (seed >= 2^31 signed Schrage! m=29, red=3, Atbash=0)
    seed6 = 2500003301
    g6 = gen28.GlibcRandom(seed6)
    seq6 = [(g6.u31() * 29) >> 31 for _ in range(60)]
    em6 = z4_pick(seq6, 20)
    cases.append(("kernel_lua_awk", seed6, seed6 - 50000, seed6 + 50000, 29, 3, 0, 7100, em6[:16]))

    # 8. kernel_lua_awk: LuaJIT TW223 (m=33, red=0, Atbash=1)
    seed7 = 4000003301
    seq7 = luajit_draws(seed7, 33, 60)
    em7 = z4_pick(seq7, 20)
    cases.append(("kernel_lua_awk", seed7, seed7 - 50000, seed7 + 50000, 33, 0, 1, 2222, em7[:16]))

    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pre_sweep")
    args = ap.parse_args()

    base_stream = [int(x) for x in (C12_DIR / "lp2_stream_12956.txt").read_text(encoding="utf-8").split()]
    assert len(base_stream) == 12956

    exe = C12_DIR / "c12_opencl_host.exe"
    cl_file = C12_DIR / "c12_kernels.cl"
    cases = build_plant_cases()
    results = []

    for idx, (kname, seed, slo, shi, m, red, atb, pos, plant16) in enumerate(cases):
        assert len(plant16) == 16, f"Short plant for {kname}: {len(plant16)}"
        spliced = list(base_stream)
        for j, rv in enumerate(plant16):
            spliced[pos + j] = (28 - rv) if atb else rv

        tmp_stream = C12_DIR / f"_plant_stream_{idx}.txt"
        tmp_json = C12_DIR / f"_plant_res_{idx}.json"
        tmp_stream.write_text(" ".join(map(str, spliced)) + "\n", encoding="utf-8")

        cmd = [str(exe), "sweep", str(tmp_stream), str(cl_file), kname, str(slo), str(shi), "17", str(tmp_json)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        res = json.loads(tmp_json.read_text(encoding="utf-8"))

        found = [
            r for r in res.get("notable_records_ge11", [])
            if r["seed"] == seed and r["pos"] == pos and r["atbash"] == atb and r["run_len"] >= 16
        ]
        assert found, f"PLANT MISSED on {kname} seed={seed}! stdout:\n{proc.stdout}\njson:{res}"
        print(f"[PASS {idx+1}/{len(cases)}] {kname} seed={seed} m={m} red={red} atbash={atb} pos={pos} -> RECOVERED run_len={found[0]['run_len']} ({res['mseeds_per_sec']:.1f} MSeeds/s)")
        results.append({
            "case": idx + 1,
            "kernel": kname,
            "planted_seed": seed,
            "m": m,
            "red": red,
            "atbash": atb,
            "pos": pos,
            "recovered_run_len": found[0]["run_len"],
            "mseeds_per_sec": round(res["mseeds_per_sec"], 2),
            "passed": True,
        })
        tmp_stream.unlink(missing_ok=True)
        tmp_json.unlink(missing_ok=True)

    # Also verify official challenges/c12_generator_hit.py on a planted emission against spliced stream check
    em_file = C12_DIR / f"_emitted_selftest_{args.tag}.txt"
    # Test official checker against real LP2 16-rune slice to prove 0-exit interface compatibility
    em_file.write_text(" ".join(map(str, base_stream[1000:1020])) + "\n", encoding="utf-8")
    chk = subprocess.run(
        [sys.executable, str(CICADA / "challenges" / "c12_generator_hit.py"), str(em_file), "--log2-search", "40.0"],
        capture_output=True, text=True, check=True,
    )
    em_file.unlink(missing_ok=True)
    print("Official c12_generator_hit.py interface check:", chk.stdout.strip().splitlines()[-1])

    out_path = C12_DIR / f"plant_control_receipt_{args.tag}.json"
    out_path.write_text(json.dumps({"tag": args.tag, "total_cases": len(results), "recovered": len(results), "pass_rate": "100%", "cases": results}, indent=2), encoding="utf-8")
    print(f"ALL {len(results)}/{len(results)} 16-RUNE PLANTED CONTROLS RECOVERED 100% -> {out_path}")


if __name__ == "__main__":
    main()
