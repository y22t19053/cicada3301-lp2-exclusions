#!/usr/bin/env python3
"""
verify_and_plant_c12.py -- Cross-platform bit-exact reference & 16-rune planted-control gate
for all 6 OpenCL C12 sweep kernels (Windows MSVC / Linux GCC + optional --cpu-emit-only for CI).
"""
import argparse
import glob
import json
import os
import random
import shutil
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

C12_DIR = Path(__file__).resolve().parent
MASK32 = 0xFFFFFFFF


def _find_cicada_root(cli_root: str) -> Path | None:
    cands = []
    if cli_root:
        cands.append(Path(cli_root))
    env_r = os.environ.get("CICADA3301_ROOT", "").strip()
    if env_r:
        cands.append(Path(env_r))
    cands.extend([
        C12_DIR.parent.parent / "cicada3301",
        C12_DIR.parent.parent / "liber-primus-war-room" / "cicada3301",
    ])
    for c in cands:
        if (c / "challenges" / "c12_generator_hit.py").is_file():
            return c.resolve()
    return None


def _ensure_host_binary() -> Path:
    exe = C12_DIR / ("c12_opencl_host.exe" if os.name == "nt" else "c12_opencl_host")
    if exe.is_file():
        return exe
    cpp = C12_DIR / "c12_opencl_host.cpp"
    if os.name == "nt":
        if shutil.which("cl"):
            subprocess.run(["cl", "/nologo", "/utf-8", "/O2", "/std:c++17", "/EHsc", str(cpp), f"/Fe:{exe}"],
                           cwd=str(C12_DIR), check=True)
            return exe
        vcbats = sorted(glob.glob(r"C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat"))
        for vcbat in vcbats:
            bat = C12_DIR / "_tmp_build_c12.bat"
            try:
                bat.write_text(f'@call "{vcbat}" >nul 2>&1\r\n@cl /nologo /utf-8 /O2 /std:c++17 /EHsc "{cpp}" "/Fe:{exe}"\r\n', encoding="utf-8")
                if subprocess.run(["cmd.exe", "/c", str(bat)], cwd=str(C12_DIR), check=False).returncode == 0 and exe.is_file():
                    return exe
            finally:
                bat.unlink(missing_ok=True)
        raise RuntimeError("Could not locate MSVC cl.exe to compile c12_opencl_host.cpp")
    for cxx in ("g++", "clang++", "c++"):
        if shutil.which(cxx):
            subprocess.run([cxx, "-O3", "-std=c++17", str(cpp), "-o", str(exe), "-ldl"], check=True)
            return exe
    raise RuntimeError("Could not locate g++/clang++ to compile c12_opencl_host.cpp")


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


def php_legacy_stream(seed, n):
    st = [0] * 624
    st[0] = seed & MASK32
    for i in range(1, 624):
        st[i] = (1812433253 * (st[i - 1] ^ (st[i - 1] >> 30)) + i) & MASK32
    cnt, out = 624, []
    for _ in range(n):
        if cnt >= 624:
            for p in range(227):
                u, v = st[p], st[p + 1]
                st[p] = (st[p + 397] ^ (((u & 0x80000000) | (v & 0x7FFFFFFF)) >> 1) ^ (0x9908B0DF if (u & 1) else 0)) & MASK32
            for p in range(227, 623):
                u, v = st[p], st[p + 1]
                st[p] = (st[p - 227] ^ (((u & 0x80000000) | (v & 0x7FFFFFFF)) >> 1) ^ (0x9908B0DF if (u & 1) else 0)) & MASK32
            u, v = st[623], st[0]
            st[623] = (st[396] ^ (((u & 0x80000000) | (v & 0x7FFFFFFF)) >> 1) ^ (0x9908B0DF if (u & 1) else 0)) & MASK32
            cnt = 0
        y = st[cnt]
        cnt += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        r31 = (y & MASK32) >> 1
        out.append(int(29.0 * (r31 / 2147483648.0)))
    return out


def pgf_rnd29(seed, n):
    z, out = seed, []
    for _ in range(n):
        q = abs(z) // 30845
        hi = q if z >= 0 else -q
        zz = 69621 * (z - 30845 * hi) - 23902 * hi
        z = zz + 2147483647 if zz < 0 else zz
        tq = abs(z) // 100001
        t = z - 100001 * (tq if z >= 0 else -tq)
        sp = (t * 65536 + 50000) // 100000
        out.append(min((sp * 29) // 65536, 28))
    return out


def pdftex_uniformdeviate(seed, n, modulus=31):
    frac = 1 << 28
    r = [0] * 55
    def reload(j_ptr=None):
        for k in range(24):
            x = r[k] - r[k + 31]
            r[k] = x + frac if x < 0 else x
        for k in range(24, 55):
            x = r[k] - r[k - 24]
            r[k] = x + frac if x < 0 else x
        return 54
    j = abs(seed)
    while j >= frac:
        j //= 2
    k = 1
    for i in range(55):
        jj = k
        k = j - k
        j = jj
        if k < 0:
            k += frac
        r[(i * 21) % 55] = j
    for _ in range(3):
        j_rand = reload()
    out = []
    for _ in range(n):
        j_rand = reload() if j_rand == 0 else j_rand - 1
        y = ((modulus * r[j_rand]) + (1 << 27)) >> 28
        out.append(0 if y == modulus else y)
    return out


def glibc_u31_stream(seed, n):
    seed &= MASK32
    if seed == 0:
        seed = 1
    r = [0] * 344
    word = seed - (1 << 32) if seed >= 0x80000000 else seed
    r[0] = word
    for i in range(1, 31):
        hi = (word // 127773) if word >= 0 else -((-word) // 127773)
        word = 16807 * (word - hi * 127773) - 2836 * hi
        if word < 0:
            word += 2147483647
        r[i] = word
    for i in range(31, 34):
        r[i] = r[i - 31]
    for i in range(34, 344):
        r[i] = (r[i - 31] + r[i - 3]) & MASK32
    ring, p, out = r[313:344], 0, []
    for _ in range(n):
        v = (ring[p] + ring[(p + 28) % 31]) & MASK32
        ring[p] = v
        p = (p + 1) % 31
        out.append(v >> 1)
    return out


def luajit_draws(seed, m, count=64):
    rmask, d, u = 0x11090601, float(seed), [0] * 4
    for i in range(4):
        mbit = 1 << (rmask & 255)
        rmask >>= 8
        d = d * 3.14159265358979323846 + 2.7182818284590452354
        u64 = struct.unpack("<Q", struct.pack("<d", d))[0]
        u[i] = u64 + mbit if u64 < mbit else u64
    def step():
        r = 0
        for idx, (s1, s2, msk, s3) in enumerate((
            (31, 45, 0xFFFFFFFFFFFFFFFE, 18), (19, 30, 0xFFFFFFFFFFFFFFC0, 28),
            (24, 48, 0xFFFFFFFFFFFFFE00, 7), (21, 39, 0xFFFFFFFFFFFE0000, 8),
        )):
            z = u[idx]
            z = (((z << s1) & 0xFFFFFFFFFFFFFFFF ^ z) >> s2) ^ ((z & msk) << s3) & 0xFFFFFFFFFFFFFFFF
            r ^= z
            u[idx] = z
        bits = (r & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000
        return struct.unpack("<d", struct.pack("<Q", bits))[0] - 1.0
    for _ in range(10):
        step()
    return [int(step() * m) for _ in range(count)]


def build_plant_cases(exe: Path, cicada_root: Path | None):
    cases = []
    seed1 = 3301003301
    rs = np.random.RandomState(seed1)
    em1 = z4_pick([int(rs.randint(0, 35)) for _ in range(48)], 20)
    cases.append(("kernel_mt19937_std", seed1, seed1 - 50000, seed1 + 50000, 35, 2, 1, 4123, em1[:16]))

    seed1b = 246813579
    out_txt = subprocess.check_output([str(exe), "emit", "mt19937_std", str(seed1b), "33", "0", "0"], text=True)
    cases.append(("kernel_mt19937_std", seed1b, seed1b - 50000, seed1b + 50000, 33, 0, 0, 8800, [int(x) for x in out_txt.split()][:16]))

    seed2 = 3141592653
    seq2 = php_legacy_stream(seed2, 50)
    cases.append(("kernel_php_mt", seed2, seed2 - 50000, seed2 + 50000, 29, 1, 1, 1500, z4_pick(seq2, 20)[:16]))

    seed3 = 2999888777
    r3 = random.Random(seed3)
    cases.append(("kernel_cpython3", seed3, seed3 - 50000, seed3 + 50000, 34, 0, 0, 6200, z4_pick([r3.randrange(34) for _ in range(45)], 20)[:16]))

    seed4 = 123456789
    seq4 = pgf_rnd29(seed4, 60)
    cases.append(("kernel_tex_lehmer", seed4, seed4 - 50000, seed4 + 50000, 29, 1, 1, 3300, z4_pick(seq4, 20)[:16]))

    seed5 = 98765432
    seq5 = pdftex_uniformdeviate(seed5, 60, modulus=31)
    cases.append(("kernel_tex_pdftex", seed5, seed5 - 50000, seed5 + 50000, 31, 0, 0, 9900, z4_pick(seq5, 20)[:16]))

    seed6 = 2500003301
    seq6 = [(u * 29) >> 31 for u in glibc_u31_stream(seed6, 60)]
    cases.append(("kernel_lua_awk", seed6, seed6 - 50000, seed6 + 50000, 29, 3, 0, 7100, z4_pick(seq6, 20)[:16]))

    seed7 = 4000003301
    cases.append(("kernel_lua_awk", seed7, seed7 - 50000, seed7 + 50000, 33, 0, 1, 2222, z4_pick(luajit_draws(seed7, 33, 60), 20)[:16]))

    if cicada_root is not None:
        sys.path.insert(0, str(cicada_root / "liber-primus" / "analysis" / "round19" / "G4"))
        sys.path.insert(0, str(cicada_root / "liber-primus" / "analysis" / "round28" / "L4"))
        import gen_tex  # noqa: E402
        import gen28    # noqa: E402
        assert seq2 == gen28.php_stream(seed2, "php", "scale", 50)
        assert seq4 == gen_tex.pgf_rnd29(seed4, 60)
        assert seq5 == gen_tex.pdftex_uniformdeviate(seed5, 60, modulus=31)
        g6 = gen28.GlibcRandom(seed6)
        assert seq6 == [(g6.u31() * 29) >> 31 for _ in range(60)]
    return cases


def main():
    ap = argparse.ArgumentParser(description="Verify C12 OpenCL host & 6 PRNG kernel families")
    ap.add_argument("--tag", default="pre_sweep")
    ap.add_argument("--cicada-root", default="", help="Optional path to upstream cicada3301 repo")
    ap.add_argument("--cpu-emit-only", action="store_true", help="Compare compiled host emit on cases 1 & 4; length-check all 8 reference vectors (case 2 comes from host itself)")
    args = ap.parse_args()

    exe = _ensure_host_binary()
    cicada_root = _find_cicada_root(args.cicada_root)
    base_stream = [int(x) for x in (C12_DIR / "lp2_stream_12956.txt").read_text(encoding="utf-8").split()]
    assert len(base_stream) == 12956
    cases = build_plant_cases(exe, cicada_root)

    if args.cpu_emit_only:
        e1 = [int(x) for x in subprocess.check_output([str(exe), "emit", "mt19937_std", "3301003301", "35", "2", "0"], text=True).split()]
        assert e1[:16] == cases[0][8], f"mt19937_std emit mismatch: {e1[:16]} vs {cases[0][8]}"
        e3 = [int(x) for x in subprocess.check_output([str(exe), "emit", "cpython3", "2999888777", "34", "0", "0"], text=True).split()]
        assert e3[:16] == cases[3][8], f"cpython3 emit mismatch: {e3[:16]} vs {cases[3][8]}"
        for idx, c in enumerate(cases, 1):
            assert len(c[8]) == 16
            print(f"[CPU-CHECK {idx}/{len(cases)} {'host-matched' if idx in (1, 4) else ('host-generated len=16' if idx == 2 else 'len-only')}] {c[0]} seed={c[1]} vec16={c[8]}")
        print(f"CPU emit checked: 2/{len(cases)} cases (1 and 4) matched value-by-value against compiled host; remaining {len(cases)-2} check length only (len=16), and case 2 expected vector comes from host itself (use default mode with OpenCL GPU for full sweeps).")
        return

    cl_file = C12_DIR / "c12_kernels.cl"
    results = []
    for idx, (kname, seed, slo, shi, m, red, atb, pos, plant16) in enumerate(cases):
        assert len(plant16) == 16
        spliced = list(base_stream)
        for j, rv in enumerate(plant16):
            spliced[pos + j] = (28 - rv) if atb else rv
        tmp_stream = C12_DIR / f"_plant_stream_{idx}.txt"
        tmp_json = C12_DIR / f"_plant_res_{idx}.json"
        tmp_stream.write_text(" ".join(map(str, spliced)) + "\n", encoding="utf-8")
        try:
            proc = subprocess.run([str(exe), "sweep", str(tmp_stream), str(cl_file), kname, str(slo), str(shi), "17", str(tmp_json)],
                                  capture_output=True, text=True, check=True)
            res = json.loads(tmp_json.read_text(encoding="utf-8"))
        finally:
            tmp_stream.unlink(missing_ok=True)
            tmp_json.unlink(missing_ok=True)
        found = [r for r in res.get("notable_records_ge11", [])
                 if r["seed"] == seed and r["pos"] == pos and r["atbash"] == atb and r["run_len"] >= 16]
        assert found, f"PLANT MISSED on {kname} seed={seed}! stdout:\n{proc.stdout}\njson:{res}"
        print(f"[PASS {idx+1}/{len(cases)}] {kname} seed={seed} m={m} red={red} atbash={atb} pos={pos} -> RECOVERED run_len={found[0]['run_len']} ({res['mseeds_per_sec']:.1f} MSeeds/s)")
        results.append({
            "case": idx + 1, "kernel": kname, "planted_seed": seed, "m": m, "red": red,
            "atbash": atb, "pos": pos, "recovered_run_len": found[0]["run_len"],
            "mseeds_per_sec": round(res["mseeds_per_sec"], 2), "passed": True,
        })

    if cicada_root is not None:
        em_file = C12_DIR / f"_emitted_selftest_{args.tag}.txt"
        try:
            em_file.write_text(" ".join(map(str, base_stream[1000:1020])) + "\n", encoding="utf-8")
            chk = subprocess.run([sys.executable, str(cicada_root / "challenges" / "c12_generator_hit.py"), str(em_file), "--log2-search", "40.0"],
                                 capture_output=True, text=True, check=True)
            print("Official c12_generator_hit.py interface check:", chk.stdout.strip().splitlines()[-1])
        finally:
            em_file.unlink(missing_ok=True)

    out_path = C12_DIR / f"plant_control_receipt_{args.tag}.json"
    out_path.write_text(json.dumps({"tag": args.tag, "total_cases": len(results), "recovered": len(results), "pass_rate": "100%", "cases": results}, indent=2), encoding="utf-8")
    print(f"ALL {len(results)}/{len(results)} 16-RUNE PLANTED CONTROLS RECOVERED 100% -> {out_path}")


if __name__ == "__main__":
    main()
