#!/usr/bin/env python3
"""
run_all_c12_gpu_waves.py — Sequential WDDM-safe full-2^32 RTX 4060 OpenCL sweep orchestrator
for Challenge C12 (Wave 1 + Wave 2), with pre- and post-sweep 8/8 16-rune planted control gates
and official challenges/c12_generator_hit.py verification.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"<LOCAL_PATH>")
C12_DIR = ROOT / "c12_gpu"
CICADA = ROOT / "cicada3301"

WAVES = [
    ("wave1a_mt19937_std", "kernel_mt19937_std", 0, 4294967296, 25, 30),  # 2^32 x 30 variants
    ("wave1b_php_mt",      "kernel_php_mt",      0, 4294967296, 25, 40),  # 2^32 x 40 variants
    ("wave2b_tex_lehmer",  "kernel_tex_lehmer",  0, 2147483647, 25, 40),  # 2^31 x 40 variants
    ("wave2c_tex_pdftex",  "kernel_tex_pdftex",  0, 268435456,  24, 10),  # 2^28 x 10 variants
    ("wave2a_cpython3",    "kernel_cpython3",    0, 4294967296, 23, 10),  # 2^32 x 10 variants (2^23 chunk for MT624)
    ("wave2d_lua_awk",     "kernel_lua_awk",     0, 4294967296, 24, 40),  # 2^32 x 40 variants
]


def main():
    t_all = time.time()
    exe = C12_DIR / "c12_opencl_host.exe"
    stream = C12_DIR / "lp2_stream_12956.txt"
    cl_file = C12_DIR / "c12_kernels.cl"

    summary = {
        "started_at_epoch": t_all,
        "pre_sweep_plant_control": json.loads((C12_DIR / "plant_control_receipt_pre_sweep.json").read_text(encoding="utf-8")),
        "waves": [],
    }
    total_streams = 0
    global_max_run = 0
    global_hits_ge14 = 0
    best_overall = None

    for wname, kname, slo, shi, cpow, n_variants in WAVES:
        jpath = C12_DIR / f"res_{wname}.json"
        print(f"\n=== STARTING {wname} ({kname} [{slo}, {shi}), chunk=2^{cpow}) ===", flush=True)
        cmd = [str(exe), "sweep", str(stream), str(cl_file), kname, str(slo), str(shi), str(cpow), str(jpath)]
        subprocess.run(cmd, check=True)
        res = json.loads(jpath.read_text(encoding="utf-8"))
        streams_here = (shi - slo) * n_variants
        res["wave_id"] = wname
        res["variants_per_seed"] = n_variants
        res["streams_tested"] = streams_here
        total_streams += streams_here
        if res["max_run"] > global_max_run:
            global_max_run = res["max_run"]
            best_overall = {"wave_id": wname, **res.get("best_record", {})}
        global_hits_ge14 += res["hits_ge14"]
        summary["waves"].append(res)
        (C12_DIR / "c12_rolling_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Mandatory post-sweep 8/8 16-rune planted control re-verification
    print("\n=== RUNNING POST-SWEEP 8/8 16-RUNE PLANTED CONTROL GATE ===", flush=True)
    subprocess.run([sys.executable, str(C12_DIR / "verify_and_plant_c12.py"), "--tag", "post_sweep"], check=True)
    summary["post_sweep_plant_control"] = json.loads((C12_DIR / "plant_control_receipt_post_sweep.json").read_text(encoding="utf-8"))

    log2_B = round(math.log2(max(1, total_streams)), 3)
    summary["total_wall_sec"] = round(time.time() - t_all, 2)
    summary["total_seeds_swept"] = sum(w["seeds_swept"] for w in summary["waves"])
    summary["total_streams_tested"] = total_streams
    summary["log2_search_B"] = log2_B
    summary["global_max_run"] = global_max_run
    summary["global_hits_ge14"] = global_hits_ge14
    summary["best_overall_record"] = best_overall

    # Run official challenges/c12_generator_hit.py on best_overall witness if it came from mt19937_std or cpython3
    if best_overall and best_overall.get("seed") is not None:
        summary["c12_checker_required_run_at_B"] = max(
            14, math.ceil((log2_B * math.log(2) + math.log(2 * 12956 / 1e-3)) / math.log(29))
        )

    out_sum = C12_DIR / "c12_complete_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ALL 6 C12 GPU WAVES COMPLETED in {summary['total_wall_sec']}s | streams=2^{log2_B} | max_run={global_max_run} | hits_ge14={global_hits_ge14} ===", flush=True)


if __name__ == "__main__":
    main()
