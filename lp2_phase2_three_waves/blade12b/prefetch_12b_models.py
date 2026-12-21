"""Prefetch and verify FP16 co-residency of `roberta-large` (MaskedLM) + `gpt2-xl` (CausalLM) on RTX 4060."""
import json
import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models_12b_ready.json")


def main():
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required!"
    dev = torch.device("cuda")

    print("[1/4] Downloading/loading roberta-large FP16 MaskedLM...", flush=True)
    tok_mlm = AutoTokenizer.from_pretrained("roberta-large")
    mdl_mlm = AutoModelForMaskedLM.from_pretrained("roberta-large", torch_dtype=torch.float16).to(dev)
    mdl_mlm.eval()
    vram_after_mlm = torch.cuda.memory_allocated() / (1024**3)
    print(f"      roberta-large ready ({vram_after_mlm:.2f} GB VRAM) at {time.time()-t0:.1f}s", flush=True)

    print("[2/4] Downloading/loading gpt2-xl (1.55B) FP16 CausalLM...", flush=True)
    tok_clm = AutoTokenizer.from_pretrained("gpt2-xl")
    tok_clm.pad_token = tok_clm.eos_token
    mdl_clm = AutoModelForCausalLM.from_pretrained("gpt2-xl", torch_dtype=torch.float16).to(dev)
    mdl_clm.eval()
    vram_both = torch.cuda.memory_allocated() / (1024**3)
    print(f"      gpt2-xl + roberta-large co-resident ({vram_both:.2f} GB GDDR6 VRAM) at {time.time()-t0:.1f}s", flush=True)

    print("[3/4] Running batch=128 FP16 throughput & archaic register smoke test...", flush=True)
    t_b = time.time()
    with torch.inference_mode():
        sents = [
            "Wisdom is the principal thing; therefore get wisdom: and with all thy getting get understanding."
        ] * 128
        enc_c = tok_clm(sents, return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
        _ = mdl_clm(**enc_c).logits
        masked = [
            f"Wisdom is the {tok_mlm.mask_token} thing; therefore get wisdom and understanding."
        ] * 128
        enc_m = tok_mlm(masked, return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
        _ = mdl_mlm(**enc_m).logits
        torch.cuda.synchronize()
    dt_batch = time.time() - t_b
    peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"[4/4] Batch-128 dual forward pass: {dt_batch*1000:.1f} ms | Peak GDDR6: {peak_vram:.2f} GB", flush=True)

    meta = {
        "status": "READY",
        "gpu_name": torch.cuda.get_device_name(0),
        "dedicated_gddr6_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        "masked_lm": "roberta-large",
        "causal_lm": "gpt2-xl",
        "weights_gddr6_gb": round(vram_both, 3),
        "batch128_peak_gddr6_gb": round(peak_vram, 3),
        "batch128_dual_ms": round(dt_batch * 1000.0, 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("MODELS_12B_ALL_READY", flush=True)


if __name__ == "__main__":
    main()
